"""
Search and the news assistant, with fake model clients: no network.
"""

from types import SimpleNamespace

import pytest

from backend import assistant, news_search, stories, user_store
from tests.test_app import client, log_in, post, refresh, sign_up  # noqa: F401
from tests.test_stories import EVENT, live_event


class FakeGemini:
    def __init__(self, text="The blast killed 42 workers [1]. A panel will probe it [1, 9]."):
        self.text = text
        self.calls = []
        self.models = self

    def generate_content(self, model, contents, config):
        self.calls.append({"model": model, "contents": contents, "config": config})
        return SimpleNamespace(
            text=self.text,
            model_version="gemini-test",
            usage_metadata=SimpleNamespace(prompt_token_count=120, candidates_token_count=30),
        )


def test_search_finds_the_story():
    grouped = stories.build_stories(EVENT)
    results = news_search.SearchIndex(grouped).search("coal mine blast Bengal")

    assert results[0][0].size == 3
    assert news_search.SearchIndex(grouped).search("   ") == []
    assert news_search.SearchIndex([]).search("anything") == []


def test_gemini_answer_cites_sources():
    grouped = stories.build_stories(EVENT)
    fake = FakeGemini()
    result = assistant.ask("What happened at the mine?", grouped[:2], client=fake, use="gemini")

    assert [s["sources"] for s in result["segments"]][:2] == [[1], [1]]
    assert result["sources"] == [grouped[0]]  # Source 9 does not exist: dropped.
    assert result["input_tokens"] == 120

    prompt = fake.calls[0]["contents"][-1]["parts"][0]["text"]
    assert "[1] " in prompt and "Paper A" in prompt and "Question: What happened" in prompt
    assert "only the news reports" in fake.calls[0]["config"].system_instruction


def test_follow_up_questions_get_history():
    fake = FakeGemini("Yes [1].")
    history = [{"question": "Q1", "answer": "A1"}, {"question": "Q2", "answer": "A2"},
               {"question": "Q3", "answer": "A3"}]
    assistant.ask("And then?", stories.build_stories(EVENT), history, client=fake, use="gemini")

    contents = fake.calls[0]["contents"]
    assert [c["role"] for c in contents] == ["user", "model", "user", "model", "user"]
    assert contents[0]["parts"][0]["text"] == "Q2"


def test_empty_answer_is_an_error():
    with pytest.raises(assistant.AssistantError):
        assistant.ask("x", [], client=FakeGemini(text=None), use="gemini")


def test_claude_citations_are_read():
    grouped = stories.build_stories(EVENT)
    citation = SimpleNamespace(document_index=1)
    response = SimpleNamespace(
        stop_reason="end_turn",
        content=[
            SimpleNamespace(type="thinking"),
            SimpleNamespace(type="text", text="Rates held", citations=[citation]),
            SimpleNamespace(type="text", text=" steady.", citations=None),
        ],
    )
    segments, sources = assistant.parse_claude(response, grouped)

    assert segments == [{"text": "Rates held", "sources": [1]}, {"text": " steady.", "sources": []}]
    assert sources == [grouped[1]]

    with pytest.raises(assistant.AssistantError):
        assistant.parse_claude(SimpleNamespace(stop_reason="refusal", content=[]), grouped)


def test_provider_choice(monkeypatch):
    for name in ("GEMINI_API_KEY", "GOOGLE_API_KEY", "ANTHROPIC_API_KEY",
                 "ANTHROPIC_AUTH_TOKEN", "NEWSSPHERE_ASSISTANT_PROVIDER"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(assistant.os.path, "isdir", lambda path: False)

    assert assistant.provider() is None
    monkeypatch.setenv("GEMINI_API_KEY", "k")
    assert assistant.provider() == "gemini"
    monkeypatch.setenv("NEWSSPHERE_ASSISTANT_PROVIDER", "claude")
    assert assistant.provider() is None  # Chosen, but has no key.


@pytest.fixture
def reader(client, monkeypatch):
    sign_up(client, "reader")
    log_in(client, "reader")
    live_event(monkeypatch)
    return client


def test_assistant_page(reader, monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "k")
    monkeypatch.delenv("NEWSSPHERE_ASSISTANT_PROVIDER", raising=False)
    fake = FakeGemini()
    real_ask = assistant.ask
    monkeypatch.setattr(assistant, "ask", lambda *a, **k: real_ask(*a, client=fake, use="gemini"))

    assert "Ask the news" in reader.get("/assistant").get_data(as_text=True)
    assert reader.post("/assistant", data={"question": "mine?"}).status_code == 400  # CSRF.

    post(reader, "/assistant", question="What happened in the coal mine blast?")
    page = reader.get("/assistant").get_data(as_text=True)

    assert "The blast killed 42 workers" in page
    assert 'class="cite"' in page and "/stories/s" in page
    assert "19 of 20 questions left" in page
    assert user_store.assistant_usage()["answered"] == 1

    # Follow-up: the earlier answer goes along as history.
    post(reader, "/assistant", question="And the panel?")
    assert [c["role"] for c in fake.calls[-1]["contents"]] == ["user", "model", "user"]

    post(reader, "/assistant/clear")
    assert "The blast killed" not in reader.get("/assistant").get_data(as_text=True)


def test_daily_limit(reader, monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "k")
    monkeypatch.setattr(assistant, "QUESTIONS_PER_USER_PER_DAY", 1)
    monkeypatch.setattr(assistant, "ask", lambda *a, **k: (_ for _ in ()).throw(
        assistant.AssistantError("The assistant is busy.")))

    post(reader, "/assistant", question="one")
    page = reader.get("/assistant").get_data(as_text=True)
    assert "The assistant is busy." in page  # The failed answer is shown.
    assert "0 of 1 questions left" in page

    post(reader, "/assistant", question="two")
    assert "used today" in reader.get("/assistant").get_data(as_text=True)
    assert user_store.questions_since(0) == 1  # The second was not asked.


def test_not_set_up(reader, monkeypatch):
    monkeypatch.setattr(assistant, "provider", lambda: None)
    page = reader.get("/assistant").get_data(as_text=True)
    assert "not set up" in page


def test_search_page(reader):
    page = reader.get("/search?q=coal+mine").get_data(as_text=True)
    assert "Bengal" in page
    assert "Nothing in this week" in reader.get("/search?q=zzzz").get_data(as_text=True)


def test_local_env_file(tmp_path, monkeypatch):
    env = tmp_path / ".env"
    env.write_text('# comment\nNEWSSPHERE_TEST_KEY="abc"\nNEWSSPHERE_SET=new\n')
    monkeypatch.delenv("NEWSSPHERE_TEST_KEY", raising=False)
    monkeypatch.setenv("NEWSSPHERE_SET", "old")

    assistant.load_local_env(str(env))

    assert assistant.os.environ["NEWSSPHERE_TEST_KEY"] == "abc"
    assert assistant.os.environ["NEWSSPHERE_SET"] == "old"
    monkeypatch.delenv("NEWSSPHERE_TEST_KEY")


def test_answer_html_is_safe_and_formatted():
    from backend.app import answer_html

    answer = {
        "segments": [{"text": "Intro <b>x</b>\n* **Toll:** 42", "sources": [1]}],
        "sources": [{"title": 'A "quoted" title'}],
    }
    html = str(answer_html(answer, 0))

    assert "&lt;b&gt;x&lt;/b&gt;" in html  # The model's HTML is escaped.
    assert "\u2022 <strong>Toll:</strong> 42" in html
    assert 'href="#source-0-1"' in html and "&#34;quoted&#34;" in html


def test_gemini_timeout_is_a_friendly_error(monkeypatch):
    import httpx
    import pytest
    from backend import assistant

    class SlowModels:
        def generate_content(self, **kwargs):
            raise httpx.ReadTimeout("too slow")

    class SlowClient:
        models = SlowModels()

    with pytest.raises(assistant.AssistantError, match="busy"):
        assistant.ask_gemini("Any news?", [], [], __import__("datetime").date.today(), client=SlowClient())
