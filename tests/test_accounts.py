"""
Continue with Google, confirmed emails, password reset and the digest by
email. Google and Gmail are replaced; nothing is sent.
"""

import base64
import json
import re
import time
from datetime import datetime, timezone
from urllib.parse import parse_qs, urlparse

import pytest
import requests

from backend import (
    account_email, digest_mail, gmail_setup, google_login, mailer,
    security, user_store,
)
from backend.app import app
from test_app import client, log_in, make_live, post, sign_up  # noqa: F401

PASSWORD = "secret-password"


class Answer:
    def __init__(self, status, data=None):
        self.status_code, self.data = status, data or {}

    def json(self):
        return self.data


@pytest.fixture
def site(client, monkeypatch):  # noqa: F811
    """The site with Google and email set up; site.sent holds the emails."""

    import sys

    for name in ("SPACE_HOST", "MAIL_OUTBOX"):
        monkeypatch.delenv(name, raising=False)

    for name, value in {
        "GOOGLE_CLIENT_ID": "our-client", "GOOGLE_CLIENT_SECRET": "x",
        "GMAIL_SENDER": "news@example.com", "GMAIL_REFRESH_TOKEN": "x",
        "PUBLIC_URL": "https://news.example",
    }.items():
        monkeypatch.setenv(name, value)

    client.sent = []
    monkeypatch.setattr(mailer, "send", client.sent.append)
    monkeypatch.setattr(mailer, "send_later", client.sent.append)
    monkeypatch.setattr(sys.modules["backend.app"], "email_requests",
                        security.LoginLimiter(attempts=5, window=3600))
    return client


def link_in(message):
    text = message.get_body(("plain",)).get_content()
    return re.search(r"https://news\.example(/\S+)", text).group(1)


def id_token(**claims):
    body = base64.urlsafe_b64encode(json.dumps(claims).encode()).decode().rstrip("=")
    return f"header.{body}.signature"


def use_google(site, monkeypatch, sub="g-1", email="asha@gmail.com", start=None, **changes):
    """Go through Google's pages as `sub` and return the site's answer."""

    response = start or post(site, "/auth/google")
    query = parse_qs(urlparse(response.location).query)
    claims = {
        "iss": "https://accounts.google.com", "aud": "our-client", "sub": sub,
        "exp": time.time() + 600, "nonce": query["nonce"][0],
        "email": email, "email_verified": True, **changes,
    }
    monkeypatch.setattr(requests, "post",
                        lambda *a, **k: Answer(200, {"id_token": id_token(**claims)}))
    return site.get(f"/auth/google/callback?code=c&state={query['state'][0]}")


def with_email(site, user="asha", email="asha@example.com"):
    sign_up(site, user, PASSWORD)
    log_in(site, user, PASSWORD)
    user_store.set_email(user, email)
    user_store.verify_email(user, email)


# ------------------------------------------------------------
# Passwords and sessions
# ------------------------------------------------------------

def test_signup_checks_the_password_length_on_the_server(client):  # noqa: F811
    assert sign_up(client, "asha", "short").location == "/signup"
    assert user_store.load_users() == {}


def test_changing_the_password_logs_out_other_devices(client):  # noqa: F811
    sign_up(client, "asha", PASSWORD)
    log_in(client, "asha", PASSWORD)
    other = app.test_client()
    log_in(other, "asha", PASSWORD)
    assert other.get("/profile").status_code == 200

    post(client, "/profile/password", current_password=PASSWORD,
         new_password="new-password", confirm_password="new-password")

    assert client.get("/profile").status_code == 200
    assert other.get("/profile").location == "/login"


def test_login_returns_to_the_page_an_email_linked_to(client):  # noqa: F811
    sign_up(client, "asha", PASSWORD)
    assert client.get("/news/N1").location == "/login"
    assert log_in(client, "asha", PASSWORD).location == "/news/N1"


# ------------------------------------------------------------
# Google
# ------------------------------------------------------------

def test_google_is_hidden_until_it_is_set_up(client, monkeypatch):  # noqa: F811
    monkeypatch.delenv("GOOGLE_CLIENT_ID", raising=False)
    assert b"Continue with Google" not in client.get("/login").data
    assert post(client, "/auth/google").status_code == 404


def test_google_sign_up_then_log_in(site, monkeypatch):
    start = post(site, "/auth/google")
    query = parse_qs(urlparse(start.location).query)
    assert query["redirect_uri"] == ["https://news.example/auth/google/callback"]
    assert query["scope"] == ["openid email profile"]
    assert query["code_challenge_method"] == ["S256"]

    assert use_google(site, monkeypatch, start=start).location == "/signup/google"
    assert b"asha@gmail.com" in site.get("/signup/google").data
    # Readers in the dataset stay reserved.
    assert post(site, "/signup/google", username="U1").location == "/signup/google"
    assert post(site, "/signup/google", username="asha", topics=["sports"]).location == "/"
    assert user_store.verified_email("asha") == "asha@gmail.com"
    assert user_store.get_topics("asha") == ["sports"]
    assert "Set a password" in site.get("/profile").get_data(as_text=True)

    # Without a password, Google cannot be unlinked.
    post(site, "/profile/google/unlink")
    assert google_login.user_of("g-1") == "asha"

    post(site, "/logout")
    assert use_google(site, monkeypatch).location == "/"
    assert site.get("/profile").status_code == 200


def test_the_same_email_does_not_open_somebody_elses_account(site, monkeypatch):
    with_email(site, "ravi", "asha@gmail.com")
    post(site, "/logout")
    assert use_google(site, monkeypatch).location == "/signup/google"
    assert site.get("/profile").location == "/login"


@pytest.mark.parametrize("changes", [
    {"aud": "another-site"}, {"iss": "https://evil.example"},
    {"nonce": "another"}, {"exp": 1}, {"sub": ""},
])
def test_wrong_google_answers_are_refused(site, monkeypatch, changes):
    assert use_google(site, monkeypatch, **changes).location == "/login"
    assert site.get("/signup/google").location == "/login"


def test_google_answer_must_belong_to_this_browser(site, monkeypatch):
    monkeypatch.setattr(requests, "post", lambda *a, **k: pytest.fail("asked Google"))
    assert site.get("/auth/google/callback?code=c&state=s").location == "/login"
    post(site, "/auth/google")
    assert site.get("/auth/google/callback?code=c&state=wrong").location == "/login"


def test_unverified_google_email_is_not_trusted(site, monkeypatch):
    use_google(site, monkeypatch, email_verified=False)
    post(site, "/signup/google", username="asha")
    assert user_store.get_email("asha") == ""


def test_linking_google_needs_the_password(site, monkeypatch):
    sign_up(site, "asha", PASSWORD)
    log_in(site, "asha", PASSWORD)
    refused = post(site, "/auth/google", current_password="wrong")
    assert refused.location == "/profile#sign-in"

    start = post(site, "/auth/google", current_password=PASSWORD)
    use_google(site, monkeypatch, start=start)
    assert google_login.user_of("g-1") == "asha"
    post(site, "/profile/google/unlink")
    assert google_login.user_of("g-1") is None


# ------------------------------------------------------------
# Confirmed email and password reset
# ------------------------------------------------------------

def test_email_is_confirmed_by_the_button_not_by_opening_the_link(site):
    sign_up(site, "asha", PASSWORD)
    log_in(site, "asha", PASSWORD)
    user_store.set_email("asha", "asha@example.com")
    post(site, "/profile/email/verify", current_password="wrong")
    assert site.sent == []

    post(site, "/profile/email/verify", current_password=PASSWORD)
    link = link_in(site.sent[0])
    assert site.sent[0]["To"] == "asha@example.com"

    assert site.get(link).status_code == 200
    assert user_store.verified_email("asha") == ""
    post(site, link)
    assert user_store.verified_email("asha") == "asha@example.com"

    # Saving the same address keeps it confirmed, another one does not.
    user_store.set_email("asha", "asha@example.com")
    assert user_store.verified_email("asha")
    user_store.set_email("asha", "new@example.com")
    assert user_store.verified_email("asha") == ""
    assert post(site, link).status_code == 400


def test_password_reset(site):
    with_email(site)
    visitor = app.test_client()
    # A forged Host header does not get into the email.
    visitor.get("/login")
    with visitor.session_transaction() as session:
        session["csrf_token"] = "t"
    visitor.post("/forgot", data={"csrf_token": "t", "email": "ASHA@example.com"},
                 headers={"X-Forwarded-Host": "evil.example"})
    link = link_in(site.sent[0])

    assert "do not match" in follow(visitor, link, "new-password", "other-password")
    assert post(visitor, link, new_password="new-password",
                confirm_password="new-password").location == "/login"
    assert site.sent[1]["Subject"] == "Your NewsSphere password was changed"
    assert visitor.get(link).status_code == 400  # Works once.
    assert site.get("/profile").location == "/login"  # Logged out.
    assert log_in(visitor, "asha", "new-password").location == "/"


def follow(visitor, link, new, confirm):
    post(visitor, link, new_password=new, confirm_password=confirm)
    return visitor.get(link).get_data(as_text=True)


def test_reset_does_not_tell_who_has_an_account(site):
    with_email(site)
    sign_up(site, "ravi", PASSWORD)
    user_store.set_email("ravi", "ravi@example.com")  # Never confirmed.
    pages = []

    for email in ("asha@example.com", "ravi@example.com", "nobody@example.com"):
        visitor = app.test_client()
        assert post(visitor, "/forgot", email=email).location == "/login"
        pages.append(re.findall(r'class="notice".*', visitor.get("/login").get_data(as_text=True)))

    assert pages[0] and pages[0] == pages[1] == pages[2]
    assert [m["To"] for m in site.sent] == ["asha@example.com"]


def test_requested_emails_are_limited(site):
    with_email(site)

    for _ in range(8):
        post(site, "/forgot", email="asha@example.com")

    assert len(site.sent) == 5


def test_reset_links_expire(site, monkeypatch):
    with_email(site)

    with app.app_context():
        token = account_email.reset_token("asha", "asha@example.com")
        assert account_email.read_reset_token(token) == "asha"
        later = time.time() + account_email.RESET_SECONDS + 5
        monkeypatch.setattr("itsdangerous.timed.time.time", lambda: later)
        assert account_email.read_reset_token(token) is None


def test_google_reader_can_set_a_password(site, monkeypatch):
    use_google(site, monkeypatch)
    post(site, "/signup/google", username="asha")
    post(site, "/profile/password/email")
    post(site, link_in(site.sent[0]), new_password=PASSWORD, confirm_password=PASSWORD)
    assert google_login.status("asha") == {"linked": True, "has_password": True}
    assert log_in(site, "asha", PASSWORD).location == "/"


# ------------------------------------------------------------
# Digest
# ------------------------------------------------------------

def at(text):
    return datetime.fromisoformat(text).replace(tzinfo=timezone.utc).timestamp()


def test_when_a_digest_is_due():
    def due(now, hour=8, zone="Asia/Kolkata", updated=0):
        return digest_mail.due_day(hour, zone, updated, at(now))

    # 8:00 in India is 2:30 UTC.
    assert due("2026-12-23T02:29") is None
    assert due("2026-12-23T02:30") == "2026-12-23"
    assert due("2026-12-23T08:00") == "2026-12-23"  # Late.
    assert due("2026-12-23T09:00") is None  # Too late.
    # Turned on after today's hour: starts tomorrow.
    assert due("2026-12-23T04:00", updated=at("2026-12-23T03:00")) is None
    # Late across midnight still belongs to the day before.
    assert due("2026-12-24T01:00", hour=23, zone="UTC") == "2026-12-23"


@pytest.fixture
def subscriber(site, monkeypatch):
    from backend import live_news

    now = time.time()
    make_live([("L1", "SPORTS"), ("L2", "TECH")],
              datetime.now(timezone.utc).strftime("%a, %d %b %Y %H:%M:%S GMT")
              ).to_csv(live_news.LIVE_NEWS_PATH, index=False)
    with_email(site)
    user_store.set_topics("asha", ["sports"])
    digest_mail.subscribe("asha", datetime.fromtimestamp(now, timezone.utc).hour, "UTC",
                          now=now - 2 * 86400)
    return site


def test_digest_is_sent_once_and_can_be_stopped(subscriber):
    assert digest_mail.send_due(app) == 1
    assert digest_mail.send_due(app) == 0
    message, = subscriber.sent
    assert message["To"] == "asha@example.com"
    text = message.get_body(("plain",)).get_content()
    html = message.get_body(("html",)).get_content()
    assert "https://news.example/news/" in text and "https://news.example/news/" in html

    # What a mail program does for one-click unsubscribe: no session.
    link = message["List-Unsubscribe"].strip("<>").replace("https://news.example", "")
    robot = app.test_client()
    assert robot.get(link).status_code == 200
    assert digest_mail.settings("asha")
    assert robot.post(link, data={"List-Unsubscribe": "One-Click"}).status_code == 200
    assert digest_mail.settings("asha") is None
    assert robot.post("/unsubscribe/forged").status_code == 400


def test_failed_digest_is_tried_again_only_when_safe(subscriber, monkeypatch):
    tries = []

    def failing(retry):
        def send(message):
            tries.append(retry)
            raise mailer.MailError("no", retry=retry)
        return send

    monkeypatch.setattr(mailer, "send", failing(True))
    for _ in range(5):
        digest_mail.send_due(app)
    assert len(tries) == digest_mail.MAX_ATTEMPTS

    with user_store._connect() as connection:
        connection.execute("DELETE FROM digest_sends")
    monkeypatch.setattr(mailer, "send", failing(False))
    for _ in range(3):
        digest_mail.send_due(app)
    assert len(tries) == digest_mail.MAX_ATTEMPTS + 1


def test_digest_needs_a_confirmed_email_and_room_in_the_limit(subscriber, monkeypatch):
    monkeypatch.setattr(digest_mail, "PER_DAY", 0)
    assert digest_mail.send_due(app) == 0
    monkeypatch.setattr(digest_mail, "PER_DAY", 400)
    user_store.set_email("asha", "other@example.com")
    assert digest_mail.send_due(app) == 0


def test_digest_settings_form(site):
    with_email(site)
    post(site, "/profile/digest", daily="1", hour="7", timezone="Asia/Kolkata")
    assert digest_mail.settings("asha") == {"hour": 7, "timezone": "Asia/Kolkata"}
    post(site, "/profile/digest", daily="1", hour="99")
    assert digest_mail.settings("asha")["hour"] == 7
    post(site, "/profile/digest", daily="1", hour="7", timezone="../../etc/passwd")
    assert digest_mail.settings("asha")["timezone"] == "UTC"
    post(site, "/profile/digest", hour="7")
    assert digest_mail.settings("asha") is None


# ------------------------------------------------------------
# Gmail
# ------------------------------------------------------------

@pytest.fixture
def gmail(monkeypatch):
    monkeypatch.delenv("MAIL_OUTBOX", raising=False)
    for name in mailer.GMAIL_VARIABLES:
        monkeypatch.setenv(name, "news@example.com" if name == "GMAIL_SENDER" else "x")
    monkeypatch.setattr(mailer, "_token", {"value": "", "expires": 0.0})
    calls, answers = [], []

    def fake_post(url, **options):
        calls.append((url, options))
        if url == mailer.TOKEN_URL:
            return Answer(200, {"access_token": f"t{len(calls)}", "expires_in": 3600})
        answer = answers.pop(0)
        if isinstance(answer, Exception):
            raise answer
        return Answer(answer)

    monkeypatch.setattr(requests, "post", fake_post)
    return calls, answers


def test_gmail_sends_and_renews_its_token(gmail):
    calls, answers = gmail
    answers += [401, 200, 200]
    message = mailer.build("a@example.com", "Hi\nBcc: x@example.com", "text", "<p>html</p>")
    mailer.send(message)
    mailer.send(message)
    assert [url for url, _ in calls].count(mailer.TOKEN_URL) == 2
    raw = base64.urlsafe_b64decode(calls[-1][1]["json"]["raw"]).decode()
    assert "To: a@example.com" in raw and "\nBcc:" not in raw


@pytest.mark.parametrize("answer, retry", [
    (429, True), (503, True), (400, False), (requests.ReadTimeout(), False),
    (requests.ConnectTimeout(), True),
])
def test_gmail_errors(gmail, answer, retry):
    gmail[1].append(answer)
    with pytest.raises(mailer.MailError) as error:
        mailer.send(mailer.build("a@example.com", "Hi", "text", "html"))
    assert error.value.retry is retry


def test_outbox_and_no_email(tmp_path, monkeypatch):
    for name in mailer.GMAIL_VARIABLES + ("MAIL_OUTBOX",):
        monkeypatch.delenv(name, raising=False)
    message = mailer.build("a@example.com", "Hi", "text", "html")
    with pytest.raises(mailer.MailError):
        mailer.send(message)
    monkeypatch.setenv("MAIL_OUTBOX", "1")
    monkeypatch.setattr(mailer, "OUTBOX", str(tmp_path / "outbox"))
    mailer.send(message)
    assert len(list((tmp_path / "outbox").glob("*.eml"))) == 1


def test_gmail_setup_keeps_the_rest_of_env(tmp_path):
    path = tmp_path / ".env"
    path.write_text("# keys\nGEMINI_API_KEY=k\nGMAIL_SENDER=old\n")
    gmail_setup.save_env({"GMAIL_SENDER": "new", "GMAIL_REFRESH_TOKEN": "t=="}, str(path))
    assert path.read_text() == (
        "# keys\nGEMINI_API_KEY=k\nGMAIL_SENDER=new\nGMAIL_REFRESH_TOKEN=t==\n")
