"""
Entry point on a free Hugging Face Space, where only the Gradio SDK
(on ZeroGPU hardware) is free. Copied to the Space as app.py.

One web server serves both:
    /        the NewsSphere site (Flask)
    /model   a Gradio page to try the news model on any headline

Run locally:  python -m deploy.gradio_app
"""

import os

# Before the site is imported: load the data and model at start, and
# use the Space's two CPU cores without oversubscribing them.
os.environ.setdefault("NEWSSPHERE_WARM_UP", "1")
os.environ.setdefault("OMP_NUM_THREADS", "2")

import gradio as gr  # noqa: E402
import numpy as np  # noqa: E402
import spaces  # noqa: E402
import uvicorn  # noqa: E402
from a2wsgi import WSGIMiddleware  # noqa: E402
from fastapi import FastAPI  # noqa: E402

from backend import fetch_model  # noqa: E402

# Before the site loads its model (make_space.py --fetch-model).
fetch_model.install()

from backend import database, live_news, neural, news_search  # noqa: E402
from backend.app import app as site  # noqa: E402
from backend.display import headline  # noqa: E402

RESULTS = 5


def same_story(text):
    """Reports of the same event: the site's search (results/search.md)."""

    found = news_search.index_for(database.current_stories()).search(text, limit=RESULTS)

    if not found:
        return "_No report of this week matches these words._"

    return "\n".join(
        f"{rank}. [{story.title}](/stories/{story.id}) - "
        f"{len(story.articles)} report{'s' if len(story.articles) > 1 else ''}"
        for rank, (story, _) in enumerate(found, start=1)
    )


def same_readers(text):
    """
    The live articles the trained model places closest to the headline:
    what the readers who would click it also tend to click. The model is
    small enough for the CPU, so the page does not wait for a GPU.
    """

    model = neural.recommender()

    if model is None:
        return "_The model is still loading. Please try again in a minute._"

    articles, vectors = [], []

    for article in live_news.load().rows.values():
        vector = model.article_vector(article["News_ID"], article)

        if vector is not None:
            articles.append(article)
            vectors.append(vector)

    if not articles:
        return "_No live news has been loaded yet._"

    # The vectors share a large common direction; remove it first, as the
    # story grouping does (stories.py).
    matrix = np.stack(vectors)
    mean = matrix.mean(axis=0)
    matrix = matrix - mean
    query = model.encode_live(text, None) - mean
    scores = matrix @ query / (
        np.linalg.norm(matrix, axis=1) * np.linalg.norm(query) + 1e-9
    )

    return "\n".join(
        f"{rank}. [{headline(articles[row])}](/news/{articles[row]['News_ID']}) - "
        f"{articles[row].get('Publisher') or 'unknown publisher'}"
        for rank, row in enumerate(np.argsort(-scores)[:RESULTS], start=1)
    )


# ZeroGPU stops a Space that declares no GPU function. This one is used only
# with NEWSSPHERE_USE_GPU=1: a free GPU is often not available, and a failed
# allocation ("No CUDA GPUs are available") would turn the page into an error.
same_readers_on_gpu = spaces.GPU(duration=30)(same_readers)
USE_GPU = os.environ.get("NEWSSPHERE_USE_GPU") == "1"


def explore(text):
    text = (text or "").strip()[:300]

    if not text:
        return "Type a headline above.", ""

    return same_story(text), (same_readers_on_gpu if USE_GPU else same_readers)(text)


with gr.Blocks(title="NewsSphere: try the models") as demo:
    gr.Markdown(
        "# Try NewsSphere's models\n"
        "Type any headline and compare two ways of relating it to this week's news. "
        "[Open NewsSphere](/)"
    )
    box = gr.Textbox(label="Headline", placeholder="e.g. Central bank raises interest rates")
    button = gr.Button("Compare", variant="primary")

    with gr.Row():
        with gr.Column():
            gr.Markdown("### The same story\nWords shared with the reports (TF-IDF search).")
            story_output = gr.Markdown()
        with gr.Column():
            gr.Markdown(
                "### What the same readers click\nThe news model trained on MIND "
                "clicks, which recommends articles on the site."
            )
            reader_output = gr.Markdown()

    button.click(explore, box, [story_output, reader_output])
    box.submit(explore, box, [story_output, reader_output])

server = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)
# ssr_mode=False: Spaces turn on Gradio's server-side rendering, which starts a
# Node server on the Space's port and stops this one from binding it.
server = gr.mount_gradio_app(server, demo, path="/model", ssr_mode=False)
# Everything else is the site. Flask reads the reader's address from
# X-Forwarded-For itself (TRUSTED_PROXIES), so uvicorn leaves it alone.
server.mount("/", WSGIMiddleware(site))


if __name__ == "__main__":
    # A Space tells the app where to listen in GRADIO_SERVER_NAME and
    # GRADIO_SERVER_PORT, which Gradio's own launch() reads. On ZeroGPU the
    # port can differ from 7860, which a Hugging Face helper may hold.
    host = os.environ.get("GRADIO_SERVER_NAME", "0.0.0.0")
    port = int(os.environ.get("GRADIO_SERVER_PORT") or os.environ.get("PORT") or 7860)
    print(f"NewsSphere listening on {host}:{port}", flush=True)
    uvicorn.run(server, host=host, port=port, proxy_headers=False)
