"""
How long the site's model takes to compute vectors for new live
articles: one at a time (as pages did) or in batches (as the background
preparation does now).

    python -m loadtest.encoding_benchmark --articles 400
"""

import argparse
import json
import os
import time

import torch

from backend import live_news, neural


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--articles", type=int, default=400)
    parser.add_argument("--threads", type=int, default=2,
                        help="CPU threads, as on the free Hugging Face Space")
    args = parser.parse_args()
    torch.set_num_threads(args.threads)

    model = neural.recommender()
    articles = [
        a for a in live_news.load().articles.to_dict(orient="records")
        if a.get("Title") and a["News_ID"] not in model.rows
    ][:args.articles]

    results = {"articles": len(articles), "threads": args.threads, "model": model.name}

    model._live.clear()
    started = time.perf_counter()
    for article in articles:
        model.article_vector(article["News_ID"], article)
    results["one_at_a_time_s"] = round(time.perf_counter() - started, 2)

    for batch_size in (16, 32, 64):
        model._live.clear()
        started = time.perf_counter()
        model.prepare_live(articles, batch_size=batch_size, pause=0)
        results[f"batches_of_{batch_size}_s"] = round(time.perf_counter() - started, 2)

    os.makedirs("results/load", exist_ok=True)
    with open("results/load/encoding.json", "w") as f:
        json.dump(results, f, indent=2)
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
