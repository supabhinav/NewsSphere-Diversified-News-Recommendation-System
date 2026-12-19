"""
Load test: simulated readers who sign up, log in and browse.

    pip install locust
    locust -f loadtest/locustfile.py --host http://127.0.0.1:7860 \
        --headless -u 20 -r 5 -t 60s --csv results/load/run

The assistant (/assistant) is left out: it calls a model with a daily
quota. Every reader gets a new account, so run it against a test site,
not one with real readers, started with SIGNUPS_PER_HOUR=1000 (sign-ups
are limited per address).
"""

import random
import re
import uuid

from locust import HttpUser, between, task

CSRF = re.compile(r'name="csrf_token" value="([^"]+)"')
NEWS = re.compile(r'href="/news/([^"]+)"')
STORY = re.compile(r'href="/stories/(s[0-9a-f]+)"')
QUERIES = ["mine blast", "cricket", "interest rates", "election", "trump", "AI",
           "\u0915\u094d\u0930\u093f\u0915\u0947\u091f"]


class Reader(HttpUser):
    wait_time = between(1, 3)

    def csrf(self, path):
        page = self.client.get(path, name=path).text
        match = CSRF.search(page)
        return match.group(1) if match else ""

    def on_start(self):
        self.name = "load_" + uuid.uuid4().hex[:10]
        self.client.post("/signup", name="/signup", data={
            "csrf_token": self.csrf("/signup"), "username": self.name,
            "password": "load-test-pw", "confirm_password": "load-test-pw",
            "topics": random.sample(["world", "nation", "sports", "business", "technology"], 2),
        })
        self.client.post("/login", name="/login", data={
            "csrf_token": self.csrf("/login"), "username": self.name, "password": "load-test-pw",
        })
        self.news, self.stories = [], []

    @task(4)
    def top_stories(self):
        page = self.client.get("/", name="/ (top stories)").text
        self.news = NEWS.findall(page)[:20] or self.news

    @task(3)
    def for_you(self):
        self.client.get("/recommendations", name="/recommendations")

    @task(2)
    def read_article(self):
        if self.news:
            self.client.get(f"/news/{random.choice(self.news)}", name="/news/[id]")

    @task(1)
    def stories_list(self):
        page = self.client.get("/stories", name="/stories").text
        self.stories = STORY.findall(page)[:20] or self.stories

    @task(2)
    def story(self):
        if self.stories:
            self.client.get(f"/stories/{random.choice(self.stories)}", name="/stories/[id]")

    @task(2)
    def search(self):
        self.client.get("/search", params={"q": random.choice(QUERIES)}, name="/search")

    @task(1)
    def trends(self):
        self.client.get("/trends", name="/trends")

    @task(1)
    def digest(self):
        self.client.get("/digest", name="/digest")
