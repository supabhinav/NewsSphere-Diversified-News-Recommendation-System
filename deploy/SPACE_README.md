---
title: NewsSphere
emoji: 📰
colorFrom: blue
colorTo: indigo
sdk: docker
app_port: 7860
pinned: false
short_description: News recommender with DistilBERT, English and Hindi
---

# NewsSphere

A personalized news recommender. A DistilBERT news model trained on the MIND dataset
ranks articles, a diversity re-ranking keeps the list varied, and live news in English
and Hindi is fetched every hour from Google News and publishers' feeds. Reports of
one event are grouped into stories, and a news assistant answers questions with sources.

Accounts and clicks are stored inside the container, so they are reset when the Space
restarts, unless a Postgres database is connected: add its connection string (for example
from a free Neon or Supabase database) as a secret named `DATABASE_URL`.

Set a secret named `SECRET_KEY` to any long random text, so readers stay logged in across
restarts.

The news assistant (/assistant) needs a free Gemini API key from Google AI Studio, added in
this Space's Settings under Variables and secrets as a secret named `GEMINI_API_KEY`.
