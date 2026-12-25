# NewsSphere - Diversified News Recommendation System

[![Tests](https://github.com/supabhinav/NewsSphere-Diversified-News-Recommendation-System/actions/workflows/tests.yml/badge.svg)](https://github.com/supabhinav/NewsSphere-Diversified-News-Recommendation-System/actions/workflows/tests.yml)

**Live demo:** [supabhinav-newssphere.hf.space](https://supabhinav-newssphere.hf.space)
(free Hugging Face Space, it can take a minute to wake up). The model demo at
[/model](https://supabhinav-newssphere.hf.space/model/) works without an account.

NewsSphere is a news website that recommends articles to each reader but tries not to trap them
in one topic. It shows live English and Hindi news, groups reports of the same event from
different publishers, and has an assistant that answers questions about the news with sources.

The recommender is a neural news model (NRMS with a RoBERTa news encoder) trained on
Microsoft's MIND dataset, followed by diversity re-ranking.

## Results

Tested on a day of MIND-small that the models never saw during training:

| Model | AUC | MRR | NDCG@10 |
|---|---|---|---|
| Random | 0.501 | 0.219 | 0.287 |
| Popularity | 0.580 | 0.263 | 0.339 |
| Hybrid baseline (collaborative + content) | 0.554 | 0.249 | 0.327 |
| Neural, word embeddings | 0.663 | 0.314 | 0.411 |
| Neural, DistilBERT | 0.684 | 0.333 | 0.431 |
| Neural, RoBERTa (also reads the summary) | 0.697 | 0.342 | 0.442 |
| **+ closest reads and favourite topics** | **0.698** | **0.349** | **0.448** |

The app also counts what other readers clicked in the last 24 hours. Replaying the test day hour by
hour, with only clicks from earlier hours, that gives **AUC 0.721** and NDCG@10 0.468. The other
models in the table do not see those clicks, and the usual MIND test does not allow them, so this
number is not comparable with the table or with published results. A site with few readers stays
near 0.698. Details: [results/mind/blend.md](results/mind/blend.md).

- Choosing 10 articles out of a whole day (5,369 articles), Recall@10 is 0.031 for the neural
  model and 0.003 for the hybrid baseline.
- MMR re-ranking (weight 0.2) makes the top 10 about 17% more diverse with no measurable loss of
  NDCG@10.
- Grouping reports of the same event: F1 0.632 against Google News's own groups, and 0.434
  in Hindi, where only the words are compared.
- Assistant search finds the right story in the top 6 for 95% of questions.

## Features

- Sign up with a password or **Continue with Google**, pick topics and languages
- Confirm your email to reset a forgotten password and get the **daily digest by email** at the hour
  you choose, with one-click unsubscribe
- **Top stories** from Google News and RSS feeds of The Hindu, Indian Express, BBC, NDTV,
  Al Jazeera, Times of India, News18 Hindi, Amar Ujala and ABP Live (refreshed every hour).
  They are ordered by age and readers together, so a popular story moves up but does not stay first.
- **For you**: personal recommendations, each with a reason ("Because you read ...")
- **Profile** (the avatar at the top right opens a slide-out account panel, which on phones also holds the menu): optional photo and email, and an About me written in
  your own words that shapes For you
- **Stories**: one event from many publishers, with a coverage comparison and a timeline
- Follow a story, topic trends, a daily digest, and search
- **Ask the news**: answers from this week's reports, with numbered sources (Gemini API)
- English and Hindi
- Works on phones and desktops, light and dark theme

## Screenshots

![Top stories](Images/live_home.png)

![For you](Images/live_for_you.png)

![Developing stories](Images/live_stories.png)

![One story, every publisher](Images/live_story.png)

![The news assistant](Images/live_assistant.png)

![The model demo page](Images/live_model.png)

## How it works

```
Articles the reader opened --> news encoder --> user encoder --> user vector
All candidate articles     --> news encoder ---------------> article vectors
                                                     |
                     score = dot product, remove already-read articles
                                                     |
              blend: closest reads, favourite topics, clicks of the last 24 hours
                                                     |
                        keep one report per story, MMR re-ranking
                                                     |
              2 places for live news, 1 exploration slot, explanations
```

- **News encoder**: RoBERTa over the headline and summary, its top 6 layers fine-tuned on MIND
  clicks (T4 GPU, 5 epochs). A new article takes about 45 ms on the CPU, in the background.
- **User encoder**: self-attention over the articles the reader opened.
- **Blend** (`backend/blend.py`): the model picks 500 dataset articles, then all candidates are
  ordered by a weighted sum of its score, the similarity to the closest articles the reader opened,
  how much they prefer the subcategory, and recent clicks compared with what is expected.
- **Training**: each click against 4 articles shown at the same time but not clicked.
- **New readers**: the most read articles of their chosen topics stand in for a history
  (as good as about two real clicks).
- **About me**: each sentence of the reader's profile is encoded by the same news encoder,
  like a headline they liked; explanations can point to it ("Matches your About me: ...").
  It counts for half of the profile at first and halves every 10 reads (never below 5%),
  so real reading takes over.
- **Exploration**: one place is chosen by Thompson sampling, so new stories get a chance.
- **Stories**: TF-IDF of headlines (0.8) plus model vectors (0.2), within 72 hours,
  average-linkage clustering.
- **Assistant**: TF-IDF search picks 6 stories, Gemini answers only from them and cites them.
- **Fallback**: without PyTorch, a hybrid of collaborative filtering and content similarity
  (FAISS).

### Things I learned while evaluating

- Splitting MIND by user gave AUC 0.73, but the same model only got 0.66 on the next day. The
  random split leaks the future, so all results here use a time split.
- A LightGBM ranker first looked like +0.05 AUC, but most of it was memorising which articles
  were popular that day. On unseen articles it was +0.01, so the app does not use it.

- After 3 epochs, RoBERTa with summaries was not measurably better in AUC than DistilBERT with
  headlines (+0.001 ± 0.001), and averaging the two gained +0.006 ± 0.001. After 5 epochs RoBERTa
  alone does as well as an average with DistilBERT (-0.000 ± 0.001), so the app uses one model.
- Clicks from the same day are worth more than any change to the text model tried so far (+0.027
  AUC against +0.005 for better use of the reading history). As a check for leaks, giving those
  clicks to the wrong articles removes the whole gain.

## Tech stack

- **Backend**: Python, Flask, SQLite or PostgreSQL
- **ML**: PyTorch, Transformers (DistilBERT, RoBERTa), FAISS, scikit-learn, LightGBM, Pandas, NumPy
- **LLM**: Google Gemini API
- **Frontend**: HTML, CSS, JavaScript (Jinja templates)
- **Testing and CI**: pytest, GitHub Actions (lint, mypy, tests on SQLite and Postgres, Docker
  build), Locust load test
- **Deployment**: Hugging Face Spaces (Gradio + Flask), Docker
- **Monitoring**: Prometheus metrics at `/metrics`, health check at `/healthz`

## Engineering notes

- News is fetched and processed in a background thread every hour; the new data is swapped in
  only when it is ready, so pages never wait for it.
- Security: hashed passwords, CSRF tokens, login, sign-up and email rate limits, secrets only in
  environment variables. Changing a password logs out all other devices. Google accounts are linked
  by Google's user ID, never by email address.
- Email goes through the Gmail API over HTTPS with the send-only permission. Each reader's digest is
  claimed in the database before it is sent, so two processes cannot send it twice.
- Load test with 20 users: p99 latency went from 4.8 s to 0.8 s after moving the heavy work out
  of requests and encoding new articles in batches.

## Project structure

```
backend/      Flask app, recommender, live news, stories, search, assistant, storage
mind/         MIND preparation, model, training, evaluation studies
evaluation/   offline evaluation and tuning
frontend/     templates, CSS, JavaScript
deploy/       Hugging Face Space and Docker setup
loadtest/     Locust load test
notebooks/    GPU training notebook (Colab / Kaggle)
tests/        pytest tests
data/, models/, results/   data, trained models, evaluation results (Git LFS)
```

## Running it locally

```bash
git clone https://github.com/supabhinav/NewsSphere-Diversified-News-Recommendation-System.git
cd NewsSphere-Diversified-News-Recommendation-System
python -m venv venv
venv\Scripts\activate          # Linux/macOS: source venv/bin/activate
pip install -r requirements.txt
python -m backend.app
```

Then open http://127.0.0.1:5000.

For the assistant, get a free key from Google AI Studio and put `GEMINI_API_KEY=your-key` in a
`.env` file in the project folder (it is in `.gitignore`).

### Google login and email (optional)

1. In [Google Cloud](https://console.cloud.google.com/), create a project, enable the **Gmail API**
   and set up the OAuth consent screen.
2. Create an OAuth client of type **Web application** with these redirect addresses:
   `http://127.0.0.1:5000/auth/google/callback`, `http://127.0.0.1:8765/`, and for the live site
   `https://<your-site>/auth/google/callback`.
3. Copy `.env.example` to `.env` and fill in `GOOGLE_CLIENT_ID` and `GOOGLE_CLIENT_SECRET`. This is
   enough for Continue with Google. Open the site at `http://127.0.0.1:5000`, not `localhost`.
4. To send email, run `python -m backend.gmail_setup` once and choose the Gmail account to send from.
5. Set `NEWSSPHERE_DIGESTS=1` to send daily digests while the site runs, or run
   `python -m backend.digest_mail` every few minutes with cron.

While the consent screen is in "Testing", Google ends the Gmail permission after 7 days, so publish
it for regular use. To try everything without sending email, set `MAIL_OUTBOX=1`: emails are written
to `data/outbox`.

Tests:

```bash
pip install pytest
python -m pytest
```

## Training and evaluation

```bash
python -m mind.prepare             # needs the MIND-small archive in data/mind
python -m mind.train               # about 1 hour on a 16-core CPU
python -m mind.export
python -m mind.run --split test
python -m mind.diversity_study
python -m mind.cold_start
python -m mind.blend_study        # weights of the blend, after changing the model
```

The language model is trained with `notebooks/train_on_gpu.ipynb` on a free Kaggle or Colab GPU. The
notebook has the settings of the model in use (RoBERTa, reading the summary as well as the
headline; about 6 hours on a T4). It tests itself on a little data first, then
trains, tests on the next day and fits the blend's weights. Put its result in place with:

```bash
python -m mind.install_gpu_results newssphere_gpu_results.zip
```

This refuses a model whose test AUC is not better than the current one. It needs no PyTorch.

## Deployment

The site needs about 1.2 GB of memory, so it runs on a free Hugging Face Space (Gradio SDK,
ZeroGPU hardware). `python -m deploy.make_space` builds the Space folder in `build/space`, which
is uploaded with `hf upload`. With `--fetch-model` the large model files are left out and the Space
downloads them from GitHub when it starts, which saves its limited storage. Secrets set in the Space: `SECRET_KEY`, `GEMINI_API_KEY`, and
optionally `DATABASE_URL` for a Postgres database so accounts survive restarts, and the four
`GOOGLE_` and `GMAIL_` values for Google login and email. A sleeping Space sends no digests; one
missed is sent if the Space wakes within 6 hours.

## Limitations and next steps

- Only one test day and one training run per model. The blend's four weights are fitted on that day
  too, always on other readers than the ones scored.
- Recent clicks favour articles that were shown near the top; position is logged but not corrected.
- The model was trained on 2019 news; quality on live news is not measured offline yet.
- Next: use logged clicks to train online, use the ranker once live articles have click data,
  group stories across languages, add more Indian languages.

## Author

Abhinav Jha

M.Tech - Computer Science and Engineering
National Institute of Technology, Silchar

GitHub: https://github.com/supabhinav
