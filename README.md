# NewsSphere - Diversified News Recommendation System

**Live demo: [supabhinav-newssphere.hf.space](https://supabhinav-newssphere.hf.space)** (free Hugging Face Space; it may take a minute to wake up). Try the models without an account at [/model](https://supabhinav-newssphere.hf.space/model/).

NewsSphere is a personalized news recommendation system built around a neural news model trained on the MIND dataset, with Diversity-Aware Re-Ranking. It is compared with Collaborative Filtering, Content-Based and Hybrid recommenders on a day the models have never seen.

| Next-day test on MIND-small | Earlier hybrid | Neural model (in the app) | Learned ranker |
|---|---|---|---|
| Ordering the articles shown to a user: AUC | 0.554 | 0.663 | **0.670** |
| Ordering the articles shown to a user: NDCG@10 | 0.327 | 0.411 | **0.417** |
| Choosing 10 from a whole day: Recall@10 | 0.003 | **0.031** | - |

Details are in [Evaluation on MIND](#evaluation-on-mind).

The system works with both historical news data and newly fetched live news, allowing users to receive personalized recommendations that include current articles.

## Features

- User Registration and Login
- Session-based Authentication
- Historical and Live News
- Personalized News Recommendations
- Neural News Model (self-attention, trained on MIND clicks)
- Collaborative Filtering
- Content-Based Recommendation
- Hybrid Recommendation
- FAISS-based Similarity Search
- Diversity-Aware Re-Ranking
- User Interaction Tracking
- User Profile Updates
- Live News Fetching from Google News and six publishers' RSS feeds
- Developing stories: reports of one event grouped, duplicates hidden
- Coverage comparison across publishers and a timeline of each story
- Following a story, topic trends, and a personalized daily digest
- Search over the week's news, and a news assistant that answers questions with sources
- News in English and Hindi, recommended across languages
- Publishers' photos, loaded lazily, with drawings when there is none (or data saver is on)
- Responsive interface for phones, tablets and desktops, with light and dark themes

## Screenshots

Taken on the live site, 19 December 2026.

### Top stories

![Top stories: live news from English and Hindi publishers](Images/live_home.png)

### For you

A new reader who chose World, Technology, Sports and Science. Each card says why it was picked.

![For you: recommendations with the reason for each](Images/live_for_you.png)

### Developing stories

Reports of the same event from different publishers, grouped together.

![Developing stories: one event, many publishers](Images/live_stories.png)

### One story, every publisher

![A story page: summary and how each publisher covered it](Images/live_story.png)

### Ask the news

The assistant answers from this week's reports and cites them.

![The news assistant answering with sources](Images/live_assistant.png)

### Try the models

The site's search next to the DistilBERT model, for any headline.

![The model page: same story and what the same readers click](Images/live_model.png)

## Recommendation Pipeline

```
Titles the user has read          Titles of all articles
          |                                 |
          v                                 v
     News encoder                      News encoder
          |                                 |
          v                                 |
     User encoder                           |
          |                                 |
          +---------------+-----------------+
                          |
                          v
               Score = dot product
                          |
                          v
       Remove read articles and repeated stories
                          |
                          v
            Diversity re-ranking (MMR)
                          |
                          v
         2 of 10 places kept for live news
```

The neural model follows NRMS (Wu et al., 2019). Self-attention over the words of a title,
its category and its subcategory gives an article vector. Self-attention over the articles a
user has read gives a user vector. It is trained to score a clicked article above four articles
that were shown at the same time and not clicked. Word vectors start from word co-occurrence in
the MIND articles, so no pretrained model is needed.

If models/ is missing or PyTorch is not installed, the app uses the earlier hybrid instead:

Hybrid Score = alpha x Collaborative Score + (1 - alpha) x Content Score

with alpha = 0.8, the 300 most similar users and a diversity weight of 0.2, chosen on
validation data (results/tuning.md).

## Live News Integration

NewsSphere supports both historical and newly fetched news.

Live News
    |
    v
live_news.csv
    |
    v
Live Article Embeddings
    |
    v
Historical + Live News
    |
    v
Recommendation System
    |
    v
Personalized Recommendations

The neural model scores live articles directly from their titles. For the diversity re-ranking they are also mapped into the existing 300-dimensional embedding space, using textual similarity to historical news articles.

The app refreshes live news in the background when it starts and then about once an hour while
it is being used. Live articles are kept for 7 days.

At least 2 of the 10 places are kept for the live articles that suit the user best. The model was
trained on news from 2019 and there are no recorded clicks on live news, so its quality on live
articles has not been measured. The evaluation below covers dataset articles only.

## Recommendation Components

### Collaborative Filtering

Collaborative Filtering finds the users whose reading history overlaps most with the current
user's, and scores articles by the similarity-weighted share of those users who read them.
Neighbours are computed on request, so new users get recommendations after their first clicks.

### Content-Based Recommendation

Content-Based Recommendation uses news article embeddings and user preference representations to find relevant articles through similarity search.

### Hybrid Recommendation

The Hybrid model combines Collaborative Filtering and Content-Based recommendations using weighted scores.

### Diversity-Aware Re-Ranking

The final recommendation candidates are re-ranked to reduce repetitive results and provide a more diverse list of articles.

## User Interaction

When a user opens a news article, the system tracks the interaction and updates information used for future recommendations.

Open Article
     |
     v
Track Interaction
     |
     v
Update User History
     |
     v
Update User Profile
     |
     v
Future Recommendations

## Technology Stack

### Backend

- Python
- Flask
- Pandas
- NumPy
- Scikit-learn
- FAISS
- PyTorch
- LightGBM

### Machine Learning

- Neural News Recommendation (NRMS-style)
- Learning to Rank (LambdaMART)
- Collaborative Filtering
- Content-Based Recommendation
- Hybrid Recommendation
- Vector Embeddings
- Similarity Search
- Diversity-Aware Re-Ranking

### Frontend

- HTML5
- CSS3
- JavaScript

### Data Storage

- CSV
- SQLite
- JSON
- Pickle

### Tools

- Git
- GitHub
- Visual Studio Code
- Python Virtual Environment

## Project Structure

NewsSphere-Diversified-News-Recommendation-System/
|
|-- backend/
|   |-- app.py             routes, security headers, metrics
|   |-- database.py        the functions app.py uses, gathered from:
|   |-- catalogue.py       dataset, live news, stories, top stories
|   |-- recommend.py       recommendations and explanations
|   |-- readers.py         clicks, accounts, followed stories
|   |-- digest.py          big stories and the daily digest
|   |-- storage.py         SQLite or Postgres
|   |-- metrics.py         Prometheus metrics
|   |-- display.py
|   |-- live_news.py
|   |-- user_store.py
|   |-- collaborative.py
|   |-- content_based.py
|   |-- neural.py
|   |-- hybrid.py
|   |-- diversity_ReRank.py
|   |-- news_fetcher.py
|   |-- live_embeddings.py
|
|-- mind/              Training and evaluation on MIND
|   |-- prepare.py         download and verify the data
|   |-- time_order.py      recover the day of each impression
|   |-- data.py            split by day
|   |-- words.py, model.py, train.py    neural model
|   |-- baselines.py, ranker.py         other models
|   |-- run.py             compare all models
|   |-- catalogue.py       choose 10 from a whole day
|   |-- ranker_study.py    does the ranker memorize?
|   |-- diversity.py, diversity_study.py
|   |-- pretrained.py        larger model, trained on a GPU
|   `-- export.py          article vectors for the app
|
|-- notebooks/         GPU training on Kaggle or Colab
|-- evaluation/        Leave-one-out evaluation
|-- models/            Trained models
|-- results/           Reports
|-- tests/
|
|-- data/
|   |-- users.json
|   |-- newsphere.db
|   |-- news_data.csv
|   |-- behaviour_data.csv
|   |-- live_news.csv
|   |
|   `-- processed_data/
|       |-- news_embeddings.pkl
|       |-- live_news_embeddings.pkl
|       |-- user_profile.pkl
|       `-- similar_users_faiss.pkl
|
|-- frontend/
|   |-- templates/
|   |   |-- base.html
|   |   |-- index.html
|   |   |-- login.html
|   |   |-- signup.html
|   |   |-- news_detail.html
|   |   `-- 404.html
|   |
|   `-- static/
|       `-- css/
|           `-- style.css
|
|-- requirements.txt
|-- package.json
`-- README.md

## Installation

### 1. Clone the Repository

git clone https://github.com/supabhinav/NewsSphere-Diversified-News-Recommendation-System.git

cd NewsSphere-Diversified-News-Recommendation-System

### 2. Create Virtual Environment

Windows:

python -m venv venv

venv\Scripts\activate

Linux/macOS:

python3 -m venv venv

source venv/bin/activate

### 3. Install Python Dependencies

pip install -r requirements.txt

The CSS is plain and needs no build step.

## Running the Application

From the project root:

python -m backend.app

Open the application in your browser:

http://127.0.0.1:5000

## Running the Tests

pip install pytest

python -m pytest

## Evaluation on MIND

MIND-small records which articles MSN showed to each user and which ones were clicked. Training
uses the first days (156,965 impressions), the test is the following day (73,152 impressions,
used only for the final comparison).

### Ordering the articles that were shown

| Model | AUC | MRR | NDCG@5 | NDCG@10 |
|---|---|---|---|---|
| random | 0.5008 ± 0.0022 | 0.2189 | 0.2239 | 0.2868 ± 0.0022 |
| popularity | 0.5799 ± 0.0021 | 0.2625 | 0.2758 | 0.3385 ± 0.0024 |
| content | 0.5557 ± 0.0023 | 0.2569 | 0.2684 | 0.3359 ± 0.0023 |
| als | 0.5279 ± 0.0022 | 0.2396 | 0.2493 | 0.3104 ± 0.0023 |
| hybrid | 0.5539 ± 0.0023 | 0.2494 | 0.2585 | 0.3273 ± 0.0023 |
| neural | 0.6627 ± 0.0021 | 0.3140 | 0.3463 | 0.4105 ± 0.0024 |
| **ranker** | **0.6698 ± 0.0021** | **0.3190** | **0.3536** | **0.4170 ± 0.0024** |

The ranker (LightGBM) combines the neural score with click rates, category match and the other
models. If every clicked article is new, popularity is the best model (AUC 0.664 against 0.652
for the ranker). It gives every new article the average click rate, which is probably above that
of the older articles shown next to it.

### Choosing 10 articles from a whole day

This is closer to what the app does (5,000 users, 5,369 articles):

| Model | Recall@10 | NDCG@10 | Articles ever recommended |
|---|---|---|---|
| popularity | 0.0103 ± 0.0023 | 0.0047 | 0.2% |
| content | 0.0037 ± 0.0013 | 0.0021 | 35.8% |
| collaborative | 0.0030 ± 0.0013 | 0.0019 | 9.7% |
| hybrid (0.8 collaborative + 0.2 content) | 0.0030 ± 0.0013 | 0.0018 | 10.2% |
| **neural** | **0.0307 ± 0.0039** | **0.0168** | 18.1% |

Adding the collaborative score to the neural one made validation results worse, so the app uses
the neural model alone. Absolute numbers are low because users can only click what MSN showed
them.

### Two traps found on the way

- **An easy split.** Splitting the training data by user gave a validation AUC of 0.73. The same
  model design scored 0.66 when validated on the following day. This copy of MIND has the hour of
  each impression but not the date, so mind/time_order.py recovers the day from which articles
  were shown together. It also uses which articles were shown on the test day, but no clicks.
- **A memorizing ranker.** A first version of the ranker seemed to gain 0.05 AUC. On articles it
  had not seen the gain was 0.01: it had learned which articles were popular that day. Letting each
  score only push an article up reduced this (results/mind/ranker_study.md).

### Accuracy against diversity

![Accuracy against diversity](results/mind/diversity.png)

MMR with weight 0.2, chosen on the validation day, makes the top 10 on the test day 17% more
diverse with no measurable loss of NDCG@10. A personal weight per user and DPP were not better.

### Running it

```
python -m mind.prepare            # first put the archive in data/mind, see the file
python -m mind.train              # about 1 hour on a 16-core CPU
python -m mind.export             # article vectors for the app
python -m mind.run --split validation
python -m mind.run --split test
python -m mind.catalogue
python -m mind.ranker_study
python -m mind.diversity_study
python -m mind.cold_start          # new readers with only chosen topics
python -m mind.pretrained_eval     # the GPU model, from the notebook output in gpu_results/
```

### Training a larger model on a GPU

notebooks/train_on_gpu.ipynb fine-tunes a pretrained language model (DistilBERT) as the news
encoder, on a free Kaggle or Colab GPU. It uses the same split and metrics, so its results can be
compared with the tables above. Instructions are at the top of the notebook.

It was run on a Colab T4 (3 epochs, batch 128, about 1.5 hours). `python -m mind.pretrained_eval`
scores the exported model again on the CPU, with the same result as on the GPU:

| Model | AUC | MRR | NDCG@10 |
|---|---|---|---|
| Neural, words learned from MIND (app) | 0.6627 ± 0.0021 | 0.3140 | 0.4105 |
| Neural + LightGBM ranker | 0.6698 ± 0.0021 | 0.3190 | 0.4170 |
| **Neural, DistilBERT news encoder (app)** | **0.6844 ± 0.0020** | **0.3330** | **0.4312** |
| Neural, DistilBERT + LightGBM ranker | 0.6879 ± 0.0020 | 0.3337 | 0.4322 |

On the same impressions DistilBERT gains +0.0216 ± 0.0015 AUC over the earlier neural model,
three times what the ranker added to that one. Trained again on top of DistilBERT, the ranker adds
+0.0035 ± 0.0007. Validation AUC still rose in the third epoch (0.639, 0.666, 0.677), so more
epochs may help.

**The app uses the DistilBERT model.** `python -m mind.export_pretrained gpu_results/pretrained.pt`
writes `models/pretrained.pt` (134 MB), the tokenizer and settings in `models/language_model/`,
and the vectors of the dataset articles (taken from the GPU run, so they need no work at start).
New live headlines are encoded on the CPU in about 13 ms each; the vectors computed this way match
the GPU ones exactly. Without these files or the `transformers` package, the app falls back to the
smaller word model, and without PyTorch to the hybrid. `/healthz` and the insights page show which
one is in use. The ranker is not used in the app, because it needs click statistics that live
articles do not have yet.

Limits:

- One test day, one training run per model. The intervals cover the choice of users, not the
  randomness of training.
- The neural model was trained on MIND-small on a CPU. Only the hybrid, the ranker and the diversity
  weight were tuned; the other baselines use fixed settings.
- The filter for repeated stories was added to the app afterwards and its effect on accuracy has
  not been measured.
- The MD5 checksums published on the dataset page do not match the files it serves. The archive
  matches the SHA-256 reported by the host, the number of impressions equals that of the official
  MIND-small, and all titles match the ones in news_data.csv.

## Leave-one-out evaluation

An earlier evaluation on reading histories only, without the neural model.

Each user's last article is hidden, the recommenders are built from everything else, and the
metrics show whether the hidden article appears in the top 10.

Choose settings on the validation split:

python -m evaluation.run --split validation

python -m evaluation.tune

Final comparison (add --users 10000 for a faster random sample):

python -m evaluation.run --split test --users 10000

Results are written to results/. Add a recommender to MODELS in evaluation/models.py to include
it in the comparison.

Test split, 9,999 users:

| Model | Recall@5 | Recall@10 | NDCG@5 | NDCG@10 | MRR@10 | Diversity | Categories | Novelty | Coverage |
|---|---|---|---|---|---|---|---|---|---|
| random | 0.0000 | 0.0001 ± 0.0002 | 0.0000 | 0.0000 ± 0.0001 | 0.0000 | 0.411 | 7.1 | 13.9 | 85.7% |
| popularity | 0.0077 | 0.0105 ± 0.0020 | 0.0060 | 0.0068 ± 0.0014 | 0.0057 | 0.315 | 5.0 | 4.0 | 0.1% |
| content | 0.0015 | 0.0023 ± 0.0009 | 0.0010 | 0.0013 ± 0.0006 | 0.0010 | 0.087 | 5.7 | 13.8 | 8.3% |
| collaborative | 0.0105 | 0.0230 ± 0.0029 | 0.0068 | 0.0108 ± 0.0016 | 0.0072 | 0.326 | 5.3 | 4.4 | 1.0% |
| als | 0.0148 | 0.0252 ± 0.0031 | 0.0090 | 0.0123 ± 0.0017 | 0.0085 | 0.341 | 6.4 | 5.9 | 3.5% |
| hybrid_no_diversity | 0.0118 | 0.0259 ± 0.0031 | 0.0074 | 0.0118 ± 0.0016 | 0.0077 | 0.303 | 5.3 | 4.5 | 1.3% |
| hybrid | 0.0120 | 0.0253 ± 0.0031 | 0.0074 | 0.0117 ± 0.0016 | 0.0077 | 0.313 | 5.4 | 4.5 | 1.3% |
| hybrid_untuned | 0.0071 | 0.0123 ± 0.0022 | 0.0045 | 0.0062 ± 0.0012 | 0.0044 | 0.286 | 6.9 | 8.4 | 19.3% |

hybrid is what the app uses when there is no neural model, and hybrid_untuned is its settings
before tuning.

Limits of this evaluation:

- The histories have no timestamps, so the split is in time order within a user only. Other
  users' training data can be more recent than a hidden click.
- There is no record of articles that were shown but not clicked, so AUC cannot be computed and
  a good recommendation the user never saw counts as wrong. The absolute numbers are therefore
  low; compare models with each other.

## New Readers, Explanations and Exploration

**Topics at sign-up (cold start).** A new account can pick topics. Until the
reader has opened a story, the most read articles of those topics stand in
for a reading history, and the neural model ranks from there.
`python -m mind.cold_start` tests this on MIND: every test user's history is
hidden except their three most read categories.

| Method | AUC on the test day |
|---|---|
| Popularity | 0.580 ± 0.002 |
| Popularity in chosen topics | 0.613 ± 0.002 |
| **Neural, seeded from topics (used)** | **0.616 ± 0.002** |
| Neural, 1 real click | 0.599 ± 0.002 |
| Neural, 3 real clicks | 0.631 ± 0.002 |
| Neural, full history | 0.666 ± 0.002 |

Choosing topics is worth roughly two real clicks.

**Why this story.** Every personal recommendation names the read article
closest to it in the model's own vector space ("Because you read …").
Topic-based ones name the followed topic.

**Exploration.** Place 4 of every list goes to a live story chosen by
Thompson sampling (Beta prior near 10% click-through), using what readers
opened after seeing it. Without this the site never learns about stories
the model ranks low. Every displayed list is logged with where each story
came from, so the click-through rates of the model, the topics and
exploration can be compared.

**Insights page (`/insights`).** Offline results, click-through by source,
topics chosen, and response times per page.

## Stories: Several Sources, Duplicates, Comparison and Trends

Live news now comes from Google News and from the RSS feeds of The Hindu, The Indian Express,
BBC, NDTV, Al Jazeera and The Times of India (`backend/rss.py`, free, no keys), about 360
articles per hourly refresh, the newest 1,500 kept. Most events are therefore reported several
times, and `backend/stories.py` groups those reports into **stories**:

- **Similarity.** 0.8 × cosine of TF-IDF word vectors of the headlines + 0.2 × cosine of the
  recommender's DistilBERT article vectors (mean removed). Reports more than 72 hours apart are
  never grouped. Average-linkage clustering, threshold 0.25.
- **Duplicate detection.** Every list (top stories, For you, the exploration slot) shows one
  report per story, with "Covered by N publishers: compare".
- **Story tracking.** `/stories` lists events covered by several publishers; a story keeps its
  ID as it grows, and readers can **follow** it. New reports since the last visit are counted in
  the digest.
- **Coverage comparison.** Per publisher: its headline, how long after the first report it
  came, and the words of its headlines that no other publisher used (how it framed the event).
- **Topic evolution.** A story's timeline marks the words each report added; `/trends` shows
  articles per day in each topic and the stories that grew most in the last 24 hours.
- **Daily digest.** `/digest`: the reader's top stories, led by today's news, each summarized
  from all reports (the description sentences most shared across publishers, an extractive
  summary needing no language model), the followed stories, and the biggest stories of the day.

### How well the grouping works

`python -m evaluation.stories collect` saves Google News's own groups of reports of one event
(1,116 groups from the Indian, US and UK editions on 18 December 2026, in
`data/story_clusters.json`). `python -m evaluation.stories` chooses the weight and threshold on
half the groups and reports on the other half (580 groups, 2,806 headlines, all clustered
together):

| Similarity | Pair average precision | Precision | Recall | F1 | Adjusted Rand |
|---|---|---|---|---|---|
| Words (TF-IDF) | 0.441 | 0.595 | 0.602 | 0.598 | 0.598 |
| DistilBERT article vectors | 0.218 | 0.139 | 0.547 | 0.221 | 0.220 |
| **Both (used)** | **0.496** | **0.598** | **0.632** | **0.614** | **0.614** |

The recommender's vectors alone are poor at this: they were trained to predict clicks, so they
place articles on the same *topic* together, not reports of the same *event*. Added to the
words they still help (+0.016 F1). Single words did better than word pairs (F1 0.589 against
0.551 on validation). Google's groups sometimes join related events, so these labels are noisy.
A sentence-embedding model trained for similarity would likely do better; it was left out to
keep the free deployment small.

## News Assistant

`/assistant` answers questions about current events from the live news, with numbered sources
that link to the story pages. It is retrieval-augmented generation with one model call per
question (`backend/assistant.py`):

1. **Retrieve.** `backend/news_search.py` searches the stories (one document per story: all its
   headlines and descriptions; TF-IDF, raised a little for recent stories and for stories
   covered by several publishers). The best 6 are sent to the model.
2. **Generate.** The model is told to answer only from those reports, cite them, say when
   publishers disagree, and say so when the reports don't answer the question. The last two
   questions and answers go along, so follow-up questions work.
3. **Show.** Citations become numbered links; answers, errors and token counts are stored in
   SQLite.

**Providers.** Google **Gemini** is the default, as its API has a free tier (model
`gemini-flash-latest`, change with `NEWSSPHERE_GEMINI_MODEL`). Gemini cites sources as `[1]`
markers in the text, which the app turns into links. **Claude** can be used instead
(`NEWSSPHERE_ASSISTANT_PROVIDER=claude`, paid per use): it uses the Claude API's own citations,
which point to the exact report, with low effort for quick answers and server-side fallback if a
request is declined.

**Limits**, as the site is public and the key is shared: 20 questions per reader per day and 300
in all (`NEWSSPHERE_ASSISTANT_PER_USER`, `NEWSSPHERE_ASSISTANT_PER_DAY`), questions of at most
400 characters, and answers of at most 4,000 tokens.

**Retrieval quality** (`python -m evaluation.search`, free): one headline of each of the 1,116
Google News groups is held out as the question; how often is its group among the results?

| Index | Recall@1 | Recall@3 | Recall@6 | MRR |
|---|---|---|---|---|
| Words (used) | 0.720 | 0.909 | 0.949 | 0.819 |
| Words and word pairs | 0.709 | 0.901 | 0.943 | 0.811 |

So the right story is among the 6 the model reads 95% of the time. Answer quality itself is not
measured yet: that needs model calls and a set of graded questions.

### Setting up the free key

1. Sign in to Google AI Studio (aistudio.google.com) and choose **Get API key**. No card is needed.
2. **Locally:** create a file named `.env` in the project folder with one line,
   `GEMINI_API_KEY=your-key`, and restart the app. `.env` is in `.gitignore`.
3. **On the Hugging Face Space:** Settings → Variables and secrets → **New secret**, named
   `GEMINI_API_KEY`. The Space restarts with it.

Free-tier limits are set per Google Cloud project and are lower than paid ones; check the current
numbers in AI Studio. Google's terms for the free tier allow it to use prompts and answers to
improve its products, so the questions readers ask (and the news reports sent with them) are
shared with Google. Without a key the page says the assistant is not set up; everything else works.

## News in English and Hindi

Readers choose English, Hindi or both on the Topics page. Hindi news comes from the section
feeds of News18 Hindi, Amar Ujala and ABP Live (`backend/rss.py`). Every article is tagged by
its script (`backend/language.py`): Devanagari letters mean Hindi.

**Recommending across languages.** The neural recommender was trained on English (MIND), so it
only ranks English articles. Hindi articles are ranked by `backend/multilingual.py`:

- With the multilingual model (`paraphrase-multilingual-MiniLM-L12-v2`, trained so that a sentence
  and its translation get nearby vectors), the reader is the mean vector of their recent
  headlines in either language, and the closest Hindi articles are picked. The explanation works
  across languages: a Hindi story is shown "Because you read" an English headline.
- Without it, Hindi articles in the topics the reader reads most, newest first.

Readers of both languages get 4 of 10 places in Hindi, spread through the list; readers of Hindi
only get Hindi only. Top stories, stories and the digest show the reader's languages, and the
assistant answers in the language of the question.

**Hindi words.** scikit-learn's default word pattern cuts Hindi words at their vowel signs
(एपस्टीन becomes एपस), which broke grouping and search for Hindi. The app uses a pattern that
keeps them whole, and a short list of Hindi stop words. Measured on Google News's Hindi edition
(`python -m evaluation.hindi collect`, then `python -m evaluation.hindi`), threshold chosen on 142
groups and reported on the other 148 (700 headlines):

| Word splitting | Pair average precision | Grouping F1 | Adjusted Rand | Search Recall@1 | Search Recall@6 |
|---|---|---|---|---|---|
| Default pattern | 0.256 | 0.362 | 0.358 | 0.736 | 0.878 |
| Hindi-aware (used) | 0.458 | 0.562 | 0.560 | 0.831 | 0.953 |

The English results did not change. Reports in different languages are not grouped together:
the words differ, and the article vectors used for grouping are English.

**Photos.** Feeds give a photo for most articles (Media RSS, enclosures, or an image in the
description). The browser loads it from the publisher only when it scrolls into view, over the
topic drawing, which stays if the photo fails. Most photos are 7 to 100 KB; the page itself is
about 26 KB. With data saver on (`Save-Data: on`), no photos are loaded.

## Engineering

### Architecture

```mermaid
flowchart LR
    Reader([Browser]) -->|HTTPS| Web

    subgraph Process["One process, 8 threads (gunicorn)"]
        Web[Flask routes<br/>app.py] --> Rec[recommend.py<br/>neural model + hybrid]
        Web --> Cat[catalogue.py<br/>dataset, live news, stories]
        Web --> Rd[readers.py<br/>clicks, accounts, follows]
        Web --> Ask[assistant.py<br/>search + Gemini]
        Refresh[[Background refresh<br/>every hour]] -->|prepare, then swap| Cat
    end

    Refresh -->|fetch| Feeds[(Publishers' RSS feeds<br/>and Google News)]
    Ask -->|cited answer| Gemini[(Gemini API)]
    Rd --> Store[(SQLite, or Postgres<br/>when DATABASE_URL is set)]
    Cat --> Files[(MIND data, model,<br/>live news files)]
    Web --> Metrics["/metrics and /healthz"]
```

- **Serving.** One process with 8 threads, so the dataset and the DistilBERT model are loaded
  once. Pages read in-memory indexes (FAISS, story groups, search index), never the
  network.
- **Refreshing without stalls.** Every hour a background thread fetches the news, computes the
  new articles' vectors in batches, builds the story groups and the search index, and only then
  swaps the new version in. Readers keep the previous version until then. If a page needs a
  structure that is still being built, one thread builds it and the others are served the previous
  one. Old story links keep working after stories merge or split: each story remembers the ids it
  replaced. A restart does not re-download news that is less than an hour old.
- **Storage** (`storage.py`). SQLite by default. Set `DATABASE_URL` to a Postgres database (a free
  Neon or Supabase one works) and accounts, clicks, chosen topics, followed stories and
  assistant questions are kept there, so they survive restarts of the Space. The SQL is written
  once; the few differences between the two databases are translated in one place. Connections
  are pooled (`DATABASE_POOL_SIZE`, default 5).
- **Security.** CSRF tokens on every form; at most 5 failed logins per username and per address
  in 5 minutes, and at most 5 sign-ups per address an hour (`SIGNUPS_PER_HOUR`); salted password
  hashes; HttpOnly cookies. Behind a proxy, as on Hugging Face, the reader's address is read from
  `X-Forwarded-For` (`TRUSTED_PROXIES`). Without this, every visitor would appear to come from
  the proxy, and five wrong passwords from anyone would lock everyone out.
- **Observability.** `/metrics` in the Prometheus format: requests by page and status, a latency
  histogram per page, refused logins and sign-ups, live articles and their age. Set
  `METRICS_TOKEN` to require a bearer token. Every response carries an `X-Request-ID`, and
  requests slower than a second are logged with it. `/healthz` reports the model, the data and
  the database.
- **CI** (`.github/workflows/tests.yml`). On every push: lint, type checks of the core modules,
  the tests (on SQLite and on a real Postgres 16 started by CI), and a build of the Docker image.
- **Tests.** 87, on a small generated dataset, so no data files or network are needed. They
  include concurrency tests (one builder at a time, others served at once) and the same storage
  tests run on both databases.

### Load test

`loadtest/locustfile.py` simulates readers who sign up, log in and browse: top stories, For you,
articles, stories, search, trends and the digest. 20 readers ran against the site on a laptop,
served as in production (one process, 8 threads), starting right after a restart:

| | Requests | Failures | Median | p95 | p99 | Slowest |
|---|---|---|---|---|---|---|
| Before | 831 in 90 s | 0 | 37 ms | 580 ms | 4,800 ms | 7,700 ms |
| After | 1,438 in 150 s | 0 | 43 ms | 330 ms | 800 ms | 1,224 ms |

Before, the slow requests came in bursts: while new articles' vectors were computed one at a
time inside page requests, and while the news was regrouped after a refresh. In the second run
the startup preparation fell inside the test, but the hourly refresh finished just after it,
because Google News rate-limited the fetch. So the encoding step was also measured on its own
(`python -m loadtest.encoding_benchmark`, 400 new articles, 2 CPU threads as on the free Space):

| Vectors for 400 new articles | Time |
|---|---|
| One at a time (before) | 7.6 s |
| In batches of 32 (now, in the background) | 4.6 s |

To run the load test (it creates accounts, so use a test site):

```bash
SIGNUPS_PER_HOUR=1000 gunicorn --workers 1 --threads 8 --bind 127.0.0.1:7860 backend.app:app
locust -f loadtest/locustfile.py --host http://127.0.0.1:7860 --headless -u 20 -r 5 -t 90s
```

## Free Deployment (Hugging Face Spaces)

The site runs on a free Hugging Face Space. Free personal accounts can no longer create Docker
Spaces or use the free CPU hardware; what is free is a **Gradio** Space on **ZeroGPU** hardware.
So on the Space, `deploy/gradio_app.py` (copied as `app.py`) runs one web server that serves:

- `/`: the whole NewsSphere site (the Flask app, mounted as a WSGI app),
- `/model`: a Gradio page to try the models on any headline. It shows the reports of the same
  story (the site's search) next to what the same readers click (the DistilBERT model).

The site needs about 1.2 GB of memory (the model and the news data), more than the 512 MB of most
free hosts. Vercel and similar hosts do not fit either: PyTorch and the data are larger than their
size limit for one function. ZeroGPU accepts only some PyTorch versions; it refused 2.14.1, so the
Space uses 2.13.0 (`deploy/requirements-gradio.txt`).

`make_space.py` copies only what the site needs into `build/space`:

```bash
python -m deploy.make_space            # Gradio Space (free)
python -m deploy.make_space --docker   # Docker Space (paid hardware), same site
```

Then, with a Hugging Face account:

1. Create a new Space at huggingface.co/new-space: SDK **Gradio**, **Blank** template, hardware
   **ZeroGPU**.
2. In the Space's Settings, under Variables and secrets, add:
   - `SECRET_KEY`: any long random text, so logins survive a restart;
   - `GEMINI_API_KEY`: a free key from Google AI Studio, for the news assistant;
   - optionally `DATABASE_URL`: a Postgres connection string (e.g. a free Neon database), so
     accounts and clicks survive restarts.
3. Upload `build/space`:

```bash
pip install huggingface_hub
hf auth login
hf upload <your-name>/newssphere build/space . --repo-type space
```

The Space installs the requirements and starts in about 10 minutes. It sleeps when unused and
wakes on the next visit, which then takes a minute or two while the model loads. Without
`DATABASE_URL`, accounts and clicks are kept in SQLite inside the Space and are reset when it
restarts.

## Application Routes

- /login - User Login
- /signup - Create Account
- / - Personalized News Homepage
- /recommendations - Recommended News
- /news/<news_id> - News Article
- /topics - Choose followed topics and news languages (English, Hindi)
- /digest - Personalized daily digest
- /stories - Developing stories, by category
- /stories/<story_id> - One story: summary, coverage comparison, timeline, follow (POST /stories/<story_id>/follow)
- /trends - Articles per day in each topic, and growing stories
- /search?q=... - Search the week's news, one result per story
- /assistant - Ask the news assistant (POST a question; POST /assistant/clear starts over)
- /insights - Offline results and live statistics
- /healthz - Health check (JSON)
- /logout - Logout (POST)

## Authentication

NewsSphere provides:

- User Registration
- User Login
- User Logout
- Session-based Authentication

Accounts are stored in data/users.json with hashed passwords, or in Postgres when
DATABASE_URL is set (see Engineering). Dataset user IDs
(for example U100) are reserved and cannot be registered.

Set the SECRET_KEY environment variable in production. Without it, a random key is created in
data/.secret_key.

## Data Files

- news_data.csv - Historical news articles
- behaviour_data.csv - User interaction history
- live_news.csv - Newly fetched news articles
- news_embeddings.pkl - Historical article embeddings
- live_news_embeddings.pkl - Live article embeddings
- newsphere.db - Clicks, followed topics and shown recommendations (created automatically, not in Git)
- user_profile.pkl, similar_users_faiss.pkl - Precomputed files from earlier versions, no longer read

## Future Improvements

- Using the ranker in the app, once live articles have enough click statistics
- Training on the full MIND dataset (needs a GPU)
- Using the learned ranker in the app, which needs click statistics for live articles
- Grouping reports in different languages into one story, with the multilingual model
- More Indian languages (Bengali, Tamil, Marathi): the same pipeline with their scripts

## Author

Abhinav Jha

M.Tech - Computer Science and Engineering
National Institute of Technology, Silchar

GitHub: https://github.com/supabhinav