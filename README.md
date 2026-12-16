# NewsSphere - Diversified News Recommendation System

NewsSphere is a personalized news recommendation system that combines Collaborative Filtering, Content-Based Recommendation, Hybrid Recommendation, and Diversity-Aware Re-Ranking.

The system works with both historical news data and newly fetched live news, allowing users to receive personalized recommendations that include current articles.

## Features

- User Registration and Login
- Session-based Authentication
- Historical and Live News
- Personalized News Recommendations
- Collaborative Filtering
- Content-Based Recommendation
- Hybrid Recommendation
- FAISS-based Similarity Search
- Diversity-Aware Re-Ranking
- User Interaction Tracking
- User Profile Updates
- Live News Fetching
- Responsive interface with light and dark themes

## Screenshots

### Login Page

![NewsSphere Login](Images/Login.png)

### Home Page

![NewsSphere Home](Images/homepage.png)

### Recommended For You

![NewsSphere Recommendations](Images/Recommend.png)
## Recommendation Pipeline

User Behaviour
      |
      +----------------------+
      |                      |
      v                      v
Collaborative          Content-Based
Filtering              Recommendation
      |                      |
      +----------+-----------+
                 |
                 v
        Hybrid Recommendation
                 |
                 v
        Diversity Re-Ranking
                 |
                 v
       Final Recommendations
                 |
                 v
             NewsSphere

The hybrid recommendation score is:

Hybrid Score = alpha x Collaborative Score + (1 - alpha) x Content Score

The current implementation uses alpha = 0.8, the 300 most similar users and a diversity weight
of 0.2. These values were chosen on validation data (results/tuning.md). Both scores are rescaled to 0-1 for every
candidate before they are combined, and articles the user has already read are left out.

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

Live articles are mapped into the existing 300-dimensional embedding space using textual similarity to historical news articles. This allows newly fetched articles to participate in the recommendation pipeline.

The app refreshes live news in the background when it starts and then about once an hour while
it is being used. Live articles are kept for 7 days.

Dataset users have not read new articles, so collaborative filtering cannot recommend them. The
app therefore keeps at least 2 of the 10 places for the live articles closest to the user's
interests. The evaluation below covers dataset articles only.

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

### Machine Learning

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

Diversified-News-Recommendation-System/
|
|-- backend/
|   |-- app.py
|   |-- database.py
|   |-- display.py
|   |-- live_news.py
|   |-- user_store.py
|   |-- collaborative.py
|   |-- content_based.py
|   |-- hybrid.py
|   |-- diversity_ReRank.py
|   |-- news_fetcher.py
|   |-- live_embeddings.py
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

git clone https://github.com/supabhinav/Diversified-News-Recommendation-System.git

cd Diversified-News-Recommendation-System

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

## Evaluation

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

hybrid is what the app uses and hybrid_untuned is its settings before tuning.

Limits of this evaluation:

- The histories have no timestamps, so the split is in time order within a user only. Other
  users' training data can be more recent than a hidden click.
- There is no record of articles that were shown but not clicked, so AUC cannot be computed and
  a good recommendation the user never saw counts as wrong. The absolute numbers are therefore
  low; compare models with each other.

## Application Routes

- /login - User Login
- /signup - Create Account
- / - Personalized News Homepage
- /recommendations - Recommended News
- /news/<news_id> - News Article
- /logout - Logout

## Authentication

NewsSphere provides:

- User Registration
- User Login
- User Logout
- Session-based Authentication

Accounts are stored locally in data/users.json with hashed passwords. Dataset user IDs
(for example U100) are reserved and cannot be registered.

Set the SECRET_KEY environment variable in production. Without it, a random key is created in
data/.secret_key.

## Data Files

- news_data.csv - Historical news articles
- behaviour_data.csv - User interaction history
- live_news.csv - Newly fetched news articles
- news_embeddings.pkl - Historical article embeddings
- live_news_embeddings.pkl - Live article embeddings
- newsphere.db - Clicks made in the app (created automatically, not in Git)
- user_profile.pkl, similar_users_faiss.pkl - Precomputed files from earlier versions, no longer read

## Future Improvements

- Topic selection at sign-up for cold-start users
- More advanced live-news embedding models
- Evaluation on the full MIND impressions (AUC, time-based split)
- Production deployment

## Author

Abhinav Jha

M.Tech - Computer Science and Engineering
National Institute of Technology, Silchar

GitHub: https://github.com/supabhinav