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
- Dark-themed NewsSphere Interface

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

The current implementation uses alpha = 0.5.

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

## Recommendation Components

### Collaborative Filtering

Collaborative Filtering uses user interaction history to identify users with similar interests and generate recommendation candidates.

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
- TailwindCSS

### Data Storage

- CSV
- JSON
- Pickle

### Tools

- Git
- GitHub
- Visual Studio Code
- Python Virtual Environment
- Node.js
- npm

## Project Structure

Diversified-News-Recommendation-System/
|
|-- backend/
|   |-- app.py
|   |-- database.py
|   |-- collaborative.py
|   |-- content_based.py
|   |-- hybrid.py
|   |-- diversity_ReRank.py
|   |-- news_fetcher.py
|   |-- live_embeddings.py
|
|-- data/
|   |-- users.json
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

### 4. Install Frontend Dependencies

npm install

### 5. Build CSS

npm run build:css

## Running the Application

From the project root:

python -m backend.app

Open the application in your browser:

http://127.0.0.1:5000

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

User credentials are stored locally in:

data/users.json

## Data Files

- news_data.csv - Historical news articles
- behaviour_data.csv - User interaction history
- live_news.csv - Newly fetched news articles
- news_embeddings.pkl - Historical article embeddings
- live_news_embeddings.pkl - Live article embeddings
- user_profile.pkl - User preference representations

## Future Improvements

- Improved cold-start recommendations
- More advanced live-news embedding models
- Recommendation evaluation using Precision@K, Recall@K and NDCG@K
- Improved diversity metrics
- Production deployment

## Author

Abhinav Jha

M.Tech - Computer Science and Engineering
National Institute of Technology, Silchar

GitHub: https://github.com/supabhinav