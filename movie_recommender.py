"""
Content-Based Movie Recommendation System
-------------------------------------------
Recommends movies based on description/genre similarity using
TF-IDF vectorization + Cosine Similarity.

Steps followed (matching the assignment):
1. Load a movie dataset with titles and descriptions.
2. Preprocess text (cleaning + TF-IDF vectorization).
3. Compute cosine similarity matrix.
4. Define a function to recommend similar movies based on input title.
5. Display top 5 recommendations.
"""

import re
import requests
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


# -------------------------------------------------------------------
# TMDB API CONFIG
# -------------------------------------------------------------------
# Get your free key at: https://www.themoviedb.org/settings/api
TMDB_API_KEY = "YOUR_TMDB_API_KEY_HERE"   # <-- paste your key here


def fetch_movies_from_tmdb(pages: int = 5) -> pd.DataFrame:
    """
    Fetches popular movies from TMDB and returns a DataFrame with
    title, genres, and overview — same shape as the sample dataset.
    `pages` controls how many pages to pull (20 movies per page).
    """
    # 1) Get the genre id -> name mapping (TMDB only gives genre IDs per movie)
    genre_url = f"https://api.themoviedb.org/3/genre/movie/list?api_key={TMDB_API_KEY}&language=en-US"
    genre_resp = requests.get(genre_url)
    genre_resp.raise_for_status()
    genre_map = {g["id"]: g["name"] for g in genre_resp.json()["genres"]}

    # 2) Pull several pages of popular movies
    all_movies = []
    for page in range(1, pages + 1):
        url = f"https://api.themoviedb.org/3/movie/popular?api_key={TMDB_API_KEY}&language=en-US&page={page}"
        resp = requests.get(url)
        resp.raise_for_status()
        all_movies.extend(resp.json()["results"])

    # 3) Build the DataFrame in the format the rest of the script expects
    rows = []
    for m in all_movies:
        genre_names = " ".join(genre_map.get(gid, "") for gid in m.get("genre_ids", []))
        rows.append({
            "title": m.get("title", ""),
            "genres": genre_names,
            "overview": m.get("overview", ""),
        })

    return pd.DataFrame(rows).dropna().drop_duplicates(subset="title").reset_index(drop=True)


# -------------------------------------------------------------------
# STEP 1: Load Dataset
# -------------------------------------------------------------------
if TMDB_API_KEY and TMDB_API_KEY != "YOUR_TMDB_API_KEY_HERE":
    # Live data straight from TMDB
    df = fetch_movies_from_tmdb(pages=5)   # ~100 movies; increase pages for more
else:
    # Fallback: small built-in sample dataset (works out of the box, no internet/key needed)
    print("⚠️  No TMDB_API_KEY set — using built-in sample dataset instead.\n")
    data = {
    "title": [
        "The Matrix",
        "John Wick",
        "Inception",
        "Titanic",
        "The Notebook",
        "Avengers: Endgame",
        "Iron Man",
        "The Lord of the Rings",
        "Interstellar",
        "La La Land",
    ],
    "genres": [
        "Action Sci-Fi",
        "Action Thriller Crime",
        "Action Sci-Fi Thriller",
        "Romance Drama",
        "Romance Drama",
        "Action Adventure Sci-Fi",
        "Action Adventure Sci-Fi",
        "Adventure Fantasy",
        "Adventure Drama Sci-Fi",
        "Romance Musical Drama",
    ],
    "overview": [
        "A hacker discovers reality is a simulation and fights machines to free humanity.",
        "A retired assassin seeks vengeance against the men who wronged him.",
        "A thief who steals secrets through dream-sharing technology takes on a mind-bending heist.",
        "A love story unfolds aboard the ill-fated maiden voyage of a famous ocean liner.",
        "A young couple falls deeply in love despite their differing social classes.",
        "Superheroes assemble to undo a catastrophic event and save the universe.",
        "A billionaire genius builds a powered suit to become a technologically advanced hero.",
        "A hobbit embarks on an epic quest to destroy a powerful ring and save Middle-earth.",
        "Explorers travel through a wormhole in search of a new home for humanity.",
        "A jazz musician and an aspiring actress fall in love while chasing their dreams.",
    ],
    }
    df = pd.DataFrame(data)

# Combine genres + overview into a single "content" field for richer similarity
df["content"] = df["genres"] + " " + df["overview"]


# -------------------------------------------------------------------
# STEP 2: Preprocess Text
# -------------------------------------------------------------------
def clean_text(text: str) -> str:
    text = text.lower()
    text = re.sub(r"[^a-z0-9\s]", "", text)   # remove punctuation
    text = re.sub(r"\s+", " ", text).strip()  # collapse whitespace
    return text


df["content"] = df["content"].apply(clean_text)

# TF-IDF Vectorization
tfidf = TfidfVectorizer(stop_words="english")
tfidf_matrix = tfidf.fit_transform(df["content"])


# -------------------------------------------------------------------
# STEP 3: Compute Cosine Similarity Matrix
# -------------------------------------------------------------------
cosine_sim = cosine_similarity(tfidf_matrix, tfidf_matrix)

# Map movie titles to their index for quick lookup
indices = pd.Series(df.index, index=df["title"].str.lower())


# -------------------------------------------------------------------
# STEP 4: Recommendation Function
# -------------------------------------------------------------------
def recommend_movies(title: str, top_n: int = 5):
    title = title.lower().strip()

    if title not in indices:
        print(f"'{title}' not found in the dataset. Try one of:")
        print(", ".join(df["title"].tolist()))
        return []

    idx = indices[title]

    # Get similarity scores for this movie vs all others
    sim_scores = list(enumerate(cosine_sim[idx]))

    # Sort by similarity score (descending), skip the movie itself
    sim_scores = sorted(sim_scores, key=lambda x: x[1], reverse=True)
    sim_scores = [s for s in sim_scores if s[0] != idx][:top_n]

    recommendations = [(df["title"].iloc[i], round(score, 3)) for i, score in sim_scores]
    return recommendations


# -------------------------------------------------------------------
# STEP 5: Display Top 5 Recommendations
# -------------------------------------------------------------------
if __name__ == "__main__":
    movie_name = "Inception"  # change this to test other titles
    results = recommend_movies(movie_name, top_n=5)

    print(f"\nTop recommendations for '{movie_name}':\n")
    for i, (title, score) in enumerate(results, start=1):
        print(f"{i}. {title}  (similarity: {score})")
