# 🎬 Movie & TV Show Recommendation System

An end-to-end Machine Learning recommendation engine built with Python, `scikit-learn`, and `sentence-transformers`. This project implements both **Content-Based Filtering** (using Netflix catalog metadata) and **Memory-Based Collaborative Filtering** (using MovieLens user ratings) to generate personalized movie suggestions and "More Like This" recommendations.

---

## 📌 Project Overview

Modern streaming platforms rely on multiple recommendation strategies to solve different discovery problems:
1. **Content-Based Filtering (Cold-Start Friendly):** Recommends titles with similar plots, genres, directors, and cast members—ideal for newly released movies with zero user ratings.
2. **Collaborative Filtering (Taste-Driven):** Learns from user rating behavior (*"users who liked X also liked Y"*) to surface personalized picks without relying on text descriptions.

---

## 🗂️ Datasets Used

* **Netflix Movies and TV Shows (`netflix_titles.csv`):** ~8,800 titles containing `title`, `type`, `director`, `cast`, `country`, `release_year`, `rating`, `duration`, `listed_in` (genres), and `description`.
* **MovieLens Small (`ratings.csv` & `movies.csv`):** ~100,000 star ratings (`0.5` to `5.0`) across 9,000+ movies used for user-based and item-based collaborative filtering.

---

## 🛠️ Project Pipeline & Features

### 1. Exploratory Data Analysis & Data Cleaning
* Audited missing values (`director`, `cast`, `country`) and imputed placeholders without losing catalog coverage.
* Fixed misplaced duration values in the `rating` column and parsed runtime strings into numeric `movie_mins` and `tv_seasons`.
* Engineered temporal features (`year_added`, `month_added`, `lag_years`) and analyzed catalog growth, top producing countries, maturity ratings, and genre distributions.
* Normalized multi-word entities (e.g., `"Christopher Nolan"` → `"christophernolan"`) and constructed a weighted metadata `"soup"` emphasizing genres and directors.

### 2. Content-Based Models (`netflix_titles.csv`)
* **TF-IDF + Cosine Similarity / `NearestNeighbors`:** Vectorized unigrams and bigrams (`ngram_range=(1, 2)`) to match titles based on weighted keywords, cast, and genres.
* **Sentence-Transformer Semantic Embeddings (`all-MiniLM-L6-v2`):** Encoded natural-language plot descriptions into 384-dimensional dense vectors to capture thematic and semantic similarity beyond exact word overlap.
* **Hybrid Content Recommender:** Blended TF-IDF exact entity matching (`40%`) with Transformer semantic similarity (`60%`).

### 3. Memory-Based Collaborative Filtering (`ratings.csv`)
* Filtered cold-start noise (≥ 15 ratings per movie, ≥ 20 ratings per user) and applied **user mean-centering** to remove individual rating bias (harsh vs. generous raters).
* **Item-Based KNN (`NearestNeighbors`):** Computes cosine similarity across audience rating vectors to power *"Because You Watched..."* carousels.
* **User-Based KNN (`NearestNeighbors`):** Identifies a user's top-K taste neighbors and predicts star ratings for unwatched movies using similarity-weighted averages.

---

## 📊 Evaluation Metrics

### Content-Based Offline Evaluation
Models were benchmarked across 300 randomly sampled query titles on three criteria:
* **Genre Overlap (Jaccard Similarity):** Measures how closely recommended genres match the source title.
* **Intra-List Diversity (ILD):** `1 - average pairwise similarity` among top-N recommendations to prevent repetitive suggestions.
* **Catalog Coverage (%):** Percentage of the entire catalog surfaced across queries.

### Collaborative Filtering Evaluation
* Evaluated on an 80/20 train-test split using **Mean Absolute Error (MAE)** in stars, tuning neighborhood size (`k = 5, 10, 15, 25, 40`) against a user-average baseline.

---

## 🚀 Getting Started

### Prerequisites
Install the required Python libraries:
```bash
pip install numpy pandas matplotlib seaborn scikit-learn scipy sentence-transformers