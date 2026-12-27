from flask import Flask, render_template, request
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from difflib import get_close_matches

app = Flask(__name__)

# Load dataset
df = pd.read_csv("netflix_titles.csv")

# Clean data
for column in ["listed_in", "director", "country", "type"]:
    df[column] = df[column].fillna("").astype(str).str.strip()

# Combine features
df["content_features"] = (
    df["listed_in"] + " " +
    df["director"].str.replace(",", " ", regex=False) + " " +
    df["country"].str.replace(",", " ", regex=False) + " " +
    df["type"]
)

# TF-IDF
tfidf = TfidfVectorizer(stop_words="english")
tfidf_matrix = tfidf.fit_transform(df["content_features"])

# Cosine similarity
cosine_sim = cosine_similarity(tfidf_matrix)

# Title lookup
indices = pd.Series(df.index, index=df["title"]).drop_duplicates()

title_lookup = {
    name.lower(): index for name, index in indices.items()
}

title_display = {
    name.lower(): name for name in indices.index
}


def recommend(title, number_of_recommendations=5):
    title = title.strip().lower()

    if title not in title_lookup:
        suggestions = get_close_matches(
            title, title_lookup.keys(), n=3, cutoff=0.5
        )
        return [], [title_display[s] for s in suggestions]

    idx = title_lookup[title]

    scores = list(enumerate(cosine_sim[idx]))
    scores = [(i, score) for i, score in scores if i != idx]
    scores.sort(key=lambda x: x[1], reverse=True)

    results = []

    for i, score in scores[:number_of_recommendations]:
        results.append({
    "title": df["title"].iloc[i],
    "score": round(float(score), 3),
    "type": df["type"].iloc[i],
    "year": df["release_year"].iloc[i],
    "genre": df["listed_in"].iloc[i],
    "duration": df["duration"].iloc[i]
})

    return results, []


@app.route("/", methods=["GET", "POST"])
def home():
    recommendations = []
    suggestions = []
    searched_title = ""

    if request.method == "POST":
        searched_title = request.form.get("title", "")
        recommendations, suggestions = recommend(searched_title)

    return render_template(
        "index.html",
        recommendations=recommendations,
        suggestions=suggestions,
        searched_title=searched_title
    )


if __name__ == "__main__":
    app.run(debug=True)