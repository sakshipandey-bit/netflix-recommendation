
from flask import (
    Flask,
    render_template,
    request,
    redirect,
    url_for,
    session
)

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from difflib import get_close_matches


# ==========================================
# 1. FLASK APPLICATION
# ==========================================

app = Flask(__name__)

app.secret_key = "netflix_recommendation_project_key"


# ==========================================
# 2. LOAD DATASET
# ==========================================

df = pd.read_csv("netflix_titles.csv")

# Handle missing values
for column in ["listed_in", "director", "country", "type"]:
    df[column] = df[column].fillna("")


# ==========================================
# 3. FEATURE ENGINEERING
# ==========================================

df["content_features"] = (
    df["listed_in"] + " " +
    df["director"] + " " +
    df["country"] + " " +
    df["type"]
)


# ==========================================
# 4. TF-IDF VECTORIZATION
# ==========================================

tfidf = TfidfVectorizer(stop_words="english")

tfidf_matrix = tfidf.fit_transform(
    df["content_features"]
)


# ==========================================
# 5. COSINE SIMILARITY
# ==========================================

cosine_sim = cosine_similarity(
    tfidf_matrix,
    tfidf_matrix
)


# ==========================================
# 6. TITLE LOOKUP
# ==========================================

title_lookup = {}

for index, title in enumerate(df["title"]):

    if pd.notna(title):
        title_lookup[str(title).lower()] = index


# ==========================================
# 7. RECOMMENDATION FUNCTION
# ==========================================

def recommend(title, number_of_recommendations=5):

    title = title.strip().lower()

    # Check whether title exists
    if title not in title_lookup:

        suggestions = get_close_matches(
            title,
            list(title_lookup.keys()),
            n=3,
            cutoff=0.4
        )

        suggestions = [
            str(df["title"].iloc[title_lookup[item]])
            for item in suggestions
        ]

        return [], suggestions

    # Find selected title index
    idx = title_lookup[title]

    # Get similarity scores
    scores = list(enumerate(cosine_sim[idx]))

    # Exclude selected title
    scores = [
        item for item in scores
        if item[0] != idx
    ]

    # Sort by similarity
    scores = sorted(
        scores,
        key=lambda x: x[1],
        reverse=True
    )

    # Select top recommendations
    top_results = scores[:number_of_recommendations]

    results = []

    for movie_index, score in top_results:

        movie = df.iloc[movie_index]

        results.append({

            "title": str(movie["title"]),

            "score": float(round(float(score), 3)),

            "type": str(movie["type"]),

            "year": (
                int(movie["release_year"])
                if pd.notna(movie["release_year"])
                else None
            ),

            "genre": str(movie["listed_in"]),

            "duration": str(movie["duration"])

        })

    # Evaluation information
    if results:

        average_score = sum(
            item["score"] for item in results
        ) / len(results)

        print("\nRecommendation Evaluation")

        print(
            "Average Similarity Score:",
            round(average_score, 3)
        )

    return results, []


# ==========================================
# 8. TRENDING NOW
# ==========================================

def get_trending_titles():

    trending = (
        df.sort_values(
            "release_year",
            ascending=False
        )
        .drop_duplicates(subset="title")
        .head(10)
    )

    # Convert Pandas values to Python values
    trending = trending.astype(object).where(
        pd.notna(trending),
        None
    )

    return trending.to_dict(orient="records")


# ==========================================
# 9. HOMEPAGE
# ==========================================

@app.route("/", methods=["GET", "POST"])
def home():

    if request.method == "POST":

        title = request.form.get(
            "title", ""
        ).strip()

        if title:

            recommendations, suggestions = recommend(title)

            # Store search results
            session["search_result"] = {

                "recommendations": recommendations,

                "suggestions": suggestions,

                "searched_title": str(title)

            }

            return redirect(url_for("show_results"))

        return redirect(url_for("home"))

    # Clear previous search when returning home
    session.pop("search_result", None)

    return render_template(
        "index.html",

        trending=get_trending_titles(),

        recommendations=None,

        suggestions=None,

        searched_title="",

        because_you_liked=None
    )


# ==========================================
# 10. SEARCH RESULTS
# ==========================================

@app.route("/results")
def show_results():

    # Use get instead of pop so refresh retains results
    result = session.get("search_result")

    if result is None:

        return redirect(url_for("home"))

    return render_template(
        "index.html",

        recommendations=result["recommendations"],

        suggestions=result["suggestions"],

        searched_title=result["searched_title"],

        because_you_liked=result["searched_title"],

        trending=[]
    )


# ==========================================
# 11. RUN APPLICATION
# ==========================================

if __name__ == "__main__":

    app.run(
        host="127.0.0.1",
        port=5001,
        debug=True
    )
if __name__ == "__main__":
    app.run(
        host="0.0.0.0",
        port=5001,
        debug=False
    )