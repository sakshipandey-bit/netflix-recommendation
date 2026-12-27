
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from difflib import get_close_matches


# ==========================================
# 1. LOAD THE NETFLIX DATASET
# ==========================================

df = pd.read_csv("netflix_titles.csv")

print("\nDataset Loaded Successfully!")
print("Dataset Shape:", df.shape)


# ==========================================
# 2. EXPLORE THE DATASET
# ==========================================

print("\nContent Type Distribution:")
print(df["type"].value_counts())

print("\nMissing Values:")
print(df.isnull().sum())

print("\nDuplicate Rows:", df.duplicated().sum())


# ==========================================
# 3. DATA CLEANING
# ==========================================

df["listed_in"] = df["listed_in"].fillna("")
df["director"] = df["director"].fillna("")
df["country"] = df["country"].fillna("")
df["type"] = df["type"].fillna("")

# Remove unnecessary spaces
df["listed_in"] = df["listed_in"].str.strip()
df["director"] = df["director"].str.strip()
df["country"] = df["country"].str.strip()


# ==========================================
# 4. FEATURE ENGINEERING
# ==========================================

df["content_features"] = (
    df["listed_in"] + " " +
    df["director"].str.replace(",", " ", regex=False) + " " +
    df["country"].str.replace(",", " ", regex=False) + " " +
    df["type"]
)


# ==========================================
# 5. TF-IDF FEATURE EXTRACTION
# ==========================================

tfidf = TfidfVectorizer(stop_words="english")

tfidf_matrix = tfidf.fit_transform(df["content_features"])

print("\nTF-IDF Matrix Shape:")
print(tfidf_matrix.shape)


# ==========================================
# 6. COSINE SIMILARITY
# ==========================================

cosine_sim = cosine_similarity(tfidf_matrix)

print("\nCosine Similarity Matrix Shape:")
print(cosine_sim.shape)


# ==========================================
# 7. TITLE INDEXING
# ==========================================

indices = pd.Series(
    df.index,
    index=df["title"]
).drop_duplicates()

title_lookup = {
    name.lower(): index
    for name, index in indices.items()
}

title_lookup_display = {
    name.lower(): name
    for name in indices.index
}


# ==========================================
# 8. RECOMMENDATION FUNCTION
# ==========================================

def recommend(title, number_of_recommendations=5):

    title = title.strip().lower()

    # Check whether the title exists
    if title not in title_lookup:

        print("\nTitle not found:", title)

        # Find similar title names
        suggestions = get_close_matches(
            title,
            title_lookup.keys(),
            n=3,
            cutoff=0.5
        )

        if suggestions:
            print("\nDid you mean?")

            for suggestion in suggestions:
                print("-", title_lookup_display[suggestion])

        else:
            print("No similar titles found.")

        return

    # Get the index of the selected title
    idx = title_lookup[title]

    # Calculate similarity scores
    similarity_scores = list(
        enumerate(cosine_sim[idx])
    )

    # Remove the selected title itself
    similarity_scores = [
        (i, score)
        for i, score in similarity_scores
        if i != idx
    ]

    # Sort by similarity score
    similarity_scores.sort(
        key=lambda x: x[1],
        reverse=True
    )

    # Select top recommendations
    top_recommendations = similarity_scores[
        :number_of_recommendations
    ]

    print("\nRecommended titles for:", title_lookup_display[title])

    for i, score in top_recommendations:

        print(
            df["title"].iloc[i],
            "| Similarity Score:",
            round(score, 3)
        )


# ==========================================
# 9. USER INTERFACE - TERMINAL
# ==========================================

print("\n" + "=" * 40)
print("NETFLIX CONTENT RECOMMENDATION SYSTEM")
print("=" * 40)

user_title = input("\nEnter a Netflix title: ")

recommend(user_title)
