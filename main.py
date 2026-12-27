from sklearn.metrics.pairwise import cosine_similarity
from sklearn.feature_extraction.text import TfidfVectorizer
import pandas as pd
import numpy as np

# Load the Netflix dataset
df = pd.read_csv("netflix_titles.csv")

# Display the first 5 records
print(df.head())

# Display dataset information
print("\nDataset Information:")
print(df.info())

# Check dataset shape
print("\nDataset Shape:")
print(df.shape)
# Check missing values
print("\nMissing Values:")
print(df.isnull().sum())

# Check duplicate records
print("\nDuplicate Records:")
print(df.duplicated().sum())

# Check the number of Movies and TV Shows
print("\nContent Type Distribution:")
print(df["type"].value_counts())

# Display titles and their genres
print("\nTitles and Genres:")
print(df[["title", "listed_in"]].head(10))
print("\nMissing Values in Each Column:")
print(df.isnull().sum())

print("\nTotal Duplicate Rows:")
print(df.duplicated().sum())
# Fill missing genre values
df["listed_in"] = df["listed_in"].fillna("")

# Remove extra spaces
df["listed_in"] = df["listed_in"].str.strip()

# Display some cleaned genres
print("\nCleaned Genre Data:")
print(df[["title", "listed_in"]].head(10))
# Convert genre text into numerical features
# Prepare content features

df["director"] = df["director"].fillna("")
df["country"] = df["country"].fillna("")

df["content_features"] = (
    df["listed_in"] + " " +
    df["director"].str.replace(",", " ", regex=False) + " " +
    df["country"].str.replace(",", " ", regex=False) + " " +
    df["type"]
)

# Convert combined features into numerical form
tfidf = TfidfVectorizer(stop_words="english")

tfidf_matrix = tfidf.fit_transform(df["content_features"])

print("\nUpdated TF-IDF Matrix Shape:")
print(tfidf_matrix.shape)

# Display the shape of the TF-IDF matrix
print("\nTF-IDF Matrix Shape:")
print(tfidf_matrix.shape)
# Calculate similarity between Netflix titles
cosine_sim = cosine_similarity(tfidf_matrix)

print("\nCosine Similarity Matrix Shape:")
print(cosine_sim.shape)
# Create a mapping of titles to their dataset index
indices = pd.Series(df.index, index=df["title"]).drop_duplicates()


# Recommendation function
def recommend(title, number_of_recommendations=5):
    title = title.strip().lower()

    title_lookup = {
        name.lower(): index
        for name, index in indices.items()
    }

    if title not in title_lookup:
        print("Title not found:", title)
        return

    idx = title_lookup[title]

    similarity_scores = list(enumerate(cosine_sim[idx]))

    similarity_scores = [
        (i, score)
        for i, score in similarity_scores
        if i != idx
    ]

    similarity_scores.sort(key=lambda x: x[1], reverse=True)

    print("\nRecommended titles for:", title)

    for i, score in similarity_scores[:number_of_recommendations]:
        print(df["title"].iloc[i], "| Similarity Score:", round(score, 3))

    


# Test the recommendation system
# User Input
print("\n" + "=" * 40)
print("NETFLIX CONTENT RECOMMENDATION SYSTEM")
print("=" * 40)

user_title = input("\nEnter a Netflix title: ")

recommend(user_title)