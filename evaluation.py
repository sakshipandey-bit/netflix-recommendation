
from app import df, cosine_sim, title_lookup, recommend
from itertools import combinations


# ==========================================
# 1. EVALUATION FUNCTION
# ==========================================

def evaluate_recommendations(title):

    title = title.strip().lower()

    if title not in title_lookup:
        print("Title not found:", title)
        return

    # Get recommendations
    results, suggestions = recommend(title)

    if not results:
        print("No recommendations available.")
        return

    # Get original title genres
    original_index = title_lookup[title]

    original_genres = set(
        df["listed_in"].iloc[original_index].split(", ")
    )

    # ======================================
    # 2. AVERAGE SIMILARITY
    # ======================================

    average_similarity = sum(
        item["score"] for item in results
    ) / len(results)

    # ======================================
    # 3. GENRE MATCHING
    # ======================================

    genre_scores = []

    for item in results:

        recommended_genres = set(
            item["genre"].split(", ")
        )

        common_genres = original_genres.intersection(
            recommended_genres
        )

        if original_genres:
            match_score = (
                len(common_genres) / len(original_genres)
            )
        else:
            match_score = 0

        genre_scores.append(match_score)

    average_genre_match = sum(genre_scores) / len(genre_scores)

    # ======================================
    # 4. RECOMMENDATION DIVERSITY
    # ======================================

    diversity_scores = []

    for first, second in combinations(results, 2):

        first_genres = set(first["genre"].split(", "))
        second_genres = set(second["genre"].split(", "))

        union = first_genres.union(second_genres)
        intersection = first_genres.intersection(second_genres)

        if union:
            genre_similarity = len(intersection) / len(union)
        else:
            genre_similarity = 0

        diversity_scores.append(1 - genre_similarity)

    if diversity_scores:
        diversity = sum(diversity_scores) / len(diversity_scores)
    else:
        diversity = 0

    # ======================================
    # 5. DISPLAY EVALUATION REPORT
    # ======================================

    print("\n" + "=" * 45)
    print("NETFLIX RECOMMENDATION EVALUATION")
    print("=" * 45)

    print("\nInput Title:", title)

    print("\nAverage Similarity Score:",
          round(average_similarity, 3))

    print("Average Genre Match Score:",
          round(average_genre_match, 3))

    print("Recommendation Diversity:",
          round(diversity, 3))

    print("\nEvaluation Completed!")
    print("=" * 45)


# ==========================================
# 6. TEST MULTIPLE TITLES
# ==========================================

test_titles = [
    "The Conjuring",
    "Midnight Mass",
    "Stranger Things"
]

for title in test_titles:
    evaluate_recommendations(title)
