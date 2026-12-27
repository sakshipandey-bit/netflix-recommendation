# Netflix Content Recommendation System

A machine learning-based content recommendation system that suggests movies and TV shows based on content similarity.

## Project Overview

This project uses Natural Language Processing (NLP) and machine learning techniques to recommend similar movies and TV shows from a Netflix titles dataset.

Users can search for a title and receive five recommendations based on similarities in genres, directors, countries and content type.

# Netflix Content Recommendation System

🔴 **Live Website:** https://netflix-recommendation-bccg.onrender.com

📂 **GitHub Repository:** https://github.com/sakshipandey-bit/netflix-recommendation

A machine learning-powered content recommendation system that suggests similar Netflix movies and TV shows using TF-IDF feature extraction and cosine similarity.

## Features

- Content-based recommendation system
- TF-IDF text feature extraction
- Cosine similarity calculation
- Top-five content recommendations
- Similarity score display
- Case-insensitive title search
- Suggestions for misspelled or unavailable titles
- Trending Now homepage section using recent dataset releases
- Interactive Flask web interface
- Recommendation evaluation metrics

## Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- Flask
- HTML
- CSS
- Jinja2

## Dataset

The project uses a Netflix titles dataset containing information about movies and TV shows.

**Dataset details:**
- Total records: 8,790
- Movies: 6,126
- TV Shows: 2,664

Important features include:
- Title
- Content type
- Director
- Country
- Release year
- Genre
- Duration

## Methodology

### 1. Data Preprocessing
Missing values in relevant text columns are handled before feature extraction.

### 2. Feature Engineering
Genre, director, country and content type are combined into a single content feature.

### 3. TF-IDF Vectorization
Textual features are transformed into numerical vectors using TF-IDF.

### 4. Cosine Similarity
Cosine similarity is calculated to measure the similarity between titles.

### 5. Recommendation Generation
The system ranks similar titles and returns the top five recommendations, excluding the searched title.

## Evaluation

The project includes exploratory evaluation using:

- Average similarity score
- Average genre match score
- Recommendation diversity

These metrics provide diagnostic insights into recommendation similarity and variety. They are proxy measures and do not represent measured user satisfaction or ground-truth recommendation accuracy.

## Project Structure

```text
netflix-recommendation/
│
├── app.py
├── main.py
├── evaluation.py
├── netflix_titles.csv
├── requirements.txt
├── README.md
├── .gitignore
│
├── static/
│   └── netflix-logo.png
│
├── templates/
│   └── index.html
│
└── venv/
```

## Installation and Setup

### 1. Clone the repository

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
cd netflix-recommendation
```

### 2. Create a virtual environment

```bash
python3 -m venv venv
```

### 3. Activate the environment

```bash
source venv/bin/activate
```

### 4. Install dependencies

```bash
pip install -r requirements.txt
```

### 5. Run the application

```bash
python3 app.py
```

### 6. Open in your browser

```text
http://127.0.0.1:5001/
```

## Limitations

- Recommendations are limited to titles available in the dataset.
- Similarity is based on metadata rather than plot understanding.
- The Trending Now section displays recent dataset titles and does not represent live popularity rankings.
- Evaluation metrics are exploratory and do not establish actual user preference.

## Future Improvements

- Integration of movie poster images
- Larger and updated content catalogue
- Improved recommendation evaluation
- User preference-based recommendations
- More advanced NLP techniques

## Author

Machine Learning Internship Project

**Project:** Netflix Content Recommendation System  
**Framework:** Python and Flask  
**Category:** Machine Learning / Natural Language Processing

*Unofficial educational project. Not affiliated with Netflix.*
