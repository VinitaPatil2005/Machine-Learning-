"""
===========================================================================
                        TEXT FEATURES
===========================================================================

Author : Vinita Patil

Course : Data Science & Machine Learning

===========================================================================
Topics Covered

- What are Text Features?
- Lowercase Conversion
- Remove Punctuation
- Remove Numbers
- Tokenization
- Stopword Removal
- Stemming
- Lemmatization
- Bag of Words
- TF-IDF
- N-Grams

===========================================================================
"""

import re
import string
import pandas as pd

from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer

from nltk.tokenize import word_tokenize
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer, WordNetLemmatizer

import nltk

nltk.download("punkt")
nltk.download("stopwords")
nltk.download("wordnet")

print("="*80)
print("                      TEXT FEATURES")
print("="*80)
print()

df = pd.DataFrame({

    "Review":[

        "The movie was absolutely amazing!",
        "The service was very slow.",
        "Food quality was excellent and tasty.",
        "I will never buy this product again.",
        "Delivery was quick and packaging was perfect."

    ]

})

print(df)
print()

"""
===========================================================================
WHAT ARE TEXT FEATURES?
===========================================================================

Text Features convert unstructured text into numerical
representations that Machine Learning algorithms can use.
"""

# ==========================================================================
# Lowercase
# ==========================================================================

df["Lower"] = df["Review"].str.lower()

# ==========================================================================
# Remove Punctuation
# ==========================================================================

df["No_Punctuation"] = df["Lower"].str.translate(
    str.maketrans("", "", string.punctuation)
)

# ==========================================================================
# Remove Numbers
# ==========================================================================

df["No_Numbers"] = df["No_Punctuation"].apply(
    lambda x: re.sub(r"\d+", "", x)
)

# ==========================================================================
# Tokenization
# ==========================================================================

df["Tokens"] = df["No_Numbers"].apply(word_tokenize)

# ==========================================================================
# Stopword Removal
# ==========================================================================

stop_words = set(stopwords.words("english"))

df["Stopwords_Removed"] = df["Tokens"].apply(
    lambda words: [w for w in words if w not in stop_words]
)

# ==========================================================================
# Stemming
# ==========================================================================

stemmer = PorterStemmer()

df["Stemmed"] = df["Stopwords_Removed"].apply(
    lambda words: [stemmer.stem(w) for w in words]
)

# ==========================================================================
# Lemmatization
# ==========================================================================

lemmatizer = WordNetLemmatizer()

df["Lemmatized"] = df["Stopwords_Removed"].apply(
    lambda words: [lemmatizer.lemmatize(w) for w in words]
)

print(df[[
    "Review",
    "Lower",
    "No_Punctuation",
    "Tokens"
]])

print()

# ==========================================================================
# Bag of Words
# ==========================================================================

bow = CountVectorizer()

bow_matrix = bow.fit_transform(df["Review"])

bow_df = pd.DataFrame(
    bow_matrix.toarray(),
    columns=bow.get_feature_names_out()
)

print("Bag of Words")
print(bow_df)
print()

# ==========================================================================
# TF-IDF
# ==========================================================================

tfidf = TfidfVectorizer()

tfidf_matrix = tfidf.fit_transform(df["Review"])

tfidf_df = pd.DataFrame(
    tfidf_matrix.toarray(),
    columns=tfidf.get_feature_names_out()
)

print("TF-IDF")
print(tfidf_df)
print()

# ==========================================================================
# N-Grams
# ==========================================================================

bigram = CountVectorizer(ngram_range=(2,2))

bigram_matrix = bigram.fit_transform(df["Review"])

print("Bigrams")
print(bigram.get_feature_names_out())
print()

"""
===========================================================================
REAL WORLD EXAMPLES
===========================================================================

- Sentiment Analysis
- Spam Detection
- Fake News Detection
- Chatbots
- Product Review Analysis
- Resume Screening
"""

"""
===========================================================================
BEST PRACTICES
===========================================================================

- Convert text to lowercase.
- Remove punctuation and unwanted symbols.
- Remove stopwords when appropriate.
- Choose stemming or lemmatization based on the task.
- Use TF-IDF for many ML models.
"""

"""
===========================================================================
ERRORS
===========================================================================

1. Do not train on raw text.
2. Avoid removing meaningful words.
3. Use the same vectorizer for train and test data.
4. Clean text before feature extraction.
5. Fit the vectorizer only on training data.
"""

"""
===========================================================================
MEMORY TIPS
===========================================================================

Lowercase
↓
Standardize

Tokenization
↓
Split Words

Stopwords
↓
Remove Common Words

Bag of Words
↓
Word Count

TF-IDF
↓
Word Importance
"""

"""
===========================================================================
INTERVIEW QUESTIONS
===========================================================================

1. What are text features?
2. Why convert text to lowercase?
3. What is tokenization?
4. What are stopwords?
5. Difference between stemming and lemmatization?
6. What is Bag of Words?
7. What is TF-IDF?
8. What are N-Grams?
9. When should TF-IDF be preferred over Bag of Words?
10. Why should the same vectorizer be reused on test data?
"""
