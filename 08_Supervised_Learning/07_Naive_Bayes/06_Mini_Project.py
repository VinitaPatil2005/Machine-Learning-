"""
===========================================================================
                EMAIL SPAM DETECTION USING NAIVE BAYES
===========================================================================

Author : Vinita Patil

Course : Data Science & Machine Learning

Project

- Email Spam Detection

Algorithm

- Multinomial Naive Bayes

===========================================================================
Topics Covered

- Load Dataset
- Data Inspection
- Missing Values
- Label Encoding
- Text Cleaning
- TF-IDF Vectorization
- Train Test Split

===========================================================================
"""

import re
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer

# ==========================================================================
# Load Dataset
# ==========================================================================

df = pd.read_csv(

    "data/spam.csv",

    encoding="latin-1"

)

print("=" * 80)
print("                EMAIL SPAM DETECTION USING NAIVE BAYES")
print("=" * 80)

print()

# ==========================================================================
# Keep Required Columns
# ==========================================================================

df = df[["v1", "v2"]]

df.columns = [

    "Label",

    "Message"

]

print("First Five Records")

print()

print(df.head())

print()

# ==========================================================================
# Dataset Information
# ==========================================================================

print("Dataset Shape")

print(df.shape)

print()

print("Dataset Information")

print()

print(df.info())

print()

print("Missing Values")

print()

print(df.isnull().sum())

print()

# ==========================================================================
# Target Distribution
# ==========================================================================

print("Target Distribution")

print()

print(df["Label"].value_counts())

print()

plt.figure(figsize=(6,4))

df["Label"].value_counts().plot(

    kind="bar",

    color=["skyblue","orange"]

)

plt.title("Spam vs Ham")

plt.xlabel("Class")

plt.ylabel("Count")

plt.tight_layout()

plt.show()

# ==========================================================================
# Label Encoding
# ==========================================================================

df["Label"] = df["Label"].map({

    "ham":0,

    "spam":1

})

print("Encoded Labels")

print()

print(df.head())

print()

# ==========================================================================
# Text Cleaning
# ==========================================================================

def clean_text(text):

    text = text.lower()

    text = re.sub(

        r"[^a-zA-Z ]",

        "",

        text

    )

    return text

df["Clean_Message"] = df["Message"].apply(

    clean_text

)

print("Cleaned Messages")

print()

print(df[["Message","Clean_Message"]].head())

print()

"""
===========================================================================
WHY CLEAN TEXT?
===========================================================================

Text Cleaning

- Converts text to lowercase.
- Removes punctuation.
- Removes numbers.
- Removes special characters.

Benefits

- Better Feature Extraction.
- Better Accuracy.
"""

# ==========================================================================
# Features and Target
# ==========================================================================

X = df["Clean_Message"]

y = df["Label"]

# ==========================================================================
# TF-IDF Vectorization
# ==========================================================================

vectorizer = TfidfVectorizer(

    stop_words="english",

    max_features=5000

)

X = vectorizer.fit_transform(

    X

)

print("=" * 80)
print("TF-IDF INFORMATION")
print("=" * 80)

print()

print("Feature Matrix Shape")

print(X.shape)

print()

print("Vocabulary Size")

print(len(vectorizer.vocabulary_))

print()

"""
===========================================================================
WHY TF-IDF?
===========================================================================

TF

- Term Frequency

IDF

- Inverse Document Frequency

TF-IDF gives higher importance
to meaningful words and lower
importance to common words.

Examples

- Win
- Free
- Offer
- Prize

Useful for

- Spam Detection
- Sentiment Analysis
- Document Classification
"""

# ==========================================================================
# Train Test Split
# ==========================================================================

X_train, X_test, y_train, y_test = train_test_split(

    X,

    y,

    test_size=0.20,

    random_state=42,

    stratify=y

)

print("=" * 80)
print("TRAIN TEST SPLIT")
print("=" * 80)

print()

print("Training Samples")

print(X_train.shape)

print()

print("Testing Samples")

print(X_test.shape)

print()

# ==========================================================================
# Train Multinomial Naive Bayes
# ==========================================================================

from sklearn.naive_bayes import MultinomialNB

model = MultinomialNB(

    alpha=1.0

)

model.fit(

    X_train,

    y_train

)

print("=" * 80)
print("MODEL TRAINING")
print("=" * 80)

print()

print("Model Trained Successfully")

print()

# ==========================================================================
# Predictions
# ==========================================================================

y_pred = model.predict(

    X_test

)

y_prob = model.predict_proba(

    X_test

)[:,1]

print("=" * 80)
print("PREDICTION SAMPLE")
print("=" * 80)

print()

prediction_df = pd.DataFrame({

    "Actual":y_test.values,

    "Predicted":y_pred

})

print(prediction_df.head(10))

print()

# ==========================================================================
# Model Evaluation
# ==========================================================================

from sklearn.metrics import (

    accuracy_score,

    precision_score,

    recall_score,

    f1_score,

    roc_auc_score,

    confusion_matrix,

    ConfusionMatrixDisplay,

    classification_report,

    roc_curve

)

accuracy = accuracy_score(

    y_test,

    y_pred

)

precision = precision_score(

    y_test,

    y_pred

)

recall = recall_score(

    y_test,

    y_pred

)

f1 = f1_score(

    y_test,

    y_pred

)

auc = roc_auc_score(

    y_test,

    y_prob

)

print("=" * 80)
print("MODEL PERFORMANCE")
print("=" * 80)

print()

print(f"Accuracy  : {accuracy:.4f}")

print(f"Precision : {precision:.4f}")

print(f"Recall    : {recall:.4f}")

print(f"F1 Score  : {f1:.4f}")

print(f"ROC AUC   : {auc:.4f}")

print()

# ==========================================================================
# Classification Report
# ==========================================================================

print("=" * 80)
print("CLASSIFICATION REPORT")
print("=" * 80)

print()

print(

    classification_report(

        y_test,

        y_pred

    )

)

# ==========================================================================
# Confusion Matrix
# ==========================================================================

cm = confusion_matrix(

    y_test,

    y_pred

)

ConfusionMatrixDisplay(

    confusion_matrix=cm

).plot(

    cmap="Blues"

)

plt.title("Confusion Matrix")

plt.tight_layout()

plt.show()

# ==========================================================================
# ROC Curve
# ==========================================================================

fpr, tpr, threshold = roc_curve(

    y_test,

    y_prob

)

plt.figure(figsize=(7,5))

plt.plot(

    fpr,

    tpr,

    linewidth=2,

    label=f"AUC = {auc:.3f}"

)

plt.plot(

    [0,1],

    [0,1],

    linestyle="--"

)

plt.xlabel("False Positive Rate")

plt.ylabel("True Positive Rate")

plt.title("ROC Curve")

plt.legend()

plt.grid(True)

plt.tight_layout()

plt.show()

# ==========================================================================
# Predict New Messages
# ==========================================================================

sample_messages = [

    "Congratulations! You have won a free iPhone. Claim now.",

    "Your Amazon order has been delivered successfully.",

    "Limited time offer. Win cash prizes today.",

    "Meeting is scheduled tomorrow at 10 AM.",

    "Click here to claim your lottery prize."

]

sample_messages = [

    clean_text(message)

    for message in sample_messages

]

sample_vector = vectorizer.transform(

    sample_messages

)

sample_prediction = model.predict(

    sample_vector

)

sample_probability = model.predict_proba(

    sample_vector

)

print("=" * 80)
print("NEW MESSAGE PREDICTIONS")
print("=" * 80)

print()

for i, message in enumerate(sample_messages):

    label = "Spam" if sample_prediction[i] == 1 else "Ham"

    probability = sample_probability[i].max()

    print(f"Message {i+1}")

    print(message)

    print("Prediction :", label)

    print("Confidence :", round(probability,4))

    print("-" * 60)

print()

# ==========================================================================
# Business Insights
# ==========================================================================

print("=" * 80)
print("BUSINESS INSIGHTS")
print("=" * 80)

print()

insights = [

    "Naive Bayes can automatically detect spam messages with high accuracy.",

    "TF-IDF helps identify important words such as 'free', 'win', 'offer', and 'prize'.",

    "Spam filtering improves user experience by reducing unwanted messages.",

    "The model can be integrated into email services and messaging applications.",

    "False Negatives should be minimized because spam messages may contain phishing or malicious links.",

    "The model should assist users by filtering suspicious messages automatically."

]

for i, insight in enumerate(insights, start=1):

    print(f"{i}. {insight}")

print()

"""
===========================================================================
PROJECT WORKFLOW
===========================================================================

Raw SMS Messages

↓

Data Cleaning

↓

Label Encoding

↓

TF-IDF Vectorization

↓

Train Test Split

↓

Multinomial Naive Bayes

↓

Prediction

↓

Model Evaluation

↓

Business Insights
"""

"""
===========================================================================
WHY MULTINOMIAL NAIVE BAYES?
===========================================================================

Multinomial Naive Bayes is designed for

- Count Data
- Word Frequency
- Text Classification

Advantages

- Fast Training
- Fast Prediction
- Works Extremely Well for NLP Problems
- Handles Large Vocabulary Efficiently

Applications

- Spam Detection
- Sentiment Analysis
- News Classification
- Language Detection
"""

"""
===========================================================================
WHY TF-IDF INSTEAD OF RAW TEXT?
===========================================================================

Machine Learning models cannot understand raw text.

TF-IDF converts text into numerical features.

Advantages

- Gives more importance to meaningful words.
- Reduces the importance of common words.
- Improves Classification Accuracy.

Examples of Important Words

- free
- winner
- prize
- claim
- congratulations
"""

"""
===========================================================================
MODEL PERFORMANCE INTERPRETATION
===========================================================================

Accuracy

- Overall Correct Predictions

Precision

- Correct Spam Predictions

Recall

- Actual Spam Messages Correctly Detected

F1 Score

- Balance between Precision and Recall

ROC AUC

- Overall Classification Performance

Higher values indicate a better model.
"""

"""
===========================================================================
BEST PRACTICES
===========================================================================

- Clean text before training.
- Remove unnecessary symbols and numbers.
- Convert text to lowercase.
- Use TF-IDF for feature extraction.
- Tune the Alpha parameter.
- Evaluate using multiple metrics.
- Validate on unseen data.
"""

"""
===========================================================================
COMMON MISTAKES
===========================================================================

- Using raw text without preprocessing.
- Ignoring stop words.
- Choosing the wrong Naive Bayes variant.
- Ignoring Laplace Smoothing.
- Evaluating only Training Accuracy.
- Ignoring Class Imbalance.
"""

"""
===========================================================================
TIME COMPLEXITY
===========================================================================

TF-IDF Vectorization

- O(n × d)

Training

- O(n × d)

Prediction

- O(c × d)

Space Complexity

- O(c × d)

where

n = Number of Messages

d = Number of Features

c = Number of Classes
"""

"""
===========================================================================
MEMORY TRICK
===========================================================================

Raw Text

↓

Clean Text

↓

TF-IDF

↓

MultinomialNB

↓

Prediction

↓

Evaluation
"""

"""
===========================================================================
INTERVIEW QUESTIONS
===========================================================================

1. Why is MultinomialNB used for Spam Detection?

2. Why is TF-IDF preferred over raw text?

3. Difference between CountVectorizer and TF-IDF?

4. Why can't GaussianNB be used for text classification?

5. What is Laplace Smoothing?

6. What is the Zero Probability Problem?

7. Which evaluation metric is most important for Spam Detection?

8. Why is Precision important in Spam Detection?

9. What are the advantages of Naive Bayes for NLP?

10. How can Spam Detection accuracy be improved?

11. Why is text preprocessing necessary?

12. Which Naive Bayes variant would you use for binary features?

===========================================================================
CONCLUSION
===========================================================================

In this project, we built an Email Spam Detection System using
TF-IDF Vectorization and Multinomial Naive Bayes.

Steps Performed

- Data Inspection
- Data Cleaning
- Label Encoding
- TF-IDF Feature Extraction
- Train-Test Split
- Model Training
- Prediction
- Model Evaluation
- Confusion Matrix
- ROC Curve
- Business Insights

The model demonstrates why Naive Bayes is one of the most effective
algorithms for NLP and Text Classification problems. It is simple,
fast, and performs exceptionally well for Spam Detection.

===========================================================================
"""