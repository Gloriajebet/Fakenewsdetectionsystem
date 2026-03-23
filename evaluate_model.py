import pandas as pd
import re
import joblib

from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
from sklearn.model_selection import cross_val_score

import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

# download once
try:
    nltk.download('stopwords', quiet=True)
    nltk.download('wordnet', quiet=True)
except Exception as e:
    print(f"Warning: NLTK data download encountered an issue: {e}")

# Load saved model
model = joblib.load("models/svm_fake_news_model.pkl")
vectorizer = joblib.load("models/vectorizer.pkl")

# Load ISOT dataset
fake = pd.read_csv("data/fakenews.csv/Fake.csv/Fake.csv")
true = pd.read_csv("data/fakenews.csv/True.csv/True.csv")

# Add labels
fake["label"] = 1
true["label"] = 0

# Combine
data = pd.concat([fake, true], ignore_index=True)

# Combine text
data["content"] = data["title"] + " " + data["text"]

# NLP preprocessing
stop_words = set(stopwords.words("english"))
lemmatizer = WordNetLemmatizer()

def clean_text(text):
    text = text.lower()
    text = re.sub(r'[^a-zA-Z\s]', '', text)
    tokens = text.split()
    tokens = [lemmatizer.lemmatize(word) for word in tokens if word not in stop_words]
    return " ".join(tokens)

data["content"] = data["content"].apply(clean_text)

X = data["content"]
y = data["label"]

# Transform
X_vec = vectorizer.transform(X)

# Predict
y_pred = model.predict(X_vec)

# Metrics
print("MODEL EVALUATION RESULTS")
print("------------------------")
print("Accuracy :", accuracy_score(y, y_pred))
print("Precision:", precision_score(y, y_pred))
print("Recall   :", recall_score(y, y_pred))
print("F1 Score :", f1_score(y, y_pred))

print("\nConfusion Matrix:\n", confusion_matrix(y, y_pred))

# K-Fold Validation
scores = cross_val_score(model, X_vec, y, cv=5)

print("\nK-Fold Cross Validation Scores:", scores)
print("Mean Accuracy:", scores.mean())