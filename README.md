FAKE NEWS DETECTION USING NLP AND SVM.

PROJECT DESCRIPTION.

This project implements a Fake News Detection system using Natural Language Processing (NLP) and the Support Vector Machine as a supervised machine learning algorithm. The model is trained using the ISOT Fake and Real News Dataset from Kaggle. The system classifies news articles as either Fake or Real based on textual content.

DATASET.

The dataset used is the ISOT Fake News Dataset from Kaggle:
- Fake.csv
- True.csv

These datasets contain news title and text columns used for training the model.

TECHNOLOGIES USED.

- Python.
- Pandas.
- Scikit-learn.
- NLP (Stopwords, Lemmatization).
- TF-IDF Vectorization.
- Support Vector Machine (SVM).
- Joblib.

NLP PROCESSING STEPS.

The following preprocessing steps were applied:

- Convert text to lowercase.
- Remove punctuation and special characters.
- Tokenization.
- Stopword removal.
- Lemmatization.
- TF-IDF feature extraction.

MACHINE LEARNING ALGORITHM.

Support Vector Machine (SVM) was used because it performs well on high-dimensional text classification problems.

MODEL EVALUATION METRICS.

The model was evaluated using:

- Accuracy.
- Precision.
- Recall.
- F1 Score.
- Confusion Matrix.
- 5-Fold Cross Validation.

PROJECT STRUCTURE.

FakeNewsDetection
data/
Fake.csv
True.csv
models/
svm_fake_news_model.pkl 
vectorizer.pkl
train_model.py
predict.py
evaluate_model.py
README.md

HOW TO RUN THE PROJECT.

1. Train the model.

py -3.12 train_model.py

2. Predict news.

py -3.12 predict.py

Example prediction.

Input: NASA confirms water on Mars 

Output: Fake News

3. Evaluate the model.

py -3.12 evaluate_model.py

Results.

- Accuracy:99.77%
- Precision:99.83%
- Recall:99.74%
- F1 Score:99.78%
- Cross Validation Accuracy:98.95%

CONCLUSION.

The model successfully detects fake news using NLP and SVM with high accuracy. This system can help reduce misinformation spread on social media platforms.
