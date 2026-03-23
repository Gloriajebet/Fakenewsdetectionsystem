import joblib

model = joblib.load("models/svm_fake_news_model.pkl")
vectorizer = joblib.load("models/vectorizer.pkl")

def predict_news(text):
    text_vec = vectorizer.transform([text])
    prediction = model.predict(text_vec)

    if prediction[0] == 1:
        return "Fake News"
    else:
        return "Real News"

while True:
    news = input("Enter news text (type exit to quit): ")

    if news.lower() == "exit":
        break

    print("Prediction:", predict_news(news))
    print()