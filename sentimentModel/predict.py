import joblib

# Load the saved models from disk (no retraining required!)
vectorizer = joblib.load('tfidf_vectorizer.pkl')
nb_model = joblib.load('nb_model.pkl')
lr_model = joblib.load('lr_model.pkl')


def predict_sentiment(review_text):
    # Vectorize
    vec = vectorizer.transform([review_text])
    # Predict
    pred = lr_model.predict(vec)
    sentiment = pred[0]
    confidence = lr_model.predict_proba(vec)[0].max()
    
    return sentiment, confidence

if __name__ == "__main__":
    # Test it
    test_reviews = ["good", "bad", "not good", "not bad", "i love it", "i didn't love it", "it so bad", "so good"]
    for review in test_reviews:
        sentiment, confidence = predict_sentiment(review)
        print(f"Review: {review}")
        print(f"Sentiment: {sentiment} ({confidence:.2f})\n")