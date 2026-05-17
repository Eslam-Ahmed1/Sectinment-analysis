import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, classification_report
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
df = pd.read_csv('Tweets.csv')
df=df[["text","Label"]]
df.dropna(inplace=True)
df.drop_duplicates(inplace=True)
df.isnull().sum()

plt.figure(figsize=(10, 6))
sns.histplot(df["Label"], color='red')
plt.xlabel('value')
plt.ylabel('Frequency')

if __name__ == "__main__":
    plt.show()

# Split
X_train, X_test, y_train, y_test = train_test_split(df['text'], df['Label'], test_size=0.2, random_state=42)

# Vectorize
vectorizer = TfidfVectorizer(ngram_range=(1,2), max_features=5000)
X_train_vec = vectorizer.fit_transform(X_train)
X_test_vec = vectorizer.transform(X_test)

# Logistic Regression
lr_model = LogisticRegression(class_weight='balanced', max_iter=500)
lr_model.fit(X_train_vec, y_train)
lr_pred = lr_model.predict(X_test_vec)

# Naive Bayes
nb_model = MultinomialNB()
nb_model.fit(X_train_vec, y_train)
nb_pred = nb_model.predict(X_test_vec)

# Compare
if __name__ == "__main__":
    print("Logistic Regression Accuracy:", accuracy_score(y_test, lr_pred))
    print("Naive Bayes Accuracy:", accuracy_score(y_test, nb_pred))
    print("\nDetailed Report (Logistic Regression):\n", classification_report(y_test, lr_pred))
    
    # Save models to disk for production use
    joblib.dump(vectorizer, 'tfidf_vectorizer.pkl')
    joblib.dump(lr_model, 'lr_model.pkl')
    joblib.dump(nb_model, 'nb_model.pkl')
    print("\nModels successfully saved to disk.")