import pandas as pd
import pickle
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB

# Sample SMS data
data = {
    "message": [
        "win cash prize now",
        "free recharge offer",
        "call me when you are free",
        "are we meeting today",
        "urgent you won a lottery",
        "lets go for lunch",
        "claim your cash reward",
        "how was your day"
    ],
    "label": [1, 1, 0, 0, 1, 0, 1, 0]  # 1 = Spam, 0 = Not Spam
}

df = pd.DataFrame(data)

X = df["message"]
y = df["label"]

# NLP: TF-IDF
vectorizer = TfidfVectorizer()
X_vec = vectorizer.fit_transform(X)

# ML: Naive Bayes
model = MultinomialNB()
model.fit(X_vec, y)

# Save vectorizer + model
with open("backend/model.pkl", "wb") as f:
    pickle.dump((vectorizer, model), f)

print("✅ Model trained and saved")
