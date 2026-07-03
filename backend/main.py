from fastapi import FastAPI
import pickle
from schema import SMSRequest

app = FastAPI(title="SMS Spam Detection API")

# Load model
with open("model.pkl", "rb") as f:
    vectorizer, model = pickle.load(f)

@app.get("/")
def home():
    return {"message": "SMS Spam Detection API running"}

@app.post("/predict")
def predict_spam(data: SMSRequest):
    text_vec = vectorizer.transform([data.message])
    prediction = model.predict(text_vec)[0]

    return {
        "spam": int(prediction),
        "result": "Spam" if prediction == 1 else "Not Spam"
    }
