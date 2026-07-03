import streamlit as st
import requests

st.title("📩 SMS Spam Detection")

message = st.text_area("Type SMS message")

if st.button("Check"):
    response = requests.post(
        "http://127.0.0.1:8000/predict",
        json={"message": message}
    )

    if response.status_code == 200:
        result = response.json()
        if result["spam"] == 1:
            st.error("🚫 Spam Message")
        else:
            st.success("✅ Not Spam")
    else:
        st.warning("API not responding")
