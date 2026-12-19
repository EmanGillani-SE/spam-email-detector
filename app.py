import pickle
import streamlit as st
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.sequence import pad_sequences

MAX_LEN = 100  # Apne Colab notebook wala maxlen yahan rakhein


@st.cache_resource
def load_artifacts():
    model = load_model("spam_email_model.keras")
    with open("tokenizer.pkl", "rb") as f:
        tokenizer = pickle.load(f)
    return model, tokenizer


st.title("Spam Email Detector")
st.write("Enter email text below to check whether it is Spam or Not Spam.")

email_text = st.text_area("Email Text", height=180)

if st.button("Predict"):
    if not email_text.strip():
        st.warning("Pehle koi email text likhein.")
    else:
        model, tokenizer = load_artifacts()
        seq = tokenizer.texts_to_sequences([email_text])
        padded = pad_sequences(seq, maxlen=MAX_LEN)
        prob = float(model.predict(padded, verbose=0)[0][0])

        if prob > 0.5:
            st.error(f"Result: SPAM EMAIL (Confidence: {prob:.2%})")
        else:
            st.success(f"Result: NOT SPAM (Confidence: {(1 - prob):.2%})")
