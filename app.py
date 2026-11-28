import pandas as pd
import streamlit as st

from src.predict_pipeline import load_bundle, predict_news

st.set_page_config(page_title="Urdu Fake News Checker", page_icon="📰")
st.title("📰 Urdu Fake News Checker")
st.write("Paste an Urdu news item below, then click **Predict**.")

_, meta = load_bundle()

text = st.text_area("News text (اردو)", height=200,
                    placeholder="یہاں خبر لکھیں یا پیسٹ کریں...")

if st.button("Predict", type="primary"):
    if not text.strip():
        st.warning("Please paste some text first.")
    else:
        result = predict_news(text)
        label = result["prediction"]
        if label == "FAKE":
            st.error(f"Prediction: **{label}**")
        else:
            st.success(f"Prediction: **{label}**")
        st.metric("Confidence", f"{result['confidence'] * 100:.1f}%")
        st.bar_chart(pd.Series(result["probabilities"], name="Probability"))
        with st.expander("Numbers the model used"):
            st.dataframe(pd.Series(result["features"], name="value").to_frame())

st.caption(
    f"Random Forest with scaling | Test accuracy: {meta['accuracy']:.1%} | "
    "Limitation: the model only sees text style and length (14 numbers), not the meaning of the news."
)
