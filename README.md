# Urdu Fake News Checker

A Streamlit app that predicts whether an Urdu news item is **FAKE** or **TRUE**.
You paste the text, click Predict, and see the prediction, the confidence and a probability chart.

**Live app:** https://YOUR-APP-LINK.streamlit.app   <!-- add after Step 10 -->

## Dataset
Urdu Fake News dataset (`urdu_news.csv`, columns: Sr. No., News Items, Label).
Source: <WRITE WHERE YOU DOWNLOADED IT, e.g. Kaggle link>.
The raw data is text, so each news item is turned into 14 numbers (character count,
word count, average word length, punctuation, digits, ...) in `src/features.py`.

## Model
Scaler + Random Forest (100 trees) in one scikit-learn pipeline, 80/20 stratified split.
**Test accuracy: XX.X%** <!-- copy from python train.py -->

## Limitation
The model only sees the style and length of the text (14 numbers), not its meaning,
so it can be wrong on short or unusual items. It should not be used to judge real news.

## Run it
```
pip install -r requirements.txt
python train.py          # needs urdu_news.csv in this folder
streamlit run app.py
```

## Project structure
```
train.py                  trains and saves the model
src/features.py           text -> 14 numbers (shared by training and the app)
src/predict_pipeline.py   one prediction function
app.py                    the Streamlit page
models/                   model.joblib + meta.json (created by train.py)
requirements.txt          pinned libraries
```
