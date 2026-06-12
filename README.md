# Sentiment Pro

Sentiment Pro is a Streamlit-based social media sentiment analysis dashboard. It analyzes comments, tweets, reviews, and CSV datasets to identify sentiment, detect emotions, visualize trends, and export results.

## Features

- Single text sentiment analysis
- Bulk CSV sentiment analysis
- Positive, negative, and neutral classification
- Emotion detection for joy, sadness, anger, fear, and neutral tone
- Smart suggested response generation
- VADER and TextBlob-based scoring
- Sentiment distribution chart
- Emotion breakdown chart
- Word cloud visualization
- Weekly and monthly mood insights using date data
- Excel export for analyzed results
- Modern dark SaaS-style Streamlit UI

## Tech Stack

- Python
- Streamlit
- VADER Sentiment
- TextBlob
- Pandas
- Plotly
- Matplotlib
- WordCloud
- OpenPyXL

## CSV Format

The uploaded CSV file should contain:

- `text` column: required
- `date` column: optional, used for weekly and monthly insights

Example:

```csv
text,date
I love this product,2026-05-22
I am disappointed with the service,2026-05-23
```

## Run Locally

Install dependencies:

```bash
pip install -r requirements.txt
```

Run the app:

```bash
streamlit run app.py
```

If `streamlit` is not recognized, use:

```bash
python -m streamlit run app.py
```

## Deployment

This project can be deployed on Streamlit Community Cloud by connecting the GitHub repository and selecting `app.py` as the main file.

## Project Purpose

This project was created as an internship demo project to demonstrate natural language processing, dashboard development, data visualization, CSV processing, and deployment-ready Python application development.
