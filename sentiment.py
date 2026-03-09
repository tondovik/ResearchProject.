from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
import requests
import numpy as np
from config import NEWS_API_KEY

analyzer = SentimentIntensityAnalyzer()

def get_sentiment(company):

    url = f"https://newsapi.org/v2/everything?q={company}&apiKey={NEWS_API_KEY}&pageSize=20"

    news = requests.get(url).json()

    scores = []

    for article in news["articles"]:
        text = article["title"]
        score = analyzer.polarity_scores(text)["compound"]
        scores.append(score)

    if len(scores) == 0:
        return 0

    return np.mean(scores)