import pandas as pd
import numpy as np
import yfinance as yf
import matplotlib.pyplot as plt
from nltk.sentiment.vader import SentimentIntensityAnalyzer
import nltk
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score
nltk.download('vader_lexicon')
file_path = r"C:\Users\Lenovo\Desktop\pbl\modified\data.csv"
data = pd.read_csv(file_path)
data.columns = data.columns.str.lower()
print("Columns found in dataset:", data.columns.tolist())
data.rename(columns={'tweet': 'text', 'date_time': 'date'}, inplace=True)
data.dropna(subset=['text', 'date'], inplace=True)
sia = SentimentIntensityAnalyzer()
data['sentiment_score'] = data['text'].apply(lambda x: sia.polarity_scores(str(x))['compound'])
data['date'] = pd.to_datetime(data['date'], errors='coerce')
daily_sentiment = data.groupby(data['date'].dt.date)['sentiment_score'].mean().reset_index()
daily_sentiment.rename(columns={'date': 'date'}, inplace=True)
print("Daily sentiment data ready:")
print(daily_sentiment.head())
start_date = str(daily_sentiment['date'].min())
end_date = str(daily_sentiment['date'].max())
stock = yf.download("TSLA", start=start_date, end=end_date)
stock.reset_index(inplace=True)
if isinstance(stock.columns, pd.MultiIndex):
    stock.columns = ['_'.join(col).strip() if isinstance(col, tuple) else col for col in stock.columns]
stock.columns = stock.columns.str.lower()
for col in stock.columns:
    if 'date' in col:
        stock.rename(columns={col: 'date'}, inplace=True)

print(f"Loaded stock data from {start_date} to {end_date}")
print("Stock columns:", stock.columns.tolist())
daily_sentiment['date'] = pd.to_datetime(daily_sentiment['date'])
stock['date'] = pd.to_datetime(stock['date'])
combined = pd.merge(daily_sentiment, stock, on='date', how='inner')
print(" Merged data shape:", combined.shape)
close_col = [col for col in stock.columns if 'close' in col][0]
correlation = combined['sentiment_score'].corr(combined[close_col])
print(f"\n Correlation between sentiment and stock price: {correlation:.4f}")
plt.figure(figsize=(6,5))
plt.scatter(combined['sentiment_score'], combined[close_col], color='darkorange')
plt.title('Sentiment vs Tesla Stock Price')
plt.xlabel('Average Sentiment Score')
plt.ylabel('Stock Closing Price ($)')
plt.grid(True)
plt.tight_layout()
plt.show()
fig, ax1 = plt.subplots(figsize=(12,6))
ax1.plot(combined['date'], combined[close_col], color='tab:blue', linewidth=2, label='Tesla Stock Close ($)')
ax1.set_xlabel('Date')
ax1.set_ylabel('Stock Price ($)', color='tab:blue')
ax1.tick_params(axis='y', labelcolor='tab:blue')
ax2 = ax1.twinx()
ax2.plot(combined['date'], combined['sentiment_score'], color='tab:red', linewidth=2, alpha=0.6, label='Sentiment')
ax2.set_ylabel('Average Sentiment', color='tab:red')
ax2.tick_params(axis='y', labelcolor='tab:red')
plt.title('Tesla Stock vs Twitter Sentiment Over Time')
fig.tight_layout()
plt.show()
print("\nTraining Random Forest model...")

X = combined[['sentiment_score']]
y = combined[close_col]

if len(X) < 5:
    print("Not enough data points for training.")
else:
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, shuffle=False)

    model = RandomForestRegressor(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    r2 = r2_score(y_test, y_pred)

    print(f"Random Forest R² Score: {r2:.4f}")

    plt.figure(figsize=(8,5))
    plt.plot(y_test.values, label='Actual', color='blue')
    plt.plot(y_pred, label='Predicted', color='orange', linestyle='--')
    plt.title('Random Forest Stock Price Prediction from Sentiment')
    plt.xlabel('Days')
    plt.ylabel('Stock Price ($)')
    plt.legend()
    plt.tight_layout()
    plt.show()
