import csv
import nltk
import string

from nltk.corpus import stopwords
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report
from nltk.stem import PorterStemmer
from nltk.stem import WordNetLemmatizer
from datetime import datetime
import os

nltk.download("stopwords", quiet=True)
nltk.download("wordnet", quiet=True)
nltk.download("omw-1.4", quiet=True)
nltk.download("averaged_perceptron_tagger_eng", quiet=True)

# Load dataset
with open("news_dataset.csv", "r", encoding="utf-8-sig", newline="") as file:
    reader = csv.DictReader(file)
    news_data = list(reader)

headlines = [row["headline"] for row in news_data]
categories = [row["category"] for row in news_data]

# Text preprocessing using NLTK
stop_words = set(stopwords.words("english"))
stemmer = PorterStemmer()
lemmatizer = WordNetLemmatizer()

def preprocess(text):
    words = nltk.wordpunct_tokenize(text.lower())
    words = [
        word for word in words
        if word not in stop_words and word not in string.punctuation
    ]
    stemmed_words = [stemmer.stem(word) for word in words]
    return " ".join(stemmed_words)

def perform_pos_tagging(text):
    tokens = nltk.wordpunct_tokenize(text)
    pos_tags = nltk.pos_tag(tokens)

    print("\n===== POS TAGGING =====")

    for word, tag in pos_tags:
        print(f"{word} --> {tag}")

def save_prediction(news, prediction):
    file_exists = os.path.exists("prediction_history.csv")

    with open("prediction_history.csv", "a", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)

        if not file_exists:
            writer.writerow(["Headline", "Category", "Date & Time"])

        writer.writerow([
            news,
            prediction,
            datetime.now().strftime("%d-%m-%Y %H:%M:%S")
        ])

    print("Prediction saved successfully!")

processed_headlines = [preprocess(text) for text in headlines]

# Split data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(
    processed_headlines,
    categories,
    test_size=0.20,
    random_state=42,
    stratify=categories
)

# Create the machine learning model
model = Pipeline([
    ("tfidf", TfidfVectorizer()),
    ("classifier", MultinomialNB())
])

# Train and evaluate the model
model.fit(X_train, y_train)
predictions = model.predict(X_test)

accuracy = accuracy_score(y_test, predictions)

print("\n===== NEWS CATEGORY CLASSIFIER =====")
print("Total articles:", len(headlines))
print("Training articles:", len(X_train))
print("Testing articles:", len(X_test))
print(f"Model accuracy: {accuracy * 100:.2f}%")

print("\nClassification Report:")
print(classification_report(y_test, predictions, zero_division=0))

# Train final model on all available data
model.fit(processed_headlines, categories)

# Predict category for new headlines
print("\n===== NEWS PREDICTION =====")

while True:
    news = input("\nEnter a news headline (or type 'exit'): ")

    if news.strip().lower() == "exit":
        print("Thank you for using News Category Classifier!")
        break

    if not news.strip():
        print("Please enter a headline.")
        continue

    prediction = model.predict([preprocess(news)])[0]

    print("Predicted Category:", prediction)
    save_prediction(news, prediction)

    perform_pos_tagging(news)