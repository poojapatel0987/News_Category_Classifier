import customtkinter as ctk
from tkinter import messagebox
import csv
import os
import string
from datetime import datetime

import nltk
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer, WordNetLemmatizer

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score


# =====================================
# CONFIGURATION
# =====================================

ctk.set_appearance_mode("light")
ctk.set_default_color_theme("blue")

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

DATASET_FILE = os.path.join(BASE_DIR, "news_dataset.csv")
HISTORY_FILE = os.path.join(BASE_DIR, "prediction_history.csv")


# =====================================
# NLTK DOWNLOADS
# =====================================

nltk.download("stopwords", quiet=True)
nltk.download("wordnet", quiet=True)
nltk.download("omw-1.4", quiet=True)
nltk.download("averaged_perceptron_tagger_eng", quiet=True)

stop_words = set(stopwords.words("english"))

stemmer = PorterStemmer()
lemmatizer = WordNetLemmatizer()


# =====================================
# PREPROCESSING
# =====================================

def preprocess(text):

    words = nltk.wordpunct_tokenize(text.lower())

    words = [
        word for word in words
        if word not in stop_words and word not in string.punctuation
    ]

    stemmed_words = [stemmer.stem(word) for word in words]

    lemmatized_words = [
        lemmatizer.lemmatize(word) for word in stemmed_words
    ]

    return " ".join(lemmatized_words)


# =====================================
# LOAD DATASET
# =====================================

def load_dataset():

    with open(DATASET_FILE, "r", encoding="utf-8-sig") as file:

        reader = csv.DictReader(file)
        data = list(reader)

    if not data:
        raise ValueError("Dataset is empty.")

    headlines = [row["headline"] for row in data]
    categories = [row["category"] for row in data]

    return headlines, categories


# =====================================
# TRAIN MODEL
# =====================================

headlines, categories = load_dataset()

processed_headlines = [
    preprocess(text) for text in headlines
]

X_train, X_test, y_train, y_test = train_test_split(
    processed_headlines,
    categories,
    test_size=0.20,
    random_state=42,
    stratify=categories
)

model = Pipeline([
    ("tfidf", TfidfVectorizer()),
    ("classifier", MultinomialNB())
])

model.fit(X_train, y_train)

test_predictions = model.predict(X_test)

accuracy = accuracy_score(y_test, test_predictions)

# Final training on complete dataset
model.fit(processed_headlines, categories)


# =====================================
# POS TAGGING
# =====================================

def perform_pos_tagging(text):

    tokens = nltk.wordpunct_tokenize(text)

    return nltk.pos_tag(tokens)


# =====================================
# SAVE HISTORY
# =====================================

def save_prediction(news, prediction):

    file_exists = os.path.exists(HISTORY_FILE)

    with open(HISTORY_FILE, "a", newline="", encoding="utf-8") as file:

        writer = csv.writer(file)

        if not file_exists:
            writer.writerow([
                "Headline",
                "Category",
                "Date & Time"
            ])

        writer.writerow([
            news,
            prediction,
            datetime.now().strftime("%d-%m-%Y %H:%M:%S")
        ])


# =====================================
# MAIN WINDOW
# =====================================

root = ctk.CTk()

root.title("News Category Classifier")

root.geometry("1050x780")

root.minsize(850, 680)

root.configure(fg_color="#F1F5F9")


# =====================================
# HEADER
# =====================================

header = ctk.CTkFrame(
    root,
    height=125,
    corner_radius=0,
    fg_color="#172B4D"
)

header.pack(fill="x")

header.pack_propagate(False)


title = ctk.CTkLabel(
    header,
    text="NEWS CATEGORY CLASSIFIER",
    font=("Arial", 30, "bold"),
    text_color="white"
)

title.pack(pady=(22, 5))


subtitle = ctk.CTkLabel(
    header,
    text="AI-Powered News Classification System",
    font=("Arial", 14),
    text_color="#CBD5E1"
)

subtitle.pack()


# =====================================
# MAIN CONTAINER
# =====================================

main_frame = ctk.CTkFrame(
    root,
    fg_color="transparent"
)

main_frame.pack(
    fill="both",
    expand=True,
    padx=35,
    pady=20
)


# =====================================
# INFORMATION CARDS
# =====================================

info_frame = ctk.CTkFrame(
    main_frame,
    fg_color="transparent"
)

info_frame.pack(fill="x", pady=(0, 18))


dataset_card = ctk.CTkFrame(
    info_frame,
    fg_color="white",
    corner_radius=12
)

dataset_card.pack(
    side="left",
    fill="x",
    expand=True,
    padx=(0, 10)
)


ctk.CTkLabel(
    dataset_card,
    text="TOTAL ARTICLES",
    font=("Arial", 12, "bold"),
    text_color="#64748B"
).pack(pady=(13, 3))


ctk.CTkLabel(
    dataset_card,
    text=str(len(headlines)),
    font=("Arial", 25, "bold"),
    text_color="#172B4D"
).pack(pady=(0, 13))


accuracy_card = ctk.CTkFrame(
    info_frame,
    fg_color="white",
    corner_radius=12
)

accuracy_card.pack(
    side="left",
    fill="x",
    expand=True,
    padx=(10, 0)
)


ctk.CTkLabel(
    accuracy_card,
    text="MODEL ACCURACY",
    font=("Arial", 12, "bold"),
    text_color="#64748B"
).pack(pady=(13, 3))


ctk.CTkLabel(
    accuracy_card,
    text=f"{accuracy * 100:.2f}%",
    font=("Arial", 25, "bold"),
    text_color="#16A085"
).pack(pady=(0, 13))


# =====================================
# INPUT SECTION
# =====================================

ctk.CTkLabel(
    main_frame,
    text="Enter News Headline",
    font=("Arial", 17, "bold"),
    text_color="#172B4D"
).pack(anchor="w", pady=(5, 8))


headline_input = ctk.CTkTextbox(
    main_frame,
    height=105,
    font=("Arial", 14),
    corner_radius=10,
    border_width=1,
    border_color="#CBD5E1",
    fg_color="white",
    text_color="#172B4D",
    wrap="word"
)

headline_input.pack(fill="x")


# =====================================
# BUTTONS
# =====================================

button_frame = ctk.CTkFrame(
    main_frame,
    fg_color="transparent"
)

button_frame.pack(pady=18)


# =====================================
# RESULT CARD
# =====================================

result_card = ctk.CTkFrame(
    main_frame,
    fg_color="white",
    corner_radius=12,
    height=85
)

result_card.pack(fill="x", pady=(0, 18))

result_card.pack_propagate(False)


result_label = ctk.CTkLabel(
    result_card,
    text="Predicted Category: ---",
    font=("Arial", 21, "bold"),
    text_color="#64748B"
)

result_label.pack(expand=True)


# =====================================
# POS TAGGING SECTION
# =====================================

ctk.CTkLabel(
    main_frame,
    text="POS TAGGING RESULTS",
    font=("Arial", 16, "bold"),
    text_color="#172B4D"
).pack(anchor="w", pady=(0, 8))


pos_output = ctk.CTkTextbox(
    main_frame,
    height=165,
    font=("Consolas", 13),
    corner_radius=10,
    border_width=1,
    border_color="#CBD5E1",
    fg_color="white",
    text_color="#334155"
)

pos_output.pack(fill="both", expand=True)

pos_output.configure(state="disabled")


# =====================================
# PREDICTION FUNCTION
# =====================================

def predict_news():

    news = headline_input.get("1.0", "end").strip()

    if not news:

        messagebox.showwarning(
            "Input Required",
            "Please enter a news headline!"
        )

        return

    processed_news = preprocess(news)

    if not processed_news:

        messagebox.showwarning(
            "Invalid Input",
            "Please enter meaningful English words."
        )

        return

    prediction = model.predict([processed_news])[0]

    save_prediction(news, prediction)

    category_colors = {
        "Politics": "#8E44AD",
        "Sports": "#E67E22",
        "Technology": "#2471A3",
        "Business": "#16A085",
        "Education": "#D35400"
    }

    result_label.configure(
        text=f"Predicted Category: {prediction}",
        text_color=category_colors.get(prediction, "#172B4D")
    )

    # POS TAGGING

    pos_results = perform_pos_tagging(news)

    pos_output.configure(state="normal")

    pos_output.delete("1.0", "end")

    pos_output.insert(
        "end",
        f"{'WORD':<25} POS TAG\n"
    )

    pos_output.insert("end", "-" * 42 + "\n")

    for word, tag in pos_results:

        pos_output.insert(
            "end",
            f"{word:<25} {tag}\n"
        )

    pos_output.configure(state="disabled")


# =====================================
# CLEAR FUNCTION
# =====================================

def clear_fields():

    headline_input.delete("1.0", "end")

    result_label.configure(
        text="Predicted Category: ---",
        text_color="#64748B"
    )

    pos_output.configure(state="normal")

    pos_output.delete("1.0", "end")

    pos_output.configure(state="disabled")


# =====================================
# BUTTON CREATION
# =====================================

predict_button = ctk.CTkButton(
    button_frame,
    text="PREDICT NEWS",
    command=predict_news,
    width=190,
    height=45,
    corner_radius=9,
    font=("Arial", 14, "bold"),
    fg_color="#2471A3",
    hover_color="#1A5276"
)

predict_button.pack(side="left", padx=10)


clear_button = ctk.CTkButton(
    button_frame,
    text="CLEAR",
    command=clear_fields,
    width=130,
    height=45,
    corner_radius=9,
    font=("Arial", 14, "bold"),
    fg_color="#64748B",
    hover_color="#475569"
)

clear_button.pack(side="left", padx=10)


# =====================================
# FOOTER
# =====================================

footer = ctk.CTkFrame(
    root,
    height=35,
    corner_radius=0,
    fg_color="#172B4D"
)

footer.pack(fill="x")

footer.pack_propagate(False)


ctk.CTkLabel(
    footer,
    text="News Category Classifier | Python • NLTK • Machine Learning",
    font=("Arial", 10),
    text_color="white"
).pack(pady=8)


# =====================================
# RUN APPLICATION
# =====================================

root.mainloop()