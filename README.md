# News_Category_Classifier
An NLP-based News Category Classifier built using Python, NLTK, and Machine Learning to automatically classify news headlines into five categories with a modern CustomTkinter GUI.
# 📰 News Category Classifier

### An NLP-Based Machine Learning Project for Automatic News Classification

## 📌 About the Project

News Category Classifier is a Python-based Natural Language Processing (NLP) and Machine Learning project that automatically classifies news headlines into different categories.

The project uses NLTK for text preprocessing and a Multinomial Naive Bayes algorithm for classification. It also provides a modern graphical user interface built using CustomTkinter, allowing users to enter news headlines and view their predicted categories.

## 🎯 Project Objectives

- Automate news headline classification.
- Understand and implement NLP techniques.
- Apply machine learning algorithms to text data.
- Build an interactive desktop application.
- Maintain a record of previous predictions.

## 🗂️ News Categories

The classifier supports five categories:

1. Politics
2. Sports
3. Technology
4. Business
5. Education

## ✨ Key Features

- **News Classification:** Automatically predicts the category of a given news headline.
- **Text Preprocessing:** Uses NLTK for cleaning and processing text.
- **Tokenization:** Breaks sentences into individual words.
- **Stemming:** Reduces words to their root forms.
- **Lemmatization:** Converts words into their meaningful base forms.
- **POS Tagging:** Identifies grammatical parts of speech.
- **TF-IDF Vectorization:** Converts text into numerical features.
- **Machine Learning:** Uses Multinomial Naive Bayes for classification.
- **Graphical User Interface:** Provides a modern interface using CustomTkinter.
- **Prediction History:** Saves previous predictions in a CSV file.

## 🛠️ Technologies Used

| Technology | Purpose |
|---|---|
| Python | Programming Language |
| NLTK | Natural Language Processing |
| Pandas | Dataset Handling |
| Scikit-learn | Machine Learning |
| TF-IDF | Text Feature Extraction |
| Multinomial Naive Bayes | Classification Algorithm |
| CustomTkinter | Graphical User Interface |
| CSV | Dataset and Prediction Storage |

## 🧠 NLP Techniques Implemented

The project implements the following NLP techniques:

1. Tokenization
2. Stopword Removal
3. Stemming
4. Lemmatization
5. Part-of-Speech (POS) Tagging

## 📊 Dataset Information

- Total Articles: 100
- Training Data: 80 Articles
- Testing Data: 20 Articles
- Number of Categories: 5
- Dataset Format: CSV

Each category contains 20 news headlines.

## 📈 Model Performance

The project achieved **85% accuracy** on the current train-test split.

The model uses:
- TF-IDF Vectorization
- Multinomial Naive Bayes
- 80:20 Training and Testing Split

*Note: Accuracy is based on the current dataset and test split. Performance may vary with larger and more diverse datasets.*

## 🖥️ Application Interface

The application provides:
- News headline input box
- Predict News button
- Clear button
- Predicted category display
- POS tagging results
- Dataset information
- Model accuracy information

## 📁 Project Structure

```text
News_Category_Classifier/
│
├── main.py
├── main_backup.py
├── gui.py
├── gui_backup.py
├── news_dataset.csv
├── news_dataset_backup.csv
└── prediction_history.csv
```

*The prediction history CSV is generated when predictions are saved.*

## ⚙️ Installation and Setup

### 1. Clone the Repository

```bash
git clone YOUR_REPOSITORY_URL
```

### 2. Navigate to the Project Directory

```bash
cd News-Category-Classifier
```

### 3. Install Required Libraries

```bash
pip install pandas nltk scikit-learn customtkinter
```

### 4. Run the Terminal Version

```bash
python main.py
```

### 5. Run the GUI Version

```bash
python gui.py
```

## 🚀 Future Enhancements

- Expand the dataset with more diverse news articles.
- Improve model performance through additional experiments.
- Explore advanced machine learning and deep learning models.
- Add more news categories.
- Enhance the graphical user interface.

## 🎓 Learning Outcomes

Through this project, I gained practical experience in:

- Natural Language Processing.
- Text preprocessing and feature extraction.
- Machine Learning model development.
- News text classification.
- Python application development.
- GUI development using CustomTkinter.
- Dataset handling and prediction storage.

## 👩‍💻 Developed By

**Pooja Patel**

B.Tech – Computer Science and Engineering (AI & ML)

