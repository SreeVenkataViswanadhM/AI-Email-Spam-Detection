import pandas as pd
import nltk
import pickle
import matplotlib.pyplot as plt

from nltk.corpus import stopwords
from nltk.stem.porter import PorterStemmer

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

# Models
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier

# Download NLTK data
nltk.download('punkt')
nltk.download('punkt_tab')
nltk.download('stopwords')

# Load dataset
df = pd.read_csv("data/spam.csv", encoding='latin-1')

# Keep required columns
df = df[['v1', 'v2']]
df.columns = ['label', 'message']

# Convert labels
df['label'] = df['label'].map({'ham': 0, 'spam': 1})

# Initialize stemmer
ps = PorterStemmer()

# Preprocessing function
def transform_text(text):

    text = text.lower()

    words = nltk.word_tokenize(text)

    clean_words = []

    for word in words:
        if word.isalnum():
            clean_words.append(word)

    final_words = []

    for word in clean_words:
        if word not in stopwords.words('english'):
            final_words.append(ps.stem(word))

    return " ".join(final_words)

# Apply preprocessing
df['transformed_message'] = df['message'].apply(transform_text)

# TF-IDF
tfidf = TfidfVectorizer(max_features=3000)

X = tfidf.fit_transform(df['transformed_message']).toarray()

y = df['label'].values

# Train/Test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=2
)

# Multiple models
models = {

    "Naive Bayes": MultinomialNB(),

    "Logistic Regression": LogisticRegression(max_iter=1000),

    "SVM": SVC(probability=True),

    "Random Forest": RandomForestClassifier()
}

best_model = None
best_accuracy = 0
best_model_name = ""

results = {}

# Train and evaluate
for name, model in models.items():

    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)

    accuracy = accuracy_score(y_test, y_pred)

    results[name] = accuracy

    print(f"{name} Accuracy: {accuracy}")

    # Save best model
    if accuracy > best_accuracy:
        best_accuracy = accuracy
        best_model = model
        best_model_name = name

# Save best model
pickle.dump(tfidf, open('models/vectorizer.pkl', 'wb'))
pickle.dump(best_model, open('models/model.pkl', 'wb'))

print("\nBest Model:", best_model_name)
print("Best Accuracy:", best_accuracy)
print("Model saved successfully!")

# Plot comparison chart
plt.figure(figsize=(8,5))

plt.bar(results.keys(), results.values())

plt.title("Model Accuracy Comparison")

plt.ylabel("Accuracy")

plt.xticks(rotation=15)

plt.show()