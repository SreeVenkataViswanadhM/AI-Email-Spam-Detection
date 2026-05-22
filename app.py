import streamlit as st
import matplotlib.pyplot as plt
from wordcloud import WordCloud
import pickle
import nltk
import plotly.express as px
import pandas as pd

from nltk.corpus import stopwords
from nltk.stem.porter import PorterStemmer

# Download NLTK resources
nltk.download('punkt')
nltk.download('punkt_tab')
nltk.download('stopwords')

# Page config
st.set_page_config(
    page_title="AI Spam Detector",
    page_icon="📧",
    layout="wide"
)

# Custom CSS
st.markdown("""
<style>

/* Main background */
.stApp {
    background: linear-gradient(to right, #0f172a, #111827);
    color: white;
}

/* Text area */
.stTextArea textarea {
    background-color: #1e293b !important;
    color: white !important;
    border-radius: 12px;
    border: 2px solid #00ffaa;
    font-size: 16px;
}

/* Buttons */
div.stButton > button {
    background: linear-gradient(90deg, #00ffaa, #00c3ff);
    color: black;
    border-radius: 12px;
    height: 3.2em;
    width: 100%;
    font-size: 18px;
    font-weight: bold;
    border: none;
}

/* Sidebar */
section[data-testid="stSidebar"] {
    background-color: #111827;
}

/* Headers */
h1, h2, h3 {
    color: #00ffaa;
}

</style>
""", unsafe_allow_html=True)

# Sidebar
st.sidebar.title("📊 Dashboard")
st.sidebar.write("AI Powered Email Spam Detection System")

# Model scores
model_scores = {
    "SVM": 97.04,
    "Random Forest": 96.86,
    "Naive Bayes": 96.50,
    "Logistic Regression": 95.60
}

# Sidebar leaderboard
st.sidebar.subheader("🏆 Model Leaderboard")

for model_name, score in model_scores.items():
    st.sidebar.write(f"{model_name}: {score}%")

# Accuracy comparison chart
st.subheader("📈 Model Accuracy Comparison")

chart_df = pd.DataFrame({
    "Model": list(model_scores.keys()),
    "Accuracy": list(model_scores.values())
})

fig_bar = px.bar(
    chart_df,
    x="Model",
    y="Accuracy",
    color="Model",
    title="AI Model Performance"
)

fig_bar.update_layout(
    paper_bgcolor='#111827',
    plot_bgcolor='#111827',
    font_color='white'
)

st.plotly_chart(fig_bar, use_container_width=True)

# Initialize stemmer
ps = PorterStemmer()

# Text preprocessing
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

# Load model/vectorizer
tfidf = pickle.load(open('models/vectorizer.pkl', 'rb'))
model = pickle.load(open('models/model.pkl', 'rb'))

# Main title
st.title("📧 AI Email Spam Detection")

st.write("Detect spam messages using Machine Learning + NLP")

# Input box
input_message = st.text_area(
    "Enter your email/message below:"
)

# Predict button
if st.button("Predict Message"):

    transformed_message = transform_text(input_message)

    vector_input = tfidf.transform([transformed_message]).toarray()
    prediction = model.predict(vector_input)[0]

    probability = model.predict_proba(vector_input)[0]

    spam_probability = round(probability[1] * 100, 2)
    ham_probability = round(probability[0] * 100, 2)

    # Confidence meter
    st.subheader("🎯 Prediction Confidence")

    st.progress(int(max(spam_probability, ham_probability)))

    # Result
    st.subheader("Prediction Result")

    if prediction == 1:
        st.error(f"🚨 SPAM MESSAGE ({spam_probability}%)")
    else:
        st.success(f"✅ NOT SPAM ({ham_probability}%)")

    # Pie chart
    chart_data = pd.DataFrame({
        'Category': ['Spam', 'Not Spam'],
        'Probability': [spam_probability, ham_probability]
    })

    fig = px.pie(
        chart_data,
        values='Probability',
        names='Category',
        title='Prediction Confidence',
        hole=0.4
    )

    fig.update_layout(
        paper_bgcolor='#111827',
        plot_bgcolor='#111827',
        font_color='white'
    )

    st.plotly_chart(fig, use_container_width=True)

# WordCloud
st.subheader("☁️ Common Spam Keywords")

spam_words = """
free win urgent claim money reward click offer limited
winner congratulations cash prize iphone lottery now
"""

wordcloud = WordCloud(
    width=800,
    height=400,
    background_color='black'
).generate(spam_words)

fig, ax = plt.subplots(figsize=(10,5))

ax.imshow(wordcloud)

ax.axis("off")

st.pyplot(fig)

# Footer
st.markdown("---")
st.write("Built with ❤️ using Streamlit, NLP, and Machine Learning")