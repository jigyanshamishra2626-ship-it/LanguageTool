import streamlit as st
import nltk
from nltk.tokenize import word_tokenize
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# NLTK data download (Dono punkt aur punkt_tab safely download honge)
try:
    nltk.data.find('tokenizers/punkt')
    nltk.data.find('tokenizers/punkt_tab')
except LookupError:
    nltk.download('punkt')
    nltk.download('punkt_tab')

# 1. Collect FAQs (Questions and Answers)
faq_data = {
    "what is ai": "AI stands for Artificial Intelligence. It is the simulation of human intelligence by machines.",
    "what is ml": "ML stands for Machine Learning. It is a subset of AI that allows systems to learn from data.",
    "what is python": "Python is a popular, high-level programming language known for its simplicity and readability.",
    "how to contact support": "You can contact support by emailing us at support@example.com.",
    "what is codealpha": "CodeAlpha is an internship platform providing real-world experience to students."
}

# Preprocessing function (Tokenization)
def preprocess_text(text):
    tokens = word_tokenize(text.lower())
    return " ".join(tokens)

# Function to match user intent using Cosine Similarity
def get_faq_response(user_query):
    questions = list(faq_data.keys())
    answers = list(faq_data.values())
    
    # Preprocess all questions and user query
    cleaned_questions = [preprocess_text(q) for q in questions]
    cleaned_user_query = preprocess_text(user_query)
    
    # Vectorize using TF-IDF
    vectorizer = TfidfVectorizer()
    tfidf_matrix = vectorizer.fit_transform(cleaned_questions + [cleaned_user_query])
    
    # Calculate cosine similarity between user query (last item) and all questions
    similarity_scores = cosine_similarity(tfidf_matrix[-1], tfidf_matrix[:-1])[0]
    
    # Find the best match
    best_match_idx = similarity_scores.argmax()
    highest_score = similarity_scores[best_match_idx]
    
    # If similarity is too low (e.g., less than 20%), return a default message
    if highest_score < 0.2:
        return "I'm sorry, I couldn't find an answer to that question in my FAQs."
    
    return answers[best_match_idx]

# --- Streamlit Chat UI ---
st.set_page_config(page_title="FAQ Chatbot", page_icon="🤖")
st.title("🤖 NLP-Based FAQ Chatbot")
st.caption("Built with NLTK & Cosine Similarity | CodeAlpha Internship")

# Sidebar to show available FAQs to user
with st.sidebar:
    st.header("📌 Ask me things like:")
    for q in faq_data.keys():
        st.write(f"- *{q.capitalize()}?*")

# Initialize chat history
if "chat_history" not in st.session_state:
    st.session_state.chat_history = [
        {"role": "assistant", "content": "Hello! I am your FAQ assistant. Ask me anything about AI, ML, or Python!"}
    ]

# Display chat history
for message in st.session_state.chat_history:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# User input
if user_input := st.chat_input("Type your question here..."):
    # Show user message
    with st.chat_message("user"):
        st.markdown(user_input)
    st.session_state.chat_history.append({"role": "user", "content": user_input})
    
    # Get response from FAQ matcher
    bot_response = get_faq_response(user_input)
    
    # Show bot response
    with st.chat_message("assistant"):
        st.markdown(bot_response)
    st.session_state.chat_history.append({"role": "assistant", "content": bot_response})