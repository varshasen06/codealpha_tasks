import json
import re
import streamlit as st
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


# -----------------------------
# Page Configuration
# -----------------------------
st.set_page_config(
    page_title="College FAQ Chatbot",
    page_icon="🎓",
    layout="centered"
)


# -----------------------------
# Load FAQ Data
# -----------------------------
with open("faq_data.json", "r", encoding="utf-8") as file:
    faq_data = json.load(file)


# -----------------------------
# Text Preprocessing
# -----------------------------
def preprocess_text(text):
    text = text.lower()
    text = re.sub(r"[^a-zA-Z0-9\s]", "", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


questions = [
    preprocess_text(item["question"])
    for item in faq_data
]

answers = [
    item["answer"]
    for item in faq_data
]


# -----------------------------
# TF-IDF Model
# -----------------------------
vectorizer = TfidfVectorizer(
    stop_words="english"
)

question_vectors = vectorizer.fit_transform(questions)


# -----------------------------
# Get Chatbot Response
# -----------------------------
def get_response(user_question):

    user_question = preprocess_text(user_question)

    if not user_question:
        return (
            "Please enter a question so I can help you. 😊",
            0
        )

    user_vector = vectorizer.transform([user_question])

    similarity_scores = cosine_similarity(
        user_vector,
        question_vectors
    )

    best_match_index = similarity_scores.argmax()
    best_score = similarity_scores[0][best_match_index]

    if best_score < 0.20:
        return (
            "Sorry, I couldn't find a suitable answer. "
            "Please ask about courses, admission, fees, "
            "placements, internships or college facilities.",
            best_score
        )

    return answers[best_match_index], best_score


# -----------------------------
# Header
# -----------------------------
st.title("🎓 College FAQ Chatbot")

st.write(
    "Ask questions about courses, admissions, fees, "
    "placements, internships and college facilities."
)

st.divider()


# -----------------------------
# Sidebar
# -----------------------------
with st.sidebar:

    st.header("🤖 About the Chatbot")

    st.write(
        "This AI-powered FAQ chatbot uses "
        "Natural Language Processing (NLP) "
        "to find the most relevant answer."
    )

    st.subheader("🧠 Technologies")

    st.write(
        "• Python\n"
        "• NLP\n"
        "• TF-IDF\n"
        "• Cosine Similarity\n"
        "• Scikit-learn\n"
        "• Streamlit"
    )

    st.divider()

    st.subheader("💡 Try asking")

    st.write(
        "• What courses do you offer?\n"
        "• How can I get admission?\n"
        "• Is hostel available?\n"
        "• Tell me about placements\n"
        "• Are internships available?"
    )

    st.divider()

    if st.button("🗑️ Clear Chat"):
        st.session_state.messages = []
        st.rerun()


# -----------------------------
# Initialize Chat History
# -----------------------------
if "messages" not in st.session_state:
    st.session_state.messages = []


# -----------------------------
# Display Chat History
# -----------------------------
for message in st.session_state.messages:

    with st.chat_message(message["role"]):
        st.write(message["content"])

        if (
            message["role"] == "assistant"
            and "score" in message
        ):
            st.caption(
                f"🔍 Match Score: "
                f"{message['score']:.2%}"
            )


# -----------------------------
# User Input
# -----------------------------
user_input = st.chat_input(
    "Ask your question..."
)


if user_input:

    # User message
    st.session_state.messages.append(
        {
            "role": "user",
            "content": user_input
        }
    )

    with st.chat_message("user"):
        st.write(user_input)


    # Bot response
    response, score = get_response(user_input)

    st.session_state.messages.append(
        {
            "role": "assistant",
            "content": response,
            "score": score
        }
    )

    with st.chat_message("assistant"):
        st.write(response)

        st.caption(
            f"🔍 Match Score: {score:.2%}"
        )


# -----------------------------
# Footer
# -----------------------------
st.divider()

st.caption(
    "🎓 College FAQ Chatbot | "
    "AI & NLP Project"
)