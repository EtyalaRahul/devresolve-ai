import streamlit as st
import requests
import os

# Backend URL
API_URL = os.getenv(
    "API_URL",
    "http://localhost:8000"
).rstrip("/")


# Page configuration
st.set_page_config(
    page_title="DevResolve AI",
    page_icon="⚡",
    layout="wide"
)

st.title("⚡ DevResolve AI")

st.caption(
    "Your AI-powered software troubleshooting assistant"
)


# Initialize chat history
if "messages" not in st.session_state:
    st.session_state.messages = []


# Sidebar
with st.sidebar:

    st.header("DevResolve AI")

    st.write("Powered by Agentic RAG")

    st.divider()

    st.write("### Technology Stack")

    st.write("• LangChain")
    st.write("• Groq")
    st.write("• Pinecone")
    st.write("• FastAPI")
    st.write("• Hugging Face")

    if st.button("Clear Chat", use_container_width=True):

        st.session_state.messages = []

        st.rerun()


# Display previous messages
for message in st.session_state.messages:

    with st.chat_message(message["role"]):

        st.markdown(message["content"])


# Accept user input
prompt = st.chat_input(
    "Ask a programming or deployment question..."
)


if prompt:

    # Store user message
    st.session_state.messages.append({
        "role": "user",
        "content": prompt
    })

    with st.chat_message("user"):

        st.markdown(prompt)


    # Generate assistant response
    with st.chat_message("assistant"):

        with st.spinner("Analyzing your question..."):

            try:

                response = requests.post(
                    f"{API_URL}/chat",
                    json={"message": prompt},
                    timeout=120
                )

                response.raise_for_status()

                answer = response.json()["answer"]

            except requests.exceptions.Timeout:

                answer = "Request timed out. Please try again."

            except requests.exceptions.RequestException:

                answer = "Unable to communicate with the backend."

            except (ValueError, KeyError):

                answer = "Invalid response from the backend."

        st.markdown(answer)


    # Store assistant response
    st.session_state.messages.append({
        "role": "assistant",
        "content": answer
    })