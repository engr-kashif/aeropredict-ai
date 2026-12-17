from groq import Groq
import streamlit as st
import json

def generate_rca_explanation(event, factors, python_summary):

    api_key = st.secrets["GROQ_API_KEY"]
    model = st.secrets.get(
        "GROQ_MODEL",
        "openai/gpt-oss-20b"
    )

    client = Groq(api_key=api_key)

    # Send structured evidence and Python analysis
    # to Groq for explanation.
