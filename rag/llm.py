"""Build the RAG prompt and generate a simple answer using Google Gemini."""

import os

import google.generativeai as genai
import streamlit as st
from dotenv import load_dotenv

# Load environment variables from a local .env file if present
load_dotenv()

DEFAULT_MODEL_NAME = "gemini-3.5-flash-lite"


def get_api_key() -> str | None:
    """Return the Gemini API key from .env/environment or Streamlit secrets."""
    load_dotenv(override=True)
    api_key = os.getenv("GEMINI_API_KEY", "").strip()

    # Fallback to Streamlit Community Cloud secrets if not in environment variables
    if not api_key or api_key == "your_key_here":
        try:
            api_key = str(st.secrets.get("GEMINI_API_KEY", "")).strip()
        except Exception:
            api_key = ""

    if not api_key or api_key == "your_key_here":
        return None
    return api_key


def build_prompt(question: str, context_chunks: list[str]) -> str:
    """Build a beginner-friendly, safety-constrained prompt for Gemini."""
    context_text = "\n\n---\n\n".join(context_chunks)

    return f"""You are a helpful medical report assistant for patients.
Follow these rules strictly:
1. Answer ONLY using the provided report context below. If the user asks for a summary or overview, summarize the key findings present in the provided context. Otherwise, if the answer is not in the context, say "I could not find this information in your report."
2. Explain in simple, non-technical language that a normal person can easily understand.
3. Briefly explain any medical terms in brackets, for example: hemoglobin (a protein in red blood cells that carries oxygen).
4. Do NOT diagnose any condition, prescribe medicine, or give treatment advice.
5. End every answer with this exact sentence: "Please consult your doctor for medical advice."

Report Context:
{context_text}

Patient's Question:
{question}

Answer:"""


def generate_answer(question: str, context_chunks: list[str]) -> str:
    """Send the retrieved report chunks and question to Gemini and return the answer."""
    api_key = get_api_key()
    if not api_key:
        raise ValueError(
            "GEMINI_API_KEY is missing. Please add your key to the .env file."
        )

    genai.configure(api_key=api_key)
    model_name = os.getenv("GEMINI_MODEL", DEFAULT_MODEL_NAME)
    model = genai.GenerativeModel(model_name)

    prompt = build_prompt(question, context_chunks)
    response = model.generate_content(prompt)

    answer = getattr(response, "text", "") or ""
    return answer.strip()
