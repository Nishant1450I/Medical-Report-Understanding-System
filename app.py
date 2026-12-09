"""Streamlit UI for the Medical Report Understanding System."""

import streamlit as st

from rag.chunker import split_text_into_chunks
from rag.embedder import create_embeddings, embed_query
from rag.llm import generate_answer, get_api_key
from rag.pdf_loader import extract_text_from_pdf
from rag.vector_store import get_all_chunks, search_similar_chunks, store_chunks


def init_session_state() -> None:
    """Initialize Streamlit session state variables."""
    if "report_processed" not in st.session_state:
        st.session_state["report_processed"] = False
    if "report_name" not in st.session_state:
        st.session_state["report_name"] = ""


def process_uploaded_report(uploaded_file) -> None:
    """Extract, chunk, embed, and store the uploaded PDF report."""
    if uploaded_file is None:
        st.error("Please upload a medical report PDF first.")
        return

    with st.spinner("Processing your medical report..."):
        text = extract_text_from_pdf(uploaded_file)
        if not text.strip():
            st.error(
                "No extractable text was found in this PDF. "
                "Please upload a text-based PDF (scanned image PDFs are not supported)."
            )
            return

        chunks = split_text_into_chunks(text, chunk_size=500, chunk_overlap=50)
        embeddings = create_embeddings(chunks)
        store_chunks(chunks, embeddings)

        st.session_state["report_processed"] = True
        st.session_state["report_name"] = uploaded_file.name

    st.success(
        f"Report '{uploaded_file.name}' processed successfully "
        f"({len(chunks)} chunks stored). You can now ask questions below."
    )


def is_summary_question(question: str) -> bool:
    """Check if the user is asking for an overall summary of the report."""
    lowered = question.lower()
    summary_phrases = (
        "summarize",
        "summary",
        "overview",
        "complete report",
        "whole report",
        "entire report",
    )
    return any(phrase in lowered for phrase in summary_phrases)


def answer_question(question: str) -> None:
    """Retrieve relevant chunks (or all chunks for summaries) and generate an answer."""
    if not st.session_state.get("report_processed"):
        st.error("Please upload and process a medical report PDF before asking a question.")
        return

    if not question.strip():
        st.warning("Please type a question about your report.")
        return

    if not get_api_key():
        st.error(
            "Missing GEMINI_API_KEY. For local runs, add it to `.env`. "
            "For Streamlit Cloud, add `GEMINI_API_KEY = \"your_key\"` in Settings → Secrets."
        )
        return

    try:
        with st.spinner("Searching your report and generating a simple explanation..."):
            if is_summary_question(question):
                top_chunks = get_all_chunks()
            else:
                query_embedding = embed_query(question)
                top_chunks = search_similar_chunks(query_embedding, top_k=3)

            if not top_chunks:
                st.error("No report content was found. Please process your report again.")
                return

            answer = generate_answer(question, top_chunks)

        st.subheader("Answer")
        st.write(answer)

        with st.expander("Show source chunks"):
            for index, chunk in enumerate(top_chunks, start=1):
                st.markdown(f"**Chunk {index}:**")
                st.write(chunk)
                if index < len(top_chunks):
                    st.divider()
    except Exception as exc:
        st.error(f"Could not generate an answer: {exc}")


def main() -> None:
    """Render the Streamlit application."""
    st.set_page_config(
        page_title="Medical Report Understanding System",
        page_icon="🩺",
        layout="centered",
    )
    init_session_state()

    st.title("Medical Report Understanding System")
    st.info(
        "This tool is for educational purposes only and is not a substitute for "
        "professional medical advice."
    )

    # Step 1: Upload and process PDF report
    st.subheader("1. Upload Your Medical Report (PDF)")
    uploaded_file = st.file_uploader(
        "Choose a PDF file",
        type=["pdf"],
        help="Only text-based PDF files are supported.",
    )

    if st.button("Process Report"):
        process_uploaded_report(uploaded_file)

    if st.session_state.get("report_processed"):
        st.caption(f"Currently loaded report: {st.session_state['report_name']}")

    st.divider()

    # Step 2: Ask a question about the processed report
    st.subheader("2. Ask a Question")
    question = st.text_input(
        "What would you like to understand from your report?",
        placeholder="e.g., What is my hemoglobin level and is it normal?",
    )

    if st.button("Ask"):
        answer_question(question)


if __name__ == "__main__":
    main()
