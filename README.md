# Medical Report Understanding System (RAG)

A beginner-friendly Streamlit web app that lets you upload a medical report PDF and ask questions about it in plain, easy-to-understand language using Retrieval-Augmented Generation (RAG).

> **Disclaimer:** This tool is for educational purposes only and is not a substitute for professional medical advice.

## Folder Structure

```text
medical-report-rag/
├── app.py                 # Streamlit web interface
├── rag/
│   ├── __init__.py
│   ├── pdf_loader.py      # Extract text from PDF using PyMuPDF
│   ├── chunker.py         # Split text into chunks
│   ├── embedder.py        # Load sentence-transformers model & create embeddings
│   ├── vector_store.py    # Store and search chunks in local ChromaDB
│   └── llm.py             # Build prompt and call Google Gemini API
├── requirements.txt
├── .env.example
└── README.md
```

## Setup Instructions

1. **Navigate to the project folder:**
   ```bash
   cd medical-report-rag
   ```

2. **Create and activate a virtual environment:**
   - **Windows (PowerShell):**
     ```powershell
     python -m venv venv
     .\venv\Scripts\Activate.ps1
     ```
   - **macOS / Linux:**
     ```bash
     python -m venv venv
     source venv/bin/activate
     ```

3. **Install the required packages:**
   ```bash
   pip install -r requirements.txt
   ```

4. **Set up your Gemini API key:**
   - Copy `.env.example` to `.env`:
     - **Windows:** `copy .env.example .env`
     - **macOS / Linux:** `cp .env.example .env`
   - Open `.env` and replace `your_key_here` with your actual Google Gemini API key:
     ```env
     GEMINI_API_KEY=your_actual_api_key
     ```

5. **Run the Streamlit app:**
   ```bash
   streamlit run app.py
   ```

## Example Questions to Try

1. "What is my hemoglobin level and is it normal?"
2. "Can you explain my cholesterol results in simple words?"
3. "What does the doctor's summary say?"
