"""Extract plain text from an uploaded PDF file using PyMuPDF."""

import fitz  # PyMuPDF


def extract_text_from_pdf(uploaded_file) -> str:
    """Read a PDF file object and return all extracted text as a single string."""
    # Read the raw bytes from Streamlit's UploadedFile
    pdf_bytes = uploaded_file.getvalue()

    pages_text = []
    # Open the PDF from memory and extract text from each page
    with fitz.open(stream=pdf_bytes, filetype="pdf") as doc:
        for page in doc:
            page_text = page.get_text("text").strip()
            if page_text:
                pages_text.append(page_text)

    return "\n\n".join(pages_text)
