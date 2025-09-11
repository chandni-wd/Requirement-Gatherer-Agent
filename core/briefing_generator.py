import os
from typing import List, Dict
from langchain_google_genai import ChatGoogleGenerativeAI
import docx
import pypdf
from io import BytesIO

# --- Helper Function to Extract Text from Files ---

def extract_text_from_file(file_content: bytes, file_name: str) -> str:
    """Extracts text from the content of a PDF or DOCX file."""
    text = ""
    try:
        if file_name.lower().endswith(".pdf"):
            # Read PDF from in-memory bytes
            pdf_reader = pypdf.PdfReader(BytesIO(file_content))
            for page in pdf_reader.pages:
                text += page.extract_text() or ""
        elif file_name.lower().endswith(".docx"):
            # Read DOCX from in-memory bytes
            doc = docx.Document(BytesIO(file_content))
            for para in doc.paragraphs:
                text += para.text + "\n"
    except Exception as e:
        return f"Error reading {file_name}: {e}"
    return text


# --- Main Generator Function ---

async def generate_intelligence_brief(
    client_name: str,
    industry: str,
    ba_input: str,
    presales_doc_content: bytes,
    presales_doc_name: str,
    additional_docs: List[Dict[str, any]]
) -> str:
    """
    Generates the Pre-Meeting Intelligence Brief using Google's Gemini model.
    """
    # For this step, we'll just confirm we can read the files.
    # In the next step, we'll add the actual AI call here.

    # 1. Initialize the Gemini LLM
    # Ensure you have your GOOGLE_API_KEY set in your .env file
    llm = ChatGoogleGenerativeAI(model="gemini-pro")

    # 2. Extract text from all documents
    presales_text = extract_text_from_file(presales_doc_content, presales_doc_name)

    additional_docs_text = ""
    for doc in additional_docs:
        content = await doc['file'].read()
        text = extract_text_from_file(content, doc['file'].filename)
        additional_docs_text += f"\n--- Content from {doc['file'].filename} ---\n"
        additional_docs_text += f"(BA's explanation: {doc['explanation']})\n"
        additional_docs_text += text
        additional_docs_text += "\n--- End of Content ---\n"

    # 3. For now, return a summary of the extracted text as a placeholder
    brief_summary = f"""
    **Successfully Processed Inputs for {client_name}**

    **Industry:** {industry}
    **BA's Focus:** {ba_input}

    **Presales Document ({presales_doc_name}):**
    {presales_text[:500]}... (First 500 characters)

    **Additional Documents:**
    {additional_docs_text[:500]}... (First 500 characters)

    **Next Step:** The AI will now synthesize this information.
    """

    return brief_summary