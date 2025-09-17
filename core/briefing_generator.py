import os
import json
import logging
from typing import List, Dict, Any
from langchain_google_genai import ChatGoogleGenerativeAI
import docx
import pypdf
import pandas as pd
from io import BytesIO
from dotenv import load_dotenv

# Load environment variables from a local .env file if present
load_dotenv()

# Configure basic logging once
logging.basicConfig(level=logging.INFO)

# --- Helper Function to Extract Text from Files ---


def extract_text_from_file(file_content: bytes, file_name: str) -> str:
    """Extracts text from PDF/DOCX or JSON string from XLSX/XLS files."""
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
        elif file_name.lower().endswith(".xlsx") or file_name.lower().endswith(".xls"):
            # Read Excel and convert to JSON (records per sheet)
            excel_file = BytesIO(file_content)
            sheets: Dict[str, pd.DataFrame] = pd.read_excel(excel_file, sheet_name=None)
            json_payload: Dict[str, List[Dict]] = {}
            for sheet_name, df in sheets.items():
                # Replace NaNs for cleaner JSON and limit extreme sizes if necessary
                cleaned_df = df.fillna("")
                # Convert to list of records
                json_payload[sheet_name] = cleaned_df.to_dict(orient="records")
            text = json.dumps({"type": "excel", "sheets": json_payload}, ensure_ascii=False)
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
    additional_docs: List[Dict[str, Any]]
) -> str:
    """
    Generates the Pre-Meeting Intelligence Brief using Google's Gemini model.
    """
    # 1) Initialize LLM if API key available
    api_key = os.getenv("GOOGLE_API_KEY")
    llm = None
    logging.info("[CORE] Starting brief generation for client='%s' industry='%s'", client_name, industry)
    if api_key:
        # Select stable default model; allow override via env LLM_MODEL
        model_name = os.getenv("LLM_MODEL", "gemini-1.5-flash")
        try:
            llm = ChatGoogleGenerativeAI(model=model_name, google_api_key=api_key, temperature=0.7)
            logging.info("[CORE] LLM initialized | model='%s'", model_name)
        except Exception as init_err:
            logging.error("[CORE] Failed to initialize LLM: %s", init_err)
            llm = None
    else:
        logging.warning("[CORE] GOOGLE_API_KEY not found; using fallback brief.")

    # 2) Extract text/JSON from all documents
    presales_text = extract_text_from_file(presales_doc_content, presales_doc_name)
    logging.info("[CORE] Extracted presales text | name='%s' size=%d chars", presales_doc_name, len(presales_text))

    additional_docs_text = ""
    for doc in additional_docs:
        content = await doc['file'].read()
        text = extract_text_from_file(content, doc['file'].filename)
        additional_docs_text += f"\n--- Content from {doc['file'].filename} ---\n"
        additional_docs_text += f"(BA's explanation: {doc['explanation']})\n"
        additional_docs_text += text
        additional_docs_text += "\n--- End of Content ---\n"
        logging.info("[CORE] Extracted additional doc | name='%s' size=%d chars", doc['file'].filename, len(text))

    # 3) Build prompt for five-section brief
    prompt = f"""
    You are a senior Business Analyst assistant. Create a concise, actionable pre-meeting intelligence brief.

    Inputs:
    - Client Name: {client_name}
    - Industry: {industry}
    - BA Focus: {ba_input}
    - Presales Document ({presales_doc_name}):
    {presales_text}
    - Additional Documents:
    {additional_docs_text}

    Instructions:
    Produce the brief with exactly these sections and formatting:

    1. Executive Summary
    - 3-4 sentences summarizing the client, the industry context, and the core project objective based only on the provided inputs.

    2. Company & Industry Analysis
    - Brief analysis of common challenges and technology trends in this industry.
    - Identify 2-3 key competitors for {client_name}. If uncertain from inputs, infer plausible competitors for the industry and clearly state that it is inferred.

    3. Project Scope & Key Objectives (from documents)
    - Bullet points of primary goals, scope, key features or requirements as stated or implied by the documents.

    4. Potential Risks & Ambiguities
    - Bullet points of unclear, contradictory, or high-risk areas to clarify.

    5. Suggested Discovery Questions
    - 5-7 insightful, open-ended questions tailored to the risks, BA focus, and typical needs in {industry}.

    Constraints:
    - Be concise and practical. Avoid generic filler.
    - Do not fabricate facts not supported or reasonably inferred from the inputs.
    - Use professional tone. Use markdown bullets for lists.
    """

    # 4) Generate with LLM or return deterministic fallback
    if llm is not None:
        try:
            logging.info("[CORE] Invoking LLM...")
            ai_message = await llm.ainvoke(prompt)
            content = getattr(ai_message, "content", None)
            if isinstance(content, str) and content.strip():
                logging.info("[CORE] LLM returned content | length=%d", len(content))
                return content
        except Exception as e:
            logging.error("[CORE] LLM generation failed: %s", e)
            # Fall back to template below if LLM fails
            pass

    # Fallback template when no API key or LLM error
    fallback_brief = f"""
    ### 1. Executive Summary
    {client_name} operates within the {industry} industry. Based on the provided materials, the project appears focused on delivering measurable outcomes aligned to the client's objectives. The scope centers on translating presales/SOW inputs into a clear discovery plan. The brief below outlines context, scope, risks, and targeted discovery questions.

    ### 2. Company & Industry Analysis
    - Common industry themes often include modernization, efficiency, data-driven decision making, and scalability.
    - Technology trends frequently involve cloud adoption, automation, analytics/AI, security, and integration.
    - Indicative competitors for {client_name} may include peers operating in the same segment; refine during discovery.

    ### 3. Project Scope & Key Objectives (from documents)
    - Key information extracted from presales/SOW and attachments will guide discovery priorities.
    - Highlights from presales: {presales_text[:300]}{'...' if len(presales_text) > 300 else ''}
    - Additional materials summary (truncated): {additional_docs_text[:300]}{'...' if len(additional_docs_text) > 300 else ''}

    ### 4. Potential Risks & Ambiguities
    - Requirements may be underspecified in areas such as platform choices, integrations, non-functional needs, or compliance.
    - Terminology or scope boundaries could be interpreted differently by stakeholders.
    - Dependencies on external systems and data quality may impact feasibility and timeline.

    ### 5. Suggested Discovery Questions
    - What are the top 3 business outcomes and success metrics for this initiative?
    - Which user groups and workflows are in scope for the initial release versus later phases?
    - What existing systems, data sources, and integrations are required, and who owns them?
    - What non-functional requirements (performance, security, compliance, availability) are mandatory?
    - What constraints (budget, timeline, vendors, technology) must we operate within?
    - How will change management, training, and adoption be handled post-launch?
    - What risks or assumptions in the current documents concern you the most?
    """

    return fallback_brief