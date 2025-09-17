from fastapi import APIRouter, Form, UploadFile, File, HTTPException
from typing import List, Annotated, Optional
import logging
import time
# Import our new generator function
from core.briefing_generator import generate_intelligence_brief

router = APIRouter()

@router.post("/generate-brief")
async def generate_brief_endpoint(
    client_name: Annotated[str, Form()],
    industry: Annotated[str, Form()],
    ba_input: Annotated[str, Form()],
    presales_doc: Annotated[UploadFile, File()],
    additional_docs: Annotated[Optional[List[UploadFile]], File()] = None,
    additional_explanations: Annotated[Optional[List[str]], Form()] = None
):
    try:
        start_request_ts = time.perf_counter()
        logging.info(
            "[API] /generate-brief received | client='%s' industry='%s' presales='%s' additional_docs=%d",
            client_name,
            industry,
            getattr(presales_doc, 'filename', 'unknown'),
            0 if additional_docs is None else len(additional_docs),
        )
        # Read the content of the main presales doc
        presales_content = await presales_doc.read()

        # --- THIS IS THE CORRECTED LOGIC ---
        # Combine additional docs with their explanations safely
        processed_additional_docs = []
        docs_iterable = additional_docs or []
        explanations_list = additional_explanations or []
        for i, doc_file in enumerate(docs_iterable):
            # Default to an empty string for the explanation
            explanation = ""
            # Safely get the explanation if it exists for the current index
            if i < len(explanations_list):
                explanation = explanations_list[i]
            
            processed_additional_docs.append({
                "file": doc_file,
                "explanation": explanation
            })
        # --- END OF CORRECTION ---

        # Call the core AI logic
        core_start_ts = time.perf_counter()
        brief = await generate_intelligence_brief(
            client_name=client_name,
            industry=industry,
            ba_input=ba_input,
            presales_doc_content=presales_content,
            presales_doc_name=presales_doc.filename,
            additional_docs=processed_additional_docs
        )
        core_elapsed = time.perf_counter() - core_start_ts
        total_elapsed = time.perf_counter() - start_request_ts
        logging.info(
            "[API] /generate-brief completed | core_time=%.2fs total_time=%.2fs brief_len=%d",
            core_elapsed,
            total_elapsed,
            0 if brief is None else len(brief),
        )

        return {
            "status": "success",
            "message": "Intelligence brief generated successfully.",
            "brief": brief
        }

    except Exception as e:
        # This will catch errors and send a proper HTTP error response
        logging.exception("[API] /generate-brief failed: %s", e)
        raise HTTPException(status_code=500, detail=f"An error occurred: {e}")