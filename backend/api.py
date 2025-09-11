from fastapi import APIRouter, Form, UploadFile, File, HTTPException
from typing import List, Annotated
# Import our new generator function
from core.briefing_generator import generate_intelligence_brief

router = APIRouter()

@router.post("/generate-brief")
async def generate_brief_endpoint(
    client_name: Annotated[str, Form()],
    industry: Annotated[str, Form()],
    ba_input: Annotated[str, Form()],
    presales_doc: Annotated[UploadFile, File()],
    additional_docs: Annotated[List[UploadFile], File()] = [],
    additional_explanations: Annotated[List[str], Form()] = []
):
    try:
        # Read the content of the main presales doc
        presales_content = await presales_doc.read()

        # --- THIS IS THE CORRECTED LOGIC ---
        # Combine additional docs with their explanations safely
        processed_additional_docs = []
        for i, doc_file in enumerate(additional_docs):
            # Default to an empty string for the explanation
            explanation = ""
            # Safely get the explanation if it exists for the current index
            if additional_explanations and i < len(additional_explanations):
                explanation = additional_explanations[i]
            
            processed_additional_docs.append({
                "file": doc_file,
                "explanation": explanation
            })
        # --- END OF CORRECTION ---

        # Call the core AI logic
        brief = await generate_intelligence_brief(
            client_name=client_name,
            industry=industry,
            ba_input=ba_input,
            presales_doc_content=presales_content,
            presales_doc_name=presales_doc.filename,
            additional_docs=processed_additional_docs
        )

        return {
            "status": "success",
            "message": "Intelligence brief generated successfully.",
            "brief": brief
        }

    except Exception as e:
        # This will catch errors and send a proper HTTP error response
        raise HTTPException(status_code=500, detail=f"An error occurred: {e}")