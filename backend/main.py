from fastapi import FastAPI
from backend.api import router as v1_router
from backend.meeting_api import router as meeting_router
from backend.scope_api import router as scope_router
from backend.models import create_db_and_tables

# ------------------------
# Initialize DB on startup
# ------------------------
create_db_and_tables()

# ------------------------
# FastAPI App
# ------------------------
app = FastAPI(title="Requirement Agent API")

# Core API routes
app.include_router(v1_router, prefix="/api/v1")

# Meeting-related API routes
app.include_router(meeting_router, prefix="/api/v1/meetings")

# Scope analysis API routes
app.include_router(scope_router, prefix="/api/v1/scopes")

# ------------------------
# Root Endpoint
# ------------------------
@app.get("/")
def read_root():
    return {"message": "Backend is running!"}