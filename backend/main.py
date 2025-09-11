from fastapi import FastAPI
from backend.api import router as api_router # Import the router

app = FastAPI(title="Requirement Agent API")

# Include the router. All routes defined in api.py will now be part of the app.
app.include_router(api_router, prefix="/api/v1")

@app.get("/")
def read_root():
    return {"message": "Backend is running!"}