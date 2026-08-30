"""FastAPI application."""

from contextlib import asynccontextmanager

from fastapi import FastAPI

from config import settings
from llm.openai_client import get_client
from vectorstore.chroma_store import get_collection
from routes.chat import router as chat_router      # with the other imports
from routes.metrics import router as metrics_router



@asynccontextmanager
async def lifespan(app: FastAPI):
    # --- startup: runs once, before the first request ---
    app.state.collection = get_collection(
        settings.CHROMA_PATH, settings.COLLECTION_NAME
    )
    app.state.llm_client = get_client()
    print("Startup complete: collection and model client ready")

    yield  # the application serves requests here

    # --- shutdown: runs once, when the server stops ---
    print("Shutting down")


app = FastAPI(
    title="AI-Powered Investor Intelligence Platform",
    lifespan=lifespan,
)

app.include_router(chat_router, prefix="/api", tags=["Chat"])  
app.include_router(metrics_router, prefix="/api", tags=["Metrics"])  # Include the metrics router


@app.get("/health")
def health():
    return {"status": "healthy"}

