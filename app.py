"""FastAPI application: serves the dashboard page and the JSON API."""

from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates

from config import settings
from database.metrics_db import get_all_metrics, get_connection
from llm.openai_client import get_client
from routes.chat import router as chat_router
from routes.metrics import router as metrics_router
from routes.upload import router as upload_router
from vectorstore.chroma_store import get_collection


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

# Serve CSS and images from static/ at the URL /static/...
app.mount("/static", StaticFiles(directory="static"), name="static")

# Where the HTML templates live.
templates = Jinja2Templates(directory="templates")

app.include_router(chat_router, prefix="/api", tags=["Chat"])
app.include_router(metrics_router, prefix="/api", tags=["Metrics"])
app.include_router(upload_router, prefix="/api", tags=["Upload"])


@app.get("/")
def dashboard(request: Request):
    """Render the dashboard page with whatever metrics are stored."""
    conn = get_connection(settings.DB_PATH)
    try:
        metrics = get_all_metrics(conn)
    finally:
        conn.close()

    return templates.TemplateResponse(
        request=request,
        name="dashboard.html",
        context={"metrics": metrics},
    )


@app.get("/health")
def health():
    return {"status": "healthy"}
