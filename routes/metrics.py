"""The /metrics endpoint."""

from fastapi import APIRouter

from config import settings
from database.metrics_db import get_all_metrics, get_connection

router = APIRouter()


@router.get("/metrics")
def metrics():
    conn = get_connection(settings.DB_PATH)
    try:
        return get_all_metrics(conn)
    finally:
        conn.close()
