from fastapi import APIRouter
from sqlalchemy import text

from app.api.dependencies import SessionsDep

router = APIRouter(tags=["operations"])


@router.get("/health")
def health(sessions: SessionsDep) -> dict[str, str]:
    with sessions() as session:
        session.execute(text("SELECT 1"))
    return {"status": "ok"}
