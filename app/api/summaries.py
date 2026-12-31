"""Document summaries: written by Claude when a key is configured, extractive otherwise."""

from uuid import UUID

from fastapi import APIRouter, HTTPException

from app.api.dependencies import SessionsDep, SummarizerDep
from app.models import Document
from app.schemas import Problem, SummaryOut
from app.summaries.extractive import extractive_summary

router = APIRouter(tags=["documents"])


@router.get(
    "/documents/{document_id}/summary",
    response_model=SummaryOut,
    responses={404: {"model": Problem, "description": "No such document"}},
)
def get_summary(document_id: UUID, sessions: SessionsDep, summarizer: SummarizerDep) -> SummaryOut:
    """Summarise a document. The first request can take several seconds when Claude writes the
    summary; it is then stored. Without Claude the summary consists of the document's own key
    sentences, and `source` is `extractive`."""
    with sessions() as session:
        document = session.get(Document, document_id)
    if document is None:
        raise HTTPException(404, "Document not found")

    if document.llm_summary is None and summarizer is not None:
        # Between the sessions: the call can take many seconds.
        summary = summarizer.summarize(document.title, document.content)
        if summary:
            with sessions.begin() as session:
                document = session.get(Document, document_id, with_for_update=True)
                if document is None:  # removed in the meantime
                    raise HTTPException(404, "Document not found")
                # A simultaneous request may have been faster; everyone gets the same summary.
                if document.llm_summary is None:
                    document.llm_summary = summary
                    document.llm_summary_model = summarizer.model

    if document.llm_summary is None:
        # Not stored, so that a later request tries Claude again.
        return SummaryOut(
            document_id=document_id,
            summary=extractive_summary(document.content),
            source="extractive",
            model=None,
        )
    return SummaryOut(
        document_id=document_id,
        summary=document.llm_summary,
        source="llm",
        model=document.llm_summary_model,
    )
