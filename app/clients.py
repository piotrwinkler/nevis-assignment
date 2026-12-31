from uuid import UUID

from fastapi import APIRouter, HTTPException, Response
from sqlalchemy.exc import IntegrityError

from app.dependencies import SessionDep
from app.models import Client
from app.schemas import ClientCreate, ClientOut, Problem

router = APIRouter(prefix="/clients", tags=["clients"])


@router.post(
    "",
    status_code=201,
    response_model=ClientOut,
    responses={409: {"model": Problem, "description": "The email is already in use"}},
)
def create_client(body: ClientCreate, session: SessionDep, response: Response) -> Client:
    client = Client(**body.model_dump())
    session.add(client)
    try:
        # The unique index decides, so two simultaneous requests cannot both succeed.
        session.commit()
    except IntegrityError as error:
        raise HTTPException(409, "A client with this email already exists") from error
    response.headers["Location"] = f"/clients/{client.id}"
    return client


@router.get(
    "/{client_id}",
    response_model=ClientOut,
    responses={404: {"model": Problem, "description": "No such client"}},
)
def get_client(client_id: UUID, session: SessionDep) -> Client:
    client = session.get(Client, client_id)
    if client is None:
        raise HTTPException(404, "Client not found")
    return client
