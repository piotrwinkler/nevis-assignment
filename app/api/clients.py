from uuid import UUID

from fastapi import APIRouter, HTTPException, Response
from sqlalchemy.exc import IntegrityError

from app.api.dependencies import SessionsDep
from app.models import Client
from app.schemas import ClientCreate, ClientOut, Problem

router = APIRouter(prefix="/clients", tags=["clients"])


@router.post(
    "",
    status_code=201,
    response_model=ClientOut,
    responses={409: {"model": Problem, "description": "The email is already in use"}},
)
def create_client(body: ClientCreate, sessions: SessionsDep, response: Response) -> Client:
    client = Client(**body.model_dump())
    try:
        with sessions.begin() as session:
            session.add(client)
    except IntegrityError as error:
        # The unique index decides, so two simultaneous requests cannot both succeed.
        raise HTTPException(409, "A client with this email already exists") from error
    response.headers["Location"] = f"/clients/{client.id}"
    return client


@router.get(
    "/{client_id}",
    response_model=ClientOut,
    responses={404: {"model": Problem, "description": "No such client"}},
)
def get_client(client_id: UUID, sessions: SessionsDep) -> Client:
    with sessions() as session:
        client = session.get(Client, client_id)
    if client is None:
        raise HTTPException(404, "Client not found")
    return client
