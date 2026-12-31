"""Search quality with the real embedding model, including both examples from the brief.

The first run downloads the model (about 90 MB).
"""

from copy import copy

import psycopg
import pytest
from fastapi.testclient import TestClient

from app.config import Settings
from app.embeddings.embedder import embed_document
from app.main import create_app

from .conftest import DATABASE_URL

pytestmark = pytest.mark.relevance

DOCUMENTS = {
    "utility bill": "City Power & Light. Utility bill for the service period 1 March to 31 March. "
    "Account holder John Doe, 14 Harbour Street, Bristol. Total amount due 84.20 GBP.",
    "lease": "This residential lease is made between the landlord and the tenant for the flat at "
    "7 Rose Lane. The monthly rent is 1,450 GBP. The term is twelve months.",
    "passport": "Passport. Surname DOE. Given names JOHN. Nationality British Citizen. "
    "Date of birth 12 May 1975. Date of expiry 3 June 2031.",
    "driving licence": "Driving licence issued by the DVLA. Categories B and BE. Valid until 2032.",
    "payslip": "Employer: Acme Engineering Ltd. Gross salary 6,200 GBP. Income tax 1,240 GBP. "
    "National insurance 410 GBP. Net pay 4,550 GBP.",
    "W-8BEN": "Certificate of foreign status of beneficial owner for United States tax "
    "withholding. Claim of tax treaty benefits. Form W-8BEN.",
    "portfolio review": "The portfolio returned 3.4 percent this quarter. Equities outperformed "
    "while bonds lagged. We recommend rebalancing toward a 60/40 allocation.",
    "will": "I revoke all former wills. I appoint my sister as executor. I leave my house to my "
    "children in equal shares.",
    "life insurance": "Term life insurance policy. Sum assured 500,000 GBP. The beneficiary is "
    "the spouse of the policyholder. Premiums are paid monthly.",
    "mortgage": "We are pleased to offer you a mortgage of 320,000 GBP secured on the property, "
    "at a fixed rate of 4.1 percent for five years.",
    "pension": "Your workplace pension is projected to pay 28,000 GBP a year from age 67. "
    "Employer contributions are 6 percent.",
}
TITLES = {
    "utility bill": "Electricity statement March",
    "lease": "Tenancy agreement",
    "passport": "Passport scan",
    "driving licence": "Driver's licence copy",
    "payslip": "Payslip October",
    "W-8BEN": "W-8BEN",
    "portfolio review": "Quarterly portfolio review",
    "will": "Last will and testament",
    "life insurance": "Life cover policy",
    "mortgage": "Home loan offer",
    "pension": "Retirement plan summary",
}


@pytest.fixture(scope="module")
def api(database):
    """The API with the real model, on an empty database."""
    settings = Settings(_env_file=None, database_url=DATABASE_URL)
    with TestClient(create_app(settings)) as api:
        with psycopg.connect(database) as connection:
            connection.execute("TRUNCATE clients CASCADE")
        yield api


@pytest.fixture(scope="module")
def find(api):
    """Search a fixed set of documents and return the names of what was found."""
    john = {"first_name": "John", "last_name": "Doe", "email": "john.doe@neviswealth.com"}
    client_id = api.post("/clients", json=john).json()["id"]
    names = {title: name for name, title in TITLES.items()}
    for name, content in DOCUMENTS.items():
        body = {"title": TITLES[name], "content": content}
        assert api.post(f"/clients/{client_id}/documents", json=body).status_code == 201

    def find(q: str) -> list[str]:
        hits = api.get("/search", params={"q": q}).json()
        return [
            names[hit["document"]["title"]] if hit["type"] == "document" else "John Doe"
            for hit in hits
        ]

    return find


def test_brief_example_client(find):
    assert find("NevisWealth") == ["John Doe"]


def test_brief_example_document(find):
    assert set(find("address proof")) == {"utility bill", "lease"}


@pytest.mark.parametrize(
    ("query", "expected"),
    [
        ("proof of residence", {"utility bill", "lease"}),
        ("photo ID", {"passport", "driving licence"}),
        ("proof of income", {"payslip"}),
        ("estate planning", {"will"}),
        ("rental contract", {"lease"}),
        ("asset allocation", {"portfolio review"}),
        ("house loan", {"mortgage"}),
        ("death benefit", {"life insurance"}),
        ("retirement savings", {"pension"}),
        ("electricity bill", {"utility bill"}),
        ("W-8BEN", {"W-8BEN"}),
    ],
)
def test_expected_documents_come_first(find, query, expected):
    results = find(query)
    assert set(results[: len(expected)]) == expected, results


@pytest.mark.parametrize(
    "query",
    [
        "chocolate cake recipe",
        "football match results",
        "weather in Tokyo",
        "guitar lessons",
        "quantum physics",
        "car repair invoice",
        "used car for sale",
        "asdfghjkl",
        "maria.lopez@example.org",
    ],
)
def test_unrelated_queries_find_nothing(find, query):
    assert find(query) == []


@pytest.mark.parametrize(
    "query", ["residency proof", "evidence of address", "address verification"]
)
def test_concepts_are_recognised_in_other_words(find, query):
    assert set(find(query)[:2]) == {"utility bill", "lease"}


def test_model_never_receives_more_than_it_can_read(api):
    embedder = api.app.state.embedder
    seen = []

    class Recorder:
        split = staticmethod(embedder.split)

        def embed(self, texts):
            seen.extend(texts)
            return embedder.embed(texts)

    content = "Account GB29NWBK60161331926819, balance 1,204,998.17; ref 0x9f3a/77-B. " * 100
    embed_document(Recorder(), "Ref. 0123456789 " * 18, content)
    tokenizer = copy(embedder._model.model.tokenizer)
    tokenizer.no_truncation()
    assert len(seen) > 10
    assert max(len(tokenizer.encode(text).ids) for text in seen) <= 256


# The remaining tests add documents of their own, so they come after the tests of the fixed set.
def test_brief_example_does_not_depend_on_the_title(api):
    maria = {"first_name": "Maria", "last_name": "Lopez", "email": "maria@example.com"}
    client_id = api.post("/clients", json=maria).json()["id"]
    body = {"title": "Scan 7", "content": DOCUMENTS["utility bill"]}
    document = api.post(f"/clients/{client_id}/documents", json=body).json()
    hits = api.get("/search", params={"q": "address proof", "client_id": client_id}).json()
    assert [hit["document"]["id"] for hit in hits] == [document["id"]]


def test_direct_answer_is_found_next_to_concept_examples(api):
    ann = {"first_name": "Ann", "last_name": "Smith", "email": "ann@example.com"}
    client_id = api.post("/clients", json=ann).json()["id"]
    letter = {
        "title": "Address verification letter",
        "content": "We confirm that the person named above lives at the address on our records.",
    }
    bill = {"title": "Electricity", "content": "Utility bill for 14 Harbour Street."}
    for body in (letter, bill):
        api.post(f"/clients/{client_id}/documents", json=body)
    hits = api.get("/search", params={"q": "address proof", "client_id": client_id}).json()
    assert {hit["document"]["title"] for hit in hits} == {letter["title"], bill["title"]}


def test_loosely_related_document_is_not_an_example_of_a_concept(api):
    eve = {"first_name": "Eve", "last_name": "Adams", "email": "eve@example.com"}
    client_id = api.post("/clients", json=eve).json()["id"]
    body = {"title": "Scan 8", "content": DOCUMENTS["mortgage"]}
    assert api.post(f"/clients/{client_id}/documents", json=body).status_code == 201
    params = {"q": "address proof", "client_id": client_id, "type": "document"}
    assert api.get("/search", params=params).json() == []
