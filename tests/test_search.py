import pytest

from app.search.clients import search_words


@pytest.fixture
def find(api):
    def find(q: str, **params) -> list[dict]:
        response = api.get("/search", params={"q": q, **params})
        assert response.status_code == 200, response.text
        return response.json()

    return find


def client_ids(hits):
    return [hit["client"]["id"] for hit in hits if hit["type"] == "client"]


def document_ids(hits):
    return [hit["document"]["id"] for hit in hits if hit["type"] == "document"]


# --- Clients


@pytest.mark.parametrize(
    "query",
    [
        "NevisWealth",
        "neviswealth",
        "Nevis Wealth",
        "“NevisWealth”",
        "john neviswealth",
        "Doe, John",
        "john.doe@neviswealth.com",
        "wealth john",
    ],
)
def test_client_is_found_by_email_and_name(find, add_client, query):
    john = add_client(email="john.doe@neviswealth.com")
    add_client("Maria", "Lopez")
    assert client_ids(find(query)) == [john]


def test_client_is_found_by_description(find, add_client):
    john = add_client(description="Retired sailor")
    [hit] = find("sailor", type="client")
    assert hit["client"]["id"] == john
    assert hit["score"] == 0.5
    assert hit["matched_fields"] == ["description"]


def test_name_match_ranks_above_email_and_description(find, add_client):
    by_description = add_client("Ann", "Smith", description="Referred by Baker")
    by_email = add_client("Bob", "Jones", email="info@baker.example.com")
    by_name = add_client("Carl", "Baker", email="carl@example.com")
    hits = find("baker", type="client")
    assert client_ids(hits) == [by_name, by_email, by_description]
    assert [hit["score"] for hit in hits] == [1.0, 0.8, 0.5]


def test_every_word_must_match(find, add_client):
    add_client()
    assert find("John Smith", type="client") == []


@pytest.mark.parametrize("query", ["%", "_", "\\", "%%%", "J%n", "J_hn", "'; --"])
def test_wildcards_are_ordinary_characters(find, add_client, query):
    add_client()
    assert find(query) == []


def test_non_ascii_names_ignore_case(find, add_client):
    lukasz = add_client("Łukasz", "Żółć", email="l@example.com")
    assert client_ids(find("łukasz ŻÓŁĆ")) == [lukasz]


def test_search_words():
    assert search_words("  Doe,   (John) o'neil@x.com -- ") == ["Doe", "John", "o'neil@x.com"]


# --- Documents (the fake embedder treats texts that share words as similar)


def test_document_is_found_by_exact_code(find, add_client, add_document):
    john = add_client()
    form = add_document(john, "Tax form", "Certificate of foreign status, form W-8BEN.")
    add_document(john, "Lunch", "Notes about a restaurant.")
    [hit] = find("W-8BEN")
    assert hit["document"]["id"] == form
    assert hit["document"]["client_name"] == "John Doe"
    assert "W-8BEN" in hit["snippet"]
    assert "content" not in hit["document"]


def test_word_forms_match(find, add_client, add_document):
    document = add_document(add_client(), "Plan", "She invested in several funds.")
    assert document_ids(find("investing fund")) == [document]


def test_snippet_shows_the_match_inside_a_long_document(find, add_client, add_document):
    filler = "Nothing of interest is written here. " * 300
    add_document(add_client(), "Archive", f"{filler} The zeppelin landed safely. {filler}")
    [hit] = find("zeppelin")
    assert "zeppelin" in hit["snippet"]
    assert len(hit["snippet"]) < 500


def test_long_document_appears_once(find, add_client, add_document):
    document = add_document(add_client(), "Report", "quarterly dividend report " * 1000)
    assert document_ids(find("quarterly dividend report")) == [document]


def test_operators_have_no_special_meaning(find, add_client, add_document):
    add_document(add_client(), "Lunch", "Notes about a restaurant.")
    assert find("-invoice") == []


def test_email_query_does_not_return_unrelated_documents(find, add_client, add_document):
    john = add_client()
    add_document(john, "Passport", "john doe example com passport")
    assert document_ids(find("john.doe@example.com")) == []


def test_exact_code_shown_when_only_part_of_the_query_is_in_the_content(
    find, add_client, add_document
):
    filler = "nothing of interest is written here " * 20
    add_document(add_client(), "Passport scan", f"{filler} Margaret Holloway {filler}")
    [hit] = find("passport holloway")
    assert "Holloway" in hit["snippet"]


def test_snippet_shows_the_words_together_not_the_first_of_them(find, add_client, add_document):
    filler = "Nothing of interest is written here. " * 40
    content = f"The bill of sale is attached. {filler} Your utility bill for March is 84 GBP."
    add_document(add_client(), "Letter", content)
    [hit] = find("utility bill")
    assert "utility bill" in hit["snippet"]


def test_snippet_of_unbroken_text_is_not_empty(find, add_client, add_document):
    add_document(add_client(), "Barcode", "x" * 5000)
    [hit] = find("barcode")
    assert hit["snippet"]


def test_full_text_match_in_title_ranks_above_content(find, add_client, add_document):
    # The "@" switches semantic ranking off, so only the full-text order is visible.
    john = add_client("Zed", "Zed")
    for _ in range(3):  # repeated, so that a random order would hardly pass
        add_document(john, "Letter", "Please write to ana@example.com about the invoice")
        add_document(john, "Invoice for ana@example.com", "Please see attached")
    hits = find("invoice ana@example.com")
    titles = [hit["document"]["title"] for hit in hits]
    assert titles == ["Invoice for ana@example.com"] * 3 + ["Letter"] * 3


def test_closer_meaning_ranks_higher(find, add_client, add_document):
    # No document contains every word, so only the semantic order is visible.
    john = add_client()
    weak = add_document(john, "Garden", "violet")
    strong = add_document(john, "Garden", "violet orange turquoise")
    middle = add_document(john, "Garden", "violet orange fences")
    assert document_ids(find("violet orange turquoise magenta")) == [strong, middle, weak]


def test_snippet_is_the_closest_part_of_a_long_document(find, add_client, add_document):
    # The first part would qualify too, but resembles the query less.
    add_document(add_client(), "Garden", "violet " * 200 + "violet orange " * 150)
    [hit] = find("violet orange turquoise")
    assert "violet orange" in hit["snippet"]


# --- Combined


def test_clients_come_before_documents_and_limit_applies_to_each(find, add_client, add_document):
    for i in range(3):
        client = add_client(f"Baker{i}", "Smith")
        add_document(client, "Bakery", f"baker lease number {i}")
    hits = find("baker", limit=2)
    assert [hit["type"] for hit in hits] == ["client", "client", "document", "document"]


def test_type_filter(find, add_client, add_document):
    add_document(add_client("Baker"), "Bakery", "baker lease")
    assert {hit["type"] for hit in find("baker")} == {"client", "document"}
    assert {hit["type"] for hit in find("baker", type="client")} == {"client"}
    assert {hit["type"] for hit in find("baker", type="document")} == {"document"}


def test_client_filter(find, add_client, add_document):
    john, maria = add_client(), add_client("Maria", "Lopez")
    johns = add_document(john, "Bill", "electricity bill")
    marias = add_document(maria, "Bill", "electricity bill")
    assert set(document_ids(find("electricity bill"))) == {johns, marias}
    assert document_ids(find("electricity bill", client_id=maria)) == [marias]
    assert find("John", client_id=maria) == []


def test_no_match_is_an_empty_list(find, add_client):
    add_client()
    assert find("zebra") == []


@pytest.mark.parametrize(
    "params",
    [
        {},
        {"q": ""},
        {"q": "   "},
        {"q": "a\x00b"},
        {"q": "x" * 501},
        {"q": "a", "limit": 0},
        {"q": "a", "limit": 51},
        {"q": "a", "type": "other"},
        {"q": "a", "client_id": "1"},
    ],
)
def test_invalid_search(api, params):
    assert api.get("/search", params=params).status_code == 422
