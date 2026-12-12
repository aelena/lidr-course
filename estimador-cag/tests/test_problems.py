"""Every error response is a Problem Details object (RFC 9457)."""

import pytest
from fastapi.testclient import TestClient

from app.main import app
from app.routers import estimations
from tests.conftest import BODY

URL = "/api/v1/estimate"
PROBLEM_JSON = "application/problem+json"


def test_a_validation_error_lists_each_invalid_field_with_a_pointer(client):
    response = client.post(
        URL,
        json={**BODY, "description": "Muy corta", "output_format": "json"},
    )

    assert response.status_code == 422
    assert response.headers["content-type"] == PROBLEM_JSON
    body = response.json()
    assert body["type"] == "urn:estimador-cag:problem:validation-error"
    assert body["title"] == "The request is not valid"
    assert body["status"] == 422
    assert body["detail"] == "2 field(s) failed validation."
    assert body["instance"] == URL
    assert [error["pointer"] for error in body["errors"]] == ["/description", "/output_format"]
    assert all(error["detail"] for error in body["errors"])


def test_an_invalid_query_parameter_is_a_validation_problem_too(client):
    response = client.get("/api/v1/context", params={"output_format": "json"})

    assert response.status_code == 422
    assert response.headers["content-type"] == PROBLEM_JSON
    assert response.json()["errors"][0]["pointer"] == "/query/output_format"


def test_a_missing_body_is_a_validation_problem(client):
    response = client.post(URL)

    assert response.status_code == 422
    assert response.json()["errors"][0]["pointer"] == ""


@pytest.mark.parametrize(
    ("method", "path", "status", "title"),
    [
        ("GET", "/no-such-route", 404, "Not Found"),
        ("GET", URL, 405, "Method Not Allowed"),
    ],
)
def test_framework_errors_are_generic_problems(client, method, path, status, title):
    response = client.request(method, path)

    assert response.status_code == status
    assert response.headers["content-type"] == PROBLEM_JSON
    assert response.json() == {
        "type": "about:blank",
        "title": title,
        "status": status,
        "instance": path,
    }


def test_an_unexpected_error_is_a_500_problem_that_hides_the_cause(monkeypatch):
    async def broken_generate(request, version):
        raise RuntimeError("secret internal detail")

    monkeypatch.setattr(estimations, "generate_estimation", broken_generate)

    with TestClient(app, raise_server_exceptions=False) as client:
        response = client.post(URL, json=BODY)

    assert response.status_code == 500
    assert response.headers["content-type"] == PROBLEM_JSON
    assert response.json() == {
        "type": "about:blank",
        "title": "Internal Server Error",
        "status": 500,
        "detail": "Unexpected error. The cause has been logged.",
        "instance": URL,
    }
    assert "secret" not in response.text


def test_the_openapi_document_declares_the_problem_format(client):
    responses = client.get("/openapi.json").json()["paths"][URL]["post"]["responses"]

    for status in ("422", "429", "502"):
        schema = responses[status]["content"][PROBLEM_JSON]["schema"]
        assert {"type", "title", "status", "detail", "instance"} <= set(schema["properties"])
