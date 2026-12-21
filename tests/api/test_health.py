"""API skeleton (Step 1.3): health endpoint and the single error shape."""

from __future__ import annotations

from fastapi import FastAPI
from fastapi.testclient import TestClient
from pydantic import BaseModel

from renardo_loop_agent.api.app import TITLE, create_app
from renardo_loop_agent.api.errors import ApiError


class Item(BaseModel):
    name: str
    count: int


def make_app() -> FastAPI:
    """A fresh app with routes that fail on purpose."""
    app = create_app()

    @app.get("/api/v1/_busy")
    def busy() -> None:
        raise ApiError(409, "session_busy", "A run is already active on this session.", {"thread_id": "t1"})

    @app.get("/api/v1/_limited")
    def limited() -> None:
        raise ApiError(429, "rate_limited", "Too fast.", {"retry_after": 3}, headers={"Retry-After": "3"})

    @app.post("/api/v1/_item")
    def item(body: Item) -> Item:
        return body

    @app.get("/api/v1/_boom")
    def boom() -> None:
        raise RuntimeError("secret internal detail")

    return app


def assert_error(response, status: int, code: str) -> dict:  # type: ignore[no-untyped-def]
    assert response.status_code == status
    body = response.json()
    assert set(body) == {"error"}
    assert set(body["error"]) == {"code", "message", "details"}
    assert body["error"]["code"] == code
    assert isinstance(body["error"]["message"], str) and body["error"]["message"]
    return body["error"]


def test_health() -> None:
    response = TestClient(create_app()).get("/api/v1/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_app_title() -> None:
    assert create_app().title == TITLE == "Renardo Loop Agent API"


def test_health_only_under_prefix() -> None:
    assert TestClient(create_app()).get("/health").status_code == 404


def test_unknown_path_uses_error_shape() -> None:
    assert_error(TestClient(create_app()).get("/api/v1/nope"), 404, "not_found")


def test_wrong_method_uses_error_shape() -> None:
    response = TestClient(create_app()).post("/api/v1/health")
    assert_error(response, 405, "method_not_allowed")


def test_api_error_shape_and_details() -> None:
    error = assert_error(TestClient(make_app()).get("/api/v1/_busy"), 409, "session_busy")
    assert error["details"] == {"thread_id": "t1"}


def test_api_error_headers() -> None:
    response = TestClient(make_app()).get("/api/v1/_limited")
    error = assert_error(response, 429, "rate_limited")
    assert response.headers["Retry-After"] == "3"
    assert error["details"] == {"retry_after": 3}


def test_validation_error_uses_error_shape() -> None:
    response = TestClient(make_app()).post("/api/v1/_item", json={"name": "x", "count": "many"})
    error = assert_error(response, 422, "validation_error")
    fields = error["details"]["fields"]
    assert fields and fields[0]["loc"] == ["body", "count"]


def test_valid_body_passes() -> None:
    response = TestClient(make_app()).post("/api/v1/_item", json={"name": "x", "count": 2})
    assert response.status_code == 200
    assert response.json() == {"name": "x", "count": 2}


def test_unexpected_error_is_generic_and_not_leaked() -> None:
    client = TestClient(make_app(), raise_server_exceptions=False)
    response = client.get("/api/v1/_boom")
    error = assert_error(response, 500, "internal_error")
    assert "secret" not in response.text
    assert error["message"] == "Internal server error."
