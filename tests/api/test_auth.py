"""Auth endpoints (step 1.4): register, login, /me, logout, the login rate limit."""

from __future__ import annotations

from pathlib import Path

import pytest
from api_helpers import PASSWORD, assert_error, login, register
from fastapi.testclient import TestClient

from renardo_loop_agent.api import auth as jwt_auth
from renardo_loop_agent.api.app import create_app
from renardo_loop_agent.core import auth as core_auth

ME = "/api/v1/auth/me"
LOGOUT = "/api/v1/auth/logout"


def set_cookie_header(response) -> str:  # type: ignore[no-untyped-def]
    return response.headers["set-cookie"].lower()


class FakeClock:
    def __init__(self) -> None:
        self.now = 1000.0

    def __call__(self) -> float:
        return self.now


# ---------------------------------------------------------------- register


def test_register_creates_user_and_logs_in(client: TestClient, memory_db: Path) -> None:
    response = register(client)
    assert response.status_code == 201
    assert response.json() == {"user_id": "alice"}
    assert jwt_auth.decode_token(client.cookies[jwt_auth.COOKIE_NAME]) == "alice"
    assert core_auth.verify("alice", PASSWORD) == "alice"
    assert memory_db.exists()  # The per-test tmp DB, never data/memory/
    assert client.get(ME).json() == {"user_id": "alice"}


def test_register_cookie_attributes(client: TestClient) -> None:
    header = set_cookie_header(register(client))
    assert header.startswith(f"{jwt_auth.COOKIE_NAME}=")
    assert "httponly" in header
    assert "samesite=lax" in header
    assert "path=/" in header
    assert "max-age=604800" in header  # 7 days
    assert "secure" not in header


def test_cookie_secure_is_configurable(client: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(jwt_auth.COOKIE_SECURE_ENV, "true")
    assert "secure" in set_cookie_header(register(client)).replace("samesite", "")


def test_register_normalizes_the_name(client: TestClient) -> None:
    assert register(client, "  Alice ").json() == {"user_id": "alice"}


def test_register_taken_name(client: TestClient) -> None:
    register(client)
    other = TestClient(create_app())
    assert_error(register(other, "Alice"), 409, "username_taken")
    assert jwt_auth.COOKIE_NAME not in other.cookies


def test_register_invalid_name_and_short_password(client: TestClient) -> None:
    error = assert_error(register(client, "a!"), 422, "validation_error")
    assert error["details"] == {"field": "username"}
    error = assert_error(register(client, "alice", "short"), 422, "validation_error")
    assert error["details"] == {"field": "password"}
    assert jwt_auth.COOKIE_NAME not in client.cookies


def test_register_missing_field_is_a_validation_error(client: TestClient) -> None:
    response = client.post("/api/v1/auth/register", json={"username": "alice"})
    error = assert_error(response, 422, "validation_error")
    assert error["details"]["fields"][0]["loc"] == ["body", "password"]
    assert "input" not in response.text  # Request values (passwords) are never echoed


# ---------------------------------------------------------------- login


def test_login_sets_cookie(client: TestClient) -> None:
    register(client)
    fresh = TestClient(create_app())
    response = login(fresh, "ALICE")
    assert response.status_code == 200
    assert response.json() == {"user_id": "alice"}
    header = set_cookie_header(response)
    assert "httponly" in header and "samesite=lax" in header
    assert fresh.get(ME).json() == {"user_id": "alice"}


def test_login_wrong_password_and_unknown_user_look_the_same(client: TestClient) -> None:
    register(client)
    fresh = TestClient(create_app())
    wrong = assert_error(login(fresh, "alice", "wrong-password"), 401, "invalid_credentials")
    unknown = assert_error(login(fresh, "nobody", PASSWORD), 401, "invalid_credentials")
    assert wrong == unknown
    assert jwt_auth.COOKIE_NAME not in fresh.cookies


# ---------------------------------------------------------------- /me


def test_me_without_cookie(client: TestClient) -> None:
    assert_error(client.get(ME), 401, "not_authenticated")


def test_me_with_garbage_cookie(client: TestClient) -> None:
    client.cookies.set(jwt_auth.COOKIE_NAME, "not-a-token")
    assert_error(client.get(ME), 401, "not_authenticated")


def test_me_after_cookie_is_removed(client: TestClient) -> None:
    register(client)
    client.cookies.clear()
    assert_error(client.get(ME), 401, "not_authenticated")


# ---------------------------------------------------------------- rate limit


def fail_logins(client: TestClient, count: int, username: str = "alice") -> None:
    for _ in range(count):
        assert_error(login(client, username, "wrong-password"), 401, "invalid_credentials")


def test_five_failures_then_429(client: TestClient) -> None:
    register(client)
    fresh = TestClient(create_app())
    fail_logins(fresh, 5)
    response = login(fresh, "alice", "wrong-password")
    error = assert_error(response, 429, "login_rate_limited")
    assert int(response.headers["Retry-After"]) == error["details"]["retry_after"] > 0
    # Even the right password is refused while the name is blocked
    assert_error(login(fresh, "alice", PASSWORD), 429, "login_rate_limited")
    assert_error(login(fresh, "  ALICE "), 429, "login_rate_limited")  # Same normalized name
    assert jwt_auth.COOKIE_NAME not in fresh.cookies


def test_limit_is_per_username(client: TestClient) -> None:
    register(client, "alice")
    register(client, "bobby")
    fresh = TestClient(create_app())
    fail_logins(fresh, 5, "alice")
    assert_error(login(fresh, "alice"), 429, "login_rate_limited")
    assert login(fresh, "bobby").status_code == 200


def test_unknown_names_are_limited_too(client: TestClient) -> None:
    fail_logins(client, 5, "ghost")
    assert_error(login(client, "ghost"), 429, "login_rate_limited")


def test_limit_ends_after_five_minutes(client: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:
    clock = FakeClock()
    monkeypatch.setattr(jwt_auth, "login_limiter", jwt_auth.LoginLimiter(clock=clock))
    register(client)
    fresh = TestClient(create_app())
    fail_logins(fresh, 5)
    assert_error(login(fresh), 429, "login_rate_limited")
    clock.now += jwt_auth.FAILURE_WINDOW_S - 1
    assert_error(login(fresh), 429, "login_rate_limited")
    clock.now += 2
    assert login(fresh).status_code == 200


def test_successful_login_clears_the_failures(client: TestClient) -> None:
    register(client)
    fresh = TestClient(create_app())
    fail_logins(fresh, 4)
    assert login(fresh).status_code == 200
    fail_logins(fresh, 4)  # Counted from zero again: still no 429
    assert login(fresh).status_code == 200


# ---------------------------------------------------------------- logout


def test_logout_clears_the_cookie(client: TestClient) -> None:
    register(client)
    assert client.get(ME).status_code == 200
    response = client.post(LOGOUT)
    assert response.status_code == 204
    assert response.content == b""
    header = set_cookie_header(response)
    assert header.startswith(f"{jwt_auth.COOKIE_NAME}=")
    assert "max-age=0" in header
    assert "path=/" in header
    assert jwt_auth.COOKIE_NAME not in client.cookies
    assert_error(client.get(ME), 401, "not_authenticated")


def test_logout_without_cookie(client: TestClient) -> None:
    assert client.post(LOGOUT).status_code == 204


# ---------------------------------------------------------------- startup


def test_app_does_not_start_without_jwt_secret(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(jwt_auth.JWT_SECRET_ENV)
    with pytest.raises(jwt_auth.ApiConfigError, match="JWT_SECRET"):
        create_app()
