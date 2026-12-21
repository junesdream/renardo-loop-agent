"""api/auth.py on its own: JWT helpers and the login limiter."""

from __future__ import annotations

import warnings
from datetime import UTC, datetime, timedelta

import jwt
import pytest

from renardo_loop_agent.api import auth as jwt_auth
from renardo_loop_agent.api.auth import LoginLimiter


def secret() -> str:
    """The test secret (tests/api/conftest.py sets it)."""
    return jwt_auth.require_jwt_secret()


class Clock:
    def __init__(self) -> None:
        self.now = 0.0

    def __call__(self) -> float:
        return self.now


def claims(token: str) -> dict:  # type: ignore[type-arg]
    return jwt.decode(token, secret(), algorithms=["HS256"])


# ---------------------------------------------------------------- JWT


def test_token_roundtrip_and_seven_day_lifetime() -> None:
    token = jwt_auth.create_token("alice")
    assert jwt_auth.decode_token(token) == "alice"
    data = claims(token)
    assert data["sub"] == "alice"
    assert data["exp"] - data["iat"] == 7 * 24 * 3600


def test_expired_token_is_rejected() -> None:
    token = jwt_auth.create_token("alice", now=datetime.now(UTC) - timedelta(days=7, minutes=1))
    assert jwt_auth.decode_token(token) is None
    fresh = jwt_auth.create_token("alice", now=datetime.now(UTC) - timedelta(days=6, hours=23))
    assert jwt_auth.decode_token(fresh) == "alice"


def test_token_with_another_secret_is_rejected() -> None:
    now = datetime.now(UTC)
    forged = jwt.encode({"sub": "alice", "iat": now, "exp": now + timedelta(days=1)}, "x" * 40, algorithm="HS256")
    assert jwt_auth.decode_token(forged) is None


def test_tampered_token_is_rejected() -> None:
    header, payload, signature = jwt_auth.create_token("alice").split(".")
    assert jwt_auth.decode_token(f"{header}.{payload}.{signature[:-2]}AA") is None


def test_unsigned_and_other_algorithm_tokens_are_rejected() -> None:
    now = datetime.now(UTC)
    data = {"sub": "alice", "iat": now, "exp": now + timedelta(days=1)}
    assert jwt_auth.decode_token(jwt.encode(data, None, algorithm="none")) is None
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # PyJWT warns that the test secret is short for HS512
        other_algorithm = jwt.encode(data, secret(), algorithm="HS512")
    assert jwt_auth.decode_token(other_algorithm) is None


def test_token_without_required_claims_or_with_bad_subject_is_rejected() -> None:
    now = datetime.now(UTC)
    exp = now + timedelta(days=1)
    for data in ({"iat": now, "exp": exp}, {"sub": "alice", "iat": now}, {"sub": "alice", "exp": exp},
                 {"sub": "Not A User!", "iat": now, "exp": exp}, {"sub": 7, "iat": now, "exp": exp}):
        assert jwt_auth.decode_token(jwt.encode(data, secret(), algorithm="HS256")) is None


def test_create_token_refuses_an_invalid_user_id() -> None:
    with pytest.raises(ValueError):
        jwt_auth.create_token("Not A User!")


@pytest.mark.parametrize("value", ["", "   ", "too-short"])
def test_secret_must_be_set_and_long_enough(monkeypatch: pytest.MonkeyPatch, value: str) -> None:
    monkeypatch.setenv(jwt_auth.JWT_SECRET_ENV, value)
    with pytest.raises(jwt_auth.ApiConfigError, match="token_urlsafe"):
        jwt_auth.require_jwt_secret()


@pytest.mark.parametrize(("value", "expected"), [("true", True), ("1", True), ("false", False), ("", False)])
def test_cookie_secure_setting(monkeypatch: pytest.MonkeyPatch, value: str, expected: bool) -> None:
    monkeypatch.setenv(jwt_auth.COOKIE_SECURE_ENV, value)
    assert jwt_auth.cookie_secure() is expected


# ---------------------------------------------------------------- limiter


def test_limiter_blocks_after_max_failures_and_counts_down() -> None:
    clock = Clock()
    limiter = LoginLimiter(clock=clock)
    for _ in range(4):
        limiter.record_failure("alice")
    assert limiter.retry_after("alice") is None
    limiter.record_failure("alice")
    assert limiter.retry_after("alice") == 301  # Rounded up: the oldest failure leaves after 300 s
    clock.now += 100
    assert limiter.retry_after("alice") == 201
    clock.now += 200.5
    assert limiter.retry_after("alice") is None


def test_limiter_window_slides() -> None:
    clock = Clock()
    limiter = LoginLimiter(clock=clock)
    for _ in range(3):
        limiter.record_failure("alice")
    clock.now += 200
    for _ in range(2):
        limiter.record_failure("alice")
    assert limiter.retry_after("alice") is not None
    clock.now += 101  # The first three are out of the window; two are left
    assert limiter.retry_after("alice") is None


def test_limiter_reset_and_normalized_names() -> None:
    limiter = LoginLimiter()
    for _ in range(5):
        limiter.record_failure(" Alice ")
    assert limiter.retry_after("alice") is not None
    limiter.reset("ALICE")
    assert limiter.retry_after("alice") is None


def test_limiter_memory_is_bounded() -> None:
    clock = Clock()
    limiter = LoginLimiter(clock=clock, max_names=3)
    for name in ("aaa", "bbb", "ccc"):
        limiter.record_failure(name)
        clock.now += 1
    limiter.record_failure("ddd")  # Full of active names: the one with the oldest failure goes
    assert len(limiter._failures) == 3 and "aaa" not in limiter._failures
    clock.now += jwt_auth.FAILURE_WINDOW_S + 1
    limiter.record_failure("eee")  # Everything else expired
    assert list(limiter._failures) == ["eee"]


def test_limiter_long_names_share_a_bounded_key() -> None:
    limiter = LoginLimiter()
    limiter.record_failure("x" * 10_000)
    assert all(len(key) <= jwt_auth.NAME_KEY_CHARS for key in limiter._failures)
