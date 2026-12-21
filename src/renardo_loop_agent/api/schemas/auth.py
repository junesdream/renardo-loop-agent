"""Schemas of the auth endpoints (step 1.4).

The password is never validated or trimmed here: core/auth.py owns the rules (name 3-32 chars,
password 8-1024 chars) so the messages stay the same as in the Streamlit login.
"""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict


class RegisterIn(BaseModel):
    model_config = ConfigDict(json_schema_extra={"examples": [{"username": "alice", "password": "correct-horse-battery"}]})

    username: str
    password: str


class LoginIn(BaseModel):
    model_config = ConfigDict(json_schema_extra={"examples": [{"username": "alice", "password": "correct-horse-battery"}]})

    username: str
    password: str


class UserOut(BaseModel):
    user_id: str
