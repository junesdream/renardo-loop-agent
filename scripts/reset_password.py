"""Set a new password for an existing local user: uv run python scripts/reset_password.py

Changes only password_hash, salt and iterations of the chosen row in the users table.
"""

from __future__ import annotations

import getpass
import secrets
import sqlite3
import sys
from contextlib import closing

from renardo_loop_agent.core import auth
from renardo_loop_agent.memory import db


def main() -> None:
    path = db.db_path().resolve()
    if not path.is_file():
        sys.exit(f"No database at {path}")

    # mode=rw: never create a new database file
    with closing(sqlite3.connect(f"{path.as_uri()}?mode=rw", uri=True, timeout=db.BUSY_TIMEOUT_S)) as conn:
        has_table = conn.execute("SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'users'").fetchone()
        names = [row[0] for row in conn.execute("SELECT user_id FROM users ORDER BY user_id")] if has_table else []
        if not names:
            sys.exit(f"No users in {path}")

        print(f"Database: {path}")
        print("Users:")
        for name in names:
            print(f"  {name}")

        name = auth.normalize_username(input("User: "))
        if name not in names:
            sys.exit("Unknown user. Nothing changed.")

        password = getpass.getpass("New password: ")
        if len(password) < auth.PASSWORD_MIN:
            sys.exit(f"{auth.SHORT_PASSWORD} Nothing changed.")
        if len(password) > auth.PASSWORD_MAX:
            sys.exit(f"{auth.LONG_PASSWORD} Nothing changed.")
        if getpass.getpass("Repeat password: ") != password:
            sys.exit("The passwords do not match. Nothing changed.")

        salt = secrets.token_bytes(auth.SALT_BYTES)
        digest = auth.hash_password(password, salt)
        with conn:  # Commits on success, rolls back on error
            conn.execute(
                "UPDATE users SET password_hash = ?, salt = ?, iterations = ? WHERE user_id = ?",
                (digest, salt, auth.PBKDF2_ITERATIONS, name),
            )
    print(f"Password for '{name}' changed.")


if __name__ == "__main__":
    try:
        main()
    except (KeyboardInterrupt, EOFError):
        sys.exit("\nAborted. Nothing changed.")
