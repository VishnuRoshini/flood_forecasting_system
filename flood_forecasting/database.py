"""
database.py — Simple SQLite user store (no extra ORM needed).
Uses werkzeug's built-in password hashing (already installed).
"""

import sqlite3
from pathlib import Path
from werkzeug.security import generate_password_hash, check_password_hash

DB_PATH = Path(__file__).resolve().parent / "data" / "users.db"
DB_PATH.parent.mkdir(parents=True, exist_ok=True)


def _conn():
    con = sqlite3.connect(str(DB_PATH))
    con.row_factory = sqlite3.Row
    return con


def init_db():
    """Create users table if it doesn't exist."""
    with _conn() as con:
        con.execute("""
            CREATE TABLE IF NOT EXISTS users (
                id       INTEGER PRIMARY KEY AUTOINCREMENT,
                name     TEXT    NOT NULL,
                email    TEXT    NOT NULL UNIQUE,
                password TEXT    NOT NULL,
                created  DATETIME DEFAULT CURRENT_TIMESTAMP
            )
        """)
        con.commit()


def create_user(name: str, email: str, password: str) -> dict:
    """Returns {'ok': True} or {'error': '...'}"""
    hashed = generate_password_hash(password)
    try:
        with _conn() as con:
            con.execute(
                "INSERT INTO users (name, email, password) VALUES (?, ?, ?)",
                (name.strip(), email.strip().lower(), hashed)
            )
            con.commit()
        return {"ok": True}
    except sqlite3.IntegrityError:
        return {"error": "An account with this email already exists."}
    except Exception as e:
        return {"error": str(e)}


def get_user_by_email(email: str):
    """Returns a Row or None."""
    with _conn() as con:
        row = con.execute(
            "SELECT * FROM users WHERE email = ?", (email.strip().lower(),)
        ).fetchone()
    return row


def verify_user(email: str, password: str) -> dict:
    """Returns {'ok': True, 'name': '...', 'id': ...} or {'error': '...'}"""
    user = get_user_by_email(email)
    if user is None:
        return {"error": "No account found with this email."}
    if not check_password_hash(user["password"], password):
        return {"error": "Incorrect password. Please try again."}
    return {"ok": True, "name": user["name"], "id": user["id"], "email": user["email"]}


# Initialise on import
init_db()
