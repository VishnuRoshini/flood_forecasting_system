"""
auth.py — Flask Blueprint for login, signup, logout routes.
"""

from flask import Blueprint, render_template, request, redirect, url_for, session, jsonify
from database import create_user, verify_user

auth_bp = Blueprint("auth", __name__)


def login_required(f):
    """Decorator: redirect to login if not authenticated."""
    from functools import wraps
    @wraps(f)
    def decorated(*args, **kwargs):
        if "user_id" not in session:
            return redirect(url_for("auth.login"))
        return f(*args, **kwargs)
    return decorated


@auth_bp.route("/login", methods=["GET", "POST"])
def login():
    if "user_id" in session:
        return redirect(url_for("index"))

    error = None
    if request.method == "POST":
        email    = request.form.get("email", "").strip()
        password = request.form.get("password", "")

        if not email or not password:
            error = "Please fill in all fields."
        else:
            result = verify_user(email, password)
            if result.get("ok"):
                session.permanent = True
                session["user_id"]    = result["id"]
                session["user_name"]  = result["name"]
                session["user_email"] = result["email"]
                return redirect(url_for("index"))
            else:
                error = result.get("error", "Login failed.")

    return render_template("login.html", error=error)


@auth_bp.route("/signup", methods=["GET", "POST"])
def signup():
    if "user_id" in session:
        return redirect(url_for("index"))

    error   = None
    success = None

    if request.method == "POST":
        name     = request.form.get("name", "").strip()
        email    = request.form.get("email", "").strip()
        password = request.form.get("password", "")
        confirm  = request.form.get("confirm", "")

        if not all([name, email, password, confirm]):
            error = "Please fill in all fields."
        elif len(password) < 8:
            error = "Password must be at least 8 characters."
        elif password != confirm:
            error = "Passwords do not match."
        else:
            result = create_user(name, email, password)
            if result.get("ok"):
                success = "Account created! You can now log in."
            else:
                error = result.get("error", "Signup failed.")

    return render_template("signup.html", error=error, success=success)


@auth_bp.route("/logout")
def logout():
    session.clear()
    return redirect(url_for("auth.login"))
