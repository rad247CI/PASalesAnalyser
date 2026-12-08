"""Login, sessions, CSRF protection and the first admin account."""
import hmac
import os
import secrets
from datetime import timedelta
from functools import wraps

from flask import abort, current_app, g, redirect, request, session, url_for
from sqlalchemy import and_, func, select
from werkzeug.security import check_password_hash, generate_password_hash

from .db import login_attempts, users, utcnow

MAX_FAILED = 5
LOCKOUT = timedelta(minutes=15)
MIN_PASSWORD = 10


def hash_password(password):
    return generate_password_hash(password)


def password_problem(password):
    if len(password or "") < MIN_PASSWORD:
        return f"Passwords must be at least {MIN_PASSWORD} characters."
    return None


def bootstrap_admin(engine):
    """Create the first admin from ADMIN_EMAIL and ADMIN_PASSWORD if there are no users yet."""
    email = os.environ.get("ADMIN_EMAIL", "").strip().lower()
    password = os.environ.get("ADMIN_PASSWORD", "")
    with engine.begin() as conn:
        if conn.execute(select(func.count()).select_from(users)).scalar():
            return
        if email and password:
            conn.execute(users.insert().values(email=email, password_hash=hash_password(password)))


def client_ip():
    forwarded = request.headers.get("X-Forwarded-For", "")
    return (forwarded.split(",")[0].strip() if forwarded else request.remote_addr) or "unknown"


def locked_out(engine, ip):
    since = utcnow() - LOCKOUT
    with engine.connect() as conn:
        fails = conn.execute(select(func.count()).select_from(login_attempts).where(and_(
            login_attempts.c.ip == ip, login_attempts.c.success == 0, login_attempts.c.at >= since))).scalar()
    return fails >= MAX_FAILED


def attempt_login(engine, email, password, ip):
    """Return the user row on success, else None. Records every attempt."""
    email = (email or "").strip().lower()
    with engine.begin() as conn:
        user = conn.execute(select(users).where(users.c.email == email)).mappings().first()
        ok = bool(user) and check_password_hash(user["password_hash"], password or "")
        conn.execute(login_attempts.insert().values(ip=ip, success=1 if ok else 0))
        if ok:
            conn.execute(users.update().where(users.c.id == user["id"]).values(last_login=utcnow()))
    return user if ok else None


def login_required(view):
    @wraps(view)
    def wrapped(*args, **kwargs):
        if not g.get("user"):
            return redirect(url_for("main.login", next=request.full_path))
        return view(*args, **kwargs)
    return wrapped


def csrf_token():
    if "csrf" not in session:
        session["csrf"] = secrets.token_urlsafe(32)
    return session["csrf"]


def init_auth(app):
    app.jinja_env.globals["csrf_token"] = csrf_token

    @app.before_request
    def load_user_and_check_csrf():
        g.user = None
        uid = session.get("user_id")
        if uid:
            with current_app.engine.connect() as conn:
                g.user = conn.execute(select(users.c.id, users.c.email).where(users.c.id == uid)).mappings().first()
            if not g.user:
                session.clear()
        if request.method == "POST":
            sent = request.form.get("csrf_token") or request.headers.get("X-CSRF-Token", "")
            if not session.get("csrf") or not hmac.compare_digest(sent, session["csrf"]):
                abort(400, "Your session expired. Go back, refresh the page and try again.")
