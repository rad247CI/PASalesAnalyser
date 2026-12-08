import hashlib
import os
import secrets
from pathlib import Path

from flask import Flask

from .auth import bootstrap_admin, init_auth
from .db import make_engine


def create_app(database_url=None, testing=False):
    app = Flask(__name__)
    style_path = Path(app.static_folder) / "style.css"
    asset_version = hashlib.sha256(style_path.read_bytes()).hexdigest()[:12]
    secret = os.environ.get("FLASK_SECRET_KEY") or os.environ.get("SESSION_SECRET")
    if not secret:
        secret = secrets.token_hex(32)
        app.logger.warning("FLASK_SECRET_KEY is not set; logins will reset whenever the app restarts.")
    # On Replit the app is served over HTTPS and often shown inside replit.com's preview frame.
    # Browsers only send cookies into a frame on another site if they are SameSite=None and Secure,
    # so without this the login cookie is dropped and logging in fails in the preview pane.
    on_replit = bool(os.environ.get("REPL_ID") or os.environ.get("REPLIT_DEV_DOMAIN")
                     or os.environ.get("REPLIT_DEPLOYMENT"))
    app.config.update(
        SECRET_KEY=secret,
        MAX_CONTENT_LENGTH=200 * 1024 * 1024,
        SESSION_COOKIE_HTTPONLY=True,
        SESSION_COOKIE_SAMESITE="None" if on_replit else "Lax",
        SESSION_COOKIE_SECURE=on_replit,
        TESTING=testing,
        STATIC_ASSET_VERSION=asset_version,
        SEND_FILE_MAX_AGE_DEFAULT=0,
    )

    @app.after_request
    def prevent_html_caching(response):
        if response.mimetype == "text/html":
            response.headers["Cache-Control"] = "no-store, max-age=0"
        return response

    app.engine = make_engine(database_url)
    init_auth(app)
    bootstrap_admin(app.engine)

    from .routes import bp
    app.register_blueprint(bp)
    return app
