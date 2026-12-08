# PA Sales Analyser (forked from MF Sales Analyser)

Existing Python/Flask application. Keep its structure and stack.

## Git

- Always push automatically when you make commits in this project.

## Running on Replit

- Use the **Start application** workflow (or press **Run**).
- The workflow runs `python main.py` on `0.0.0.0:5000`.
- Runtime dependencies are in `requirements.txt`; test dependencies are in `requirements-dev.txt`.
- Run tests with `python -m pytest -q`.
- The app uses the configured PostgreSQL `DATABASE_URL`; do not replace it with local SQLite on Replit. SQLite is the existing local/test fallback.
- On first startup, the app creates its tables and bootstraps the initial account from `ADMIN_EMAIL` and `ADMIN_PASSWORD` only if no users exist.
- Sign in using the credentials configured in Secrets. Never print or commit them.
- `OPENAI_API_KEY` is required for analysis; the existing default model is `gpt-4o`.
- Sessions use `FLASK_SECRET_KEY`, or the existing `SESSION_SECRET` when that is absent. Do not generate a different session key at every startup.
- Call dates default to `Australia/Sydney`, as defined by the project. `CALL_TIMEZONE` can override this.

## Verification and publishing

The login screen can be checked without authentication. Check signed-in routes using application tests; do not bypass authentication for screenshots.

Do not start real AI analysis as a setup smoke test: it sends transcripts externally and incurs API charges.

The existing deployment command uses Gunicorn with one worker and eight threads. Keep one worker because analysis job coordination is in process memory. Background analysis requires the existing always-on VM deployment configuration.

Before publishing, run the workspace's production persistence audit and address any findings. Publishing is a separate user action, not part of local setup.
