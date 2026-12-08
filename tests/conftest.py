import csv
import io
import re
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.fields import AI_FIELDS, MIRRORS_KEY, NAMES_KEY, QUESTIONS_KEY  # noqa: E402

ADMIN_EMAIL = "admin@example.com"
ADMIN_PASSWORD = "test-password-123"


def make_row(start, lead_id="1001", transcript=None, duration="300"):
    row = ["NULL"] * 24
    row[0], row[1], row[2], row[3] = "sam.s", f"2026-05-0{start} 01:00:00.000", f"2026-05-0{start} 01:05:00.000", duration
    row[4], row[5], row[6], row[13] = "outbound", "+61 2 9999 0000", lead_id, "1"
    row[23] = transcript or ("external: Hello, accounts.  internal: Hi, Sam from Marshall Freeman. "
                             "How are you today?  external: Good thanks, how are you?  "
                             "internal: Great, thanks for asking. What made you come to us? "
                             "How long has it been outstanding? What would a good result look like?")
    return row


def csv_text(rows):
    buf = io.StringIO()
    csv.writer(buf).writerows(rows)
    return buf.getvalue()


class FakeClient:
    """Stands in for OpenAI: answers each prompt with fixed JSON."""
    model = "fake-model"

    def __init__(self, outcome="Follow Up", hunting=2, purpose="Sales Enquiry", qualified="Yes", sale_type="New Business"):
        self.outcome, self.hunting, self.purpose, self.calls = outcome, hunting, purpose, 0
        self.sale_type = sale_type
        self.qualified = qualified

    def ready(self):
        return True

    def complete_json(self, prompt, transcript):
        self.calls += 1
        if '"Outcome"' in prompt:
            return {"Outcome": self.outcome, "Evidence": "call me", "Confidence": "High",
                    "Purpose": self.purpose, "Purpose Evidence": "as we discussed", "Purpose Confidence": "Medium", "Sale Type": self.sale_type,
                    "Qualified": self.qualified, "Qualified Evidence": "we can help"}
        result = {f.key: list(f.values)[0] for f in AI_FIELDS}
        listed = re.search(r"Questions to classify: (.*)$", transcript).group(1).split(", ")
        assert len(listed) >= self.hunting, "the fake transcript has too few questions"
        result[NAMES_KEY] = []
        result[QUESTIONS_KEY] = {q: ["hunting" if i < self.hunting else "factual", "neither"]
                                 for i, q in enumerate(listed)}
        result[MIRRORS_KEY] = {}
        return result


@pytest.fixture
def app(tmp_path, monkeypatch):
    monkeypatch.setenv("ADMIN_EMAIL", ADMIN_EMAIL)
    monkeypatch.setenv("ADMIN_PASSWORD", ADMIN_PASSWORD)
    monkeypatch.setenv("FLASK_SECRET_KEY", "test-secret")
    from app import create_app
    return create_app(database_url=f"sqlite:///{tmp_path / 'test.db'}", testing=True)


@pytest.fixture
def client(app):
    return app.test_client()


def csrf_from(html):
    return re.search(r'name="csrf_token" value="([^"]+)"', html).group(1)


@pytest.fixture
def logged_in(client):
    token = csrf_from(client.get("/login").get_data(as_text=True))
    resp = client.post("/login", data={"email": ADMIN_EMAIL, "password": ADMIN_PASSWORD, "csrf_token": token})
    assert resp.status_code == 302
    return client
