"""Database tables. Works with PostgreSQL on Replit and SQLite for local testing."""
import os
from datetime import datetime, timezone

from sqlalchemy import (
    Column, DateTime, Float, ForeignKey, Integer, MetaData, String, Table, Text,
    UniqueConstraint, create_engine, func, inspect, or_, select, text,
)

from .fields import ALL_FIELDS
from .phone import hash_phone

metadata = MetaData()


def utcnow():
    return datetime.now(timezone.utc).replace(tzinfo=None)


calls = Table(
    "calls", metadata,
    Column("call_id", String(32), primary_key=True),
    Column("salesperson", String(120), index=True),
    Column("started_at", DateTime, index=True),
    Column("ended_at", DateTime),
    Column("duration_s", Integer),
    Column("direction", String(20)),
    Column("phone", String(40)),         # no longer filled: the number is kept only as phone_hash
    Column("phone_hash", String(64), index=True),   # keyed hash of the prospect's number (app/phone.py)
    Column("lead_id", String(40), index=True),
    # Calls on the same lead on the same local day are one conversation, analysed once.
    # conversation_id = call_id of the conversation's first call.
    Column("conversation_id", String(32), index=True),
    Column("transcript", Text),
    # From the CRM, where the extract has them (NULL = the call was not matched to a lead)
    Column("has_sale", Integer),
    Column("valid_sale", Integer),
    Column("sale_after_call", Integer),
    Column("date_sold", DateTime),
    Column("sale_cancelled", Integer),
    Column("sale_amount_text", String(80)),
    Column("sale_amount", Float),        # first amount in SaleAmount, e.g. 504.16 in "$504.16 / $262.16"
    Column("sale_amount_2", Float),      # second amount, e.g. 262.16
    Column("source_file", String(255)),
    Column("imported_at", DateTime, default=utcnow),
)

analyses = Table(
    "analyses", metadata,
    Column("id", Integer, primary_key=True, autoincrement=True),
    Column("call_id", String(32), ForeignKey("calls.call_id"), index=True, nullable=False),
    Column("prompt_version", String(16), nullable=False),
    Column("model", String(80), nullable=False),
    Column("temperature", Float),        # model temperature the result was produced at (None = model default)
    Column("created_at", DateTime, default=utcnow),
    *[Column(f.column, Integer if f.kind == "count" else String(20)) for f in ALL_FIELDS],
    Column("raw_json", Text),
    UniqueConstraint("call_id", "prompt_version", "model", name="uq_analysis_version"),
)

classifications = Table(
    "classifications", metadata,
    Column("id", Integer, primary_key=True, autoincrement=True),
    Column("call_id", String(32), ForeignKey("calls.call_id"), index=True, nullable=False),
    Column("prompt_version", String(16), nullable=False),
    Column("model", String(80), nullable=False),
    Column("temperature", Float),
    Column("created_at", DateTime, default=utcnow),
    Column("outcome", String(20)),            # Committed / Buy In / Follow Up / No Commitment / Not Relevant / Not Sales
    Column("sale_type", String(20)),          # New Business / Upsell / Retention / None (analysis.SALE_TYPES)
    Column("evidence", Text),
    Column("confidence", String(10)),
    # Why the call was made, from the same AI call (analysis.PURPOSES); On Board is set by code after a CRM sale
    Column("purpose", String(20)),
    Column("purpose_evidence", Text),
    Column("purpose_confidence", String(10)),
    # Whether the Prospect's matter is one Marshall Freeman could take on: Yes / No / Ignored (not discussed)
    Column("qualified", String(10)),
    # Set when a rule corrected the AI's outcome (sequence.py): the AI's own answer, and why it changed
    Column("ai_outcome", String(20)),
    Column("outcome_note", Text),
    Column("qualified_evidence", Text),
    Column("raw_json", Text),
    UniqueConstraint("call_id", "prompt_version", "model", name="uq_classification_version"),
)

# Custom tests (custom.py): a question Rob writes in the app, run over the conversations, so Stats can
# use the answers. version is a hash of the test's wording, so editing it starts a fresh set of answers.
custom_tests = Table(
    "custom_tests", metadata,
    Column("id", Integer, primary_key=True, autoincrement=True),
    Column("name", String(120), nullable=False),
    Column("kind", String(10), nullable=False),       # choice / count (AI) or phrase (no AI)
    Column("question", Text),                         # the question for the AI, or the phrases, one per line
    Column("options", Text),                          # choice: the answers, one per line
    Column("qtype", String(20)),                      # phrase: only sentences the tool analysis gave this type
    Column("created_at", DateTime, default=utcnow),
)

custom_answers = Table(
    "custom_answers", metadata,
    Column("id", Integer, primary_key=True, autoincrement=True),
    Column("test_id", Integer, index=True, nullable=False),
    Column("call_id", String(32), index=True, nullable=False),
    Column("version", String(16), nullable=False),
    Column("model", String(80)),
    Column("answer", String(120)),                    # choice: one of the options
    Column("count", Integer),                         # count and phrase tests
    Column("evidence", Text),
    Column("created_at", DateTime, default=utcnow),
)

errors = Table(
    "errors", metadata,
    Column("id", Integer, primary_key=True, autoincrement=True),
    Column("call_id", String(32), index=True),
    Column("step", String(40)),
    Column("message", Text),
    Column("created_at", DateTime, default=utcnow),
)

users = Table(
    "users", metadata,
    Column("id", Integer, primary_key=True, autoincrement=True),
    Column("email", String(255), unique=True, nullable=False),
    Column("password_hash", String(255), nullable=False),
    Column("created_at", DateTime, default=utcnow),
    Column("last_login", DateTime),
)

login_attempts = Table(
    "login_attempts", metadata,
    Column("id", Integer, primary_key=True, autoincrement=True),
    Column("ip", String(64), index=True),
    Column("success", Integer),
    Column("at", DateTime, default=utcnow, index=True),
)


def database_url():
    url = os.environ.get("DATABASE_URL", "").strip() or "sqlite:///local.db"
    if url.startswith("postgres://"):
        url = "postgresql://" + url[len("postgres://"):]
    return url


def make_engine(url=None):
    url = url or database_url()
    # SQLAlchemy 2.1 defaults to psycopg 3; this project uses psycopg2.
    if url.startswith("postgres://"):
        url = "postgresql+psycopg2://" + url[len("postgres://"):]
    elif url.startswith("postgresql://"):
        url = "postgresql+psycopg2://" + url[len("postgresql://"):]
    kwargs = {"pool_pre_ping": True, "future": True}
    if url.startswith("sqlite"):
        kwargs["connect_args"] = {"check_same_thread": False}
    engine = create_engine(url, **kwargs)
    metadata.create_all(engine)
    upgrade_schema(engine)
    return engine


# Columns renamed since earlier versions: (table, old name, new name). Applied once, keeping the data.
RENAMED_COLUMNS = [("analyses", "pull_statements", "push_statements")]
ADDED_COLUMNS = [("calls", name) for name in ("has_sale", "valid_sale", "sale_after_call", "date_sold",
                                               "sale_cancelled", "sale_amount_text", "sale_amount", "sale_amount_2")]
ADDED_COLUMNS += [("analyses", "temperature"), ("classifications", "temperature"), ("analyses", "importance")]
ADDED_COLUMNS += [("calls", "phone_hash")]
ADDED_COLUMNS += [("classifications", c) for c in ("purpose", "purpose_evidence", "purpose_confidence",
                                                             "qualified", "qualified_evidence",
                                                             "ai_outcome", "outcome_note", "sale_type")]


def upgrade_schema(engine):
    """Bring an existing database up to date with renamed and added columns.

    A column is renamed only if the old name exists and the new one does not, so this is safe to run
    on every start and on databases that were already renamed by hand.
    """
    inspector = inspect(engine)
    tables = set(inspector.get_table_names())
    with engine.begin() as conn:
        for table, old, new in RENAMED_COLUMNS:
            if table not in tables:
                continue
            columns = {c["name"] for c in inspector.get_columns(table)}
            if old in columns and new not in columns:
                conn.execute(text(f'ALTER TABLE {table} RENAME COLUMN "{old}" TO "{new}"'))
        for table, name in ADDED_COLUMNS:          # columns added after a table was first created
            if table not in tables:
                continue
            if name not in {c["name"] for c in inspect(conn).get_columns(table)}:
                kind = metadata.tables[table].c[name].type.compile(dialect=conn.dialect)
                conn.execute(text(f'ALTER TABLE {table} ADD COLUMN "{name}" {kind}'))
        if "calls" in tables:                      # numbers stored by older versions: keep a hash, drop the number
            stored = conn.execute(text("SELECT call_id, phone FROM calls WHERE phone IS NOT NULL")).all()
            for call_id, phone in stored:
                conn.execute(text("UPDATE calls SET phone_hash = COALESCE(phone_hash, :h), phone = NULL "
                                  "WHERE call_id = :c"), {"h": hash_phone(phone), "c": call_id})
    if "calls" in tables:                          # conversations follow the current joining rules
        from .importer import assign_conversations   # imported here: importer imports this module
        from .sequence import correct_committed
        with engine.begin() as conn:
            assign_conversations(conn)
            correct_committed(conn)


def is_first_in_conversation():
    """Condition matching the call that represents each conversation (where its results are stored)."""
    return or_(calls.c.conversation_id.is_(None), calls.c.conversation_id == calls.c.call_id)


def conversation_info():
    """Subquery per conversation: number of calls and total duration, keyed by conversation_id."""
    return (select(calls.c.conversation_id.label("conv_id"), func.count().label("conv_calls"),
                   func.sum(calls.c.duration_s).label("conv_duration_s"))
            .where(calls.c.conversation_id.isnot(None))
            .group_by(calls.c.conversation_id).subquery())


def latest(table):
    """Subquery selecting the newest row per call from a results table."""
    newest = select(table.c.call_id, func.max(table.c.id).label("max_id")).group_by(table.c.call_id).subquery()
    return select(table).join(newest, table.c.id == newest.c.max_id).subquery()
