"""The single list of measures the app stores, reports and tests.

Every other module reads its column names from here, so the database, the
reports and the stats always refer to the same column for a behaviour.
"""
from dataclasses import dataclass, field
from typing import Optional

TRUE_FALSE = {"True": 1.0, "False": 0.0, "Unclear": None}


@dataclass(frozen=True)
class Field:
    column: str                     # database column name
    label: str                      # name shown in reports and stats
    kind: str                       # "count" (integer) or "choice" (text)
    key: Optional[str] = None       # JSON key returned by the analysis prompt; None = counted by code
    values: dict = field(default_factory=dict)  # choice -> number for stats (None = excluded)
    stat: bool = True               # included in the stats tests

    def to_number(self, value):
        """Convert a stored value to a number for stats, or None if it should be left out."""
        if value is None:
            return None
        if self.kind == "count":
            return float(value)
        return self.values.get(value)


# Measures from the analysis step. Those with a key are answered directly by the AI; those without
# (key None) are worked out in code from the AI's sentence tags and name list (see tagging.py).
ANALYSIS_FIELDS = [
    Field("greeting_rapport", "Greeting rapport", "choice", "1. Greeting Salesperson Rapport", TRUE_FALSE),
    Field("prospect_reciprocity", "Prospect reciprocity", "choice", "2. Greeting Prospect Reciprocity", TRUE_FALSE),
    Field("salesperson_reciprocity", "Salesperson reciprocity", "choice", "3. Greeting Salesperson Reciprocity", TRUE_FALSE),
    Field("name_isit", "Name 'is it'", "choice", "4. Name Use Isit", TRUE_FALSE),
    Field("name_permission", "Name permission", "choice", "5. Name Use Permission", TRUE_FALSE),
    Field("name_count", "Name count", "count", None),
    Field("mirror_used", "Mirror used", "choice", None, TRUE_FALSE),
    Field("mirrors_strong", "Strong mirrors", "count", None),
    Field("mirrors_weak", "Weak mirrors", "count", None),
    Field("mirrors_total", "Total mirrors", "count", None),
    Field("down_up_pattern", "Down-Up pattern", "choice", None,
          {"True": 1.0, "Started": 0.0, "Ended": 0.0, "False": 0.0, "Unclear": None}),
    Field("downs", "Downs", "count", None),
    Field("ups", "Ups", "count", None),
    Field("down_depth", "Down depth", "count", None),
    Field("up_height", "Up height", "count", None),
    Field("pattern_type", "Down-Up pattern type", "choice", None,
          {"Smooth": None, "Noisy": None, "Interrupted": None, "Unclear": None}, stat=False),
    Field("anchor_setter", "Salesperson anchored", "choice", "7. Anchor Setter",
          {"Salesperson": 1.0, "Prospect": 0.0, "Nobody": 0.0, "Unclear": None}),
    Field("assumptive_frame", "Assumptive frame", "choice", "8. Assumptive Frame",
          {"Yes": 1.0, "Partly": 0.5, "No": 0.0, "Unclear": None}),
    Field("surface", "Surface questions", "count", None),
    Field("hunting", "Hunting questions", "count", None),
    Field("content_adjustment", "Content adjustment", "count", None),
    Field("emotional_adjustment", "Emotional adjustment", "count", None),
    Field("importance", "Importance questions", "count", None),
    Field("possibility", "Possibility questions", "count", None),
    Field("engagement", "Engagement questions", "count", None),
    Field("close_direct", "Direct closes", "count", None),
    Field("close_either", "Either closes", "count", None),
    Field("close_leaving", "Leaving closes", "count", None),
    Field("close_open", "Open closes", "count", None),
    Field("close_solo", "Solo closes", "count", None),
    Field("close_contingent", "Contingent closes", "count", None),
    Field("closes_total", "Total closes", "count", None),
]

CODE_FIELDS = [
    Field("echo_count", "Echoes", "count"),
    Field("pull_questions", "Pull questions", "count"),
    Field("push_statements", "Push statements", "count"),
]

AI_FIELDS = [f for f in ANALYSIS_FIELDS if f.key]
NAMES_KEY = "6. Prospect Names"
QUESTIONS_KEY = "9. Questions"
MIRRORS_KEY = "10. Mirrors"
ALL_FIELDS = ANALYSIS_FIELDS + CODE_FIELDS
STAT_FIELDS = [f for f in ALL_FIELDS if f.stat]
FIELDS_BY_COLUMN = {f.column: f for f in ALL_FIELDS}


def normalise(f: Field, raw):
    """Turn a raw value from the AI into what is stored: an int for counts, a canonical choice for text."""
    if raw is None:
        return None
    if f.kind == "count":
        try:
            n = int(float(str(raw).strip().strip('"')))
        except (TypeError, ValueError):
            return None
        return n if n >= 0 else None
    if isinstance(raw, bool):
        raw = "True" if raw else "False"
    text = str(raw).strip().strip('"').strip()
    for choice in f.values:
        if text.lower() == choice.lower():
            return choice
    return None


def parse_analysis(result: dict, turns) -> dict:
    """Map the analysis prompt's JSON to database columns.

    Direct answers are normalised (missing or invalid values become None); every count, phase and
    pattern is worked out from the question types and directions, the mirrors and the Prospect's names.
    """
    from .tagging import candidate_questions, counts_from_answers, parse_mirrors, parse_questions, salesperson_sentences
    row = {f.column: normalise(f, result.get(f.key)) for f in AI_FIELDS}
    sentences = salesperson_sentences(turns)
    names = result.get(NAMES_KEY)
    names = [names] if isinstance(names, str) else names if isinstance(names, list) else []
    questions = parse_questions(result.get(QUESTIONS_KEY), candidate_questions(sentences))
    mirrors = parse_mirrors(result.get(MIRRORS_KEY), len(sentences))
    row.update(counts_from_answers(questions, mirrors, names, turns))
    return row


def question_coverage(result: dict, turns):
    """(questions answered, questions listed) for one analysis result."""
    from .tagging import candidate_questions, parse_questions, salesperson_sentences
    listed = candidate_questions(salesperson_sentences(turns))
    return len(parse_questions(result.get(QUESTIONS_KEY), listed)), len(listed)
