"""Numbered Salesperson sentences in, one type and one direction per question out, counts in code.

The app numbers every Salesperson sentence of two or more words ([S1], [S2], ...) and lists the
ones that are, or look like, questions. The AI gives each listed question exactly one type and
exactly one direction, and lists any mirror statements. This module turns those answers into every
count, phase, depth and pattern, so the same answers always give the same numbers.
"""
import re

from .transcript import SENTENCE_RE, _words

CLOSE_TYPES = ("direct", "either", "leaving", "open", "solo", "contingent")
TYPES = ("factual", "surface", "hunting", "content", "importance", "emotional", "possibility", "engagement",
         *CLOSE_TYPES, "not_question")
DIRECTIONS = ("down", "up", "neither")
MIRRORS = ("strong", "weak")
MIN_WORDS = 2

# A sentence without a "?" is still listed as a possible question when it starts like one (after
# fillers such as "so" or "and"); the AI answers "not_question" for the ones that are not.
OPENERS = {"what", "why", "how", "when", "where", "who", "which", "whose", "do", "does", "did", "is", "are", "was",
           "were", "can", "could", "would", "will", "should", "have", "has", "had", "shall", "may", "am", "isn't",
           "aren't", "don't", "doesn't", "didn't", "won't", "wouldn't", "can't", "couldn't", "haven't", "hasn't",
           "what's", "how's", "where's", "who's", "when's", "why's"}
FILLERS = {"so", "and", "but", "okay", "ok", "now", "just", "um", "uh", "yeah", "right", "well", "alright", "oh",
           "sorry", "and,", "then"}
INDIRECT = re.compile(r"\b(wondering if|wondering whether|tell me about|tell me a (little )?bit)\b", re.I)
# Without a "?", these openings announce what happens next rather than ask ("What I'll do now is ...").
STATEMENT_START = re.compile(
    r"^(what (i|we)('ll| will| would| need| do| did|'m going| am going|'re going| are going)|what happens|"
    r"what will happen|when it comes|how it works|how we work|how this works|won't be|will be|"
    r"have a (great|good|lovely|nice))\b")
MIN_UNMARKED_WORDS = 5   # a sentence without "?" needs this many words to be listed (no "do it in that order.")
JOIN_MAX_WORDS = 8       # a Salesperson sentence cut off by at most this many Prospect words is joined back up

# Names that are also common words: only counted when capitalised and not the first word of a sentence.
COMMON_WORD_NAMES = {"will", "may", "mark", "bill", "grace", "hope", "joy", "faith", "dawn", "rob", "pat", "sue",
                     "art", "gene", "jack", "frank", "rose", "june", "april", "summer", "rich", "chase", "drew",
                     "grant", "miles", "lane", "sky", "ray", "guy", "don", "ben", "max", "amber", "bob", "sunny"}


def _sentence_pieces(turns):
    """Salesperson sentences as lists of (turn index, piece), joined across short Prospect interruptions.

    The transcription cuts a sentence when the Prospect says a word or two ("[S182] When was the last"
    / Prospect: "What?" / "time she paid you?"). A Salesperson turn that ends without . ? or ! carries
    on into the next Salesperson turn when the Prospect said no more than JOIN_MAX_WORDS in between.
    """
    sentences, open_sentence, gap = [], False, 0
    for i, (speaker, text) in enumerate(turns):
        if speaker != "Salesperson":
            gap += len(_words(text))
            continue
        pieces = [p.strip() for p in SENTENCE_RE.findall(text) if p.strip()]
        for j, piece in enumerate(pieces):
            if j == 0 and open_sentence and gap <= JOIN_MAX_WORDS:
                sentences[-1].append((i, piece))
            else:
                sentences.append([(i, piece)])
        open_sentence = bool(pieces) and not re.search(r"[.?!]$", pieces[-1])
        gap = 0
    return sentences


def _numbered(turns):
    """[(number or None, [(turn index, piece)], full text)] for every Salesperson sentence."""
    out, n = [], 0
    for parts in _sentence_pieces(turns):
        full = " ".join(p for _, p in parts)
        if len(_words(full)) >= MIN_WORDS:
            n += 1
            out.append((n, parts, full))
        else:
            out.append((None, parts, full))
    return out


def salesperson_sentences(turns):
    """Numbered Salesperson sentences: {number: text}, in the order spoken."""
    return {n: full for n, _, full in _numbered(turns) if n}


def looks_like_question(sentence):
    if sentence.endswith("?"):
        return True
    words = _words(sentence)
    while words and words[0] in FILLERS:
        words = words[1:]
    if len(words) < MIN_UNMARKED_WORDS or STATEMENT_START.match(" ".join(words)):
        return False
    return words[0] in OPENERS or bool(INDIRECT.search(sentence))


def candidate_questions(sentences):
    """Sentence numbers the AI must classify: every "?" sentence plus those that start like a question."""
    return [n for n, s in sentences.items() if looks_like_question(s)]


def format_numbered(turns):
    """The transcript for the AI: Salesperson sentences numbered, then the list of questions to classify."""
    shown = {i: [] for i in range(len(turns))}
    sentences = {}
    for n, parts, full in _numbered(turns):
        if n:
            sentences[n] = full
        for k, (i, piece) in enumerate(parts):
            label = (f"[S{n}] " if k == 0 else f"(S{n} continued) ") if n else ""
            shown[i].append(label + piece)
    lines = [f"{speaker}: {text}" if speaker != "Salesperson" else f"{speaker}: {' '.join(shown[i])}"
             for i, (speaker, text) in enumerate(turns)]
    listed = ", ".join(f"S{q}" for q in candidate_questions(sentences)) or "none"
    return "\n".join(lines) + f"\n\nQuestions to classify: {listed}"


def _number(key):
    m = re.fullmatch(r"\s*\[?S?(\d+)\]?\s*", str(key), re.IGNORECASE)
    return int(m.group(1)) if m else None


def _pick(value, choices):
    text = str(value or "").strip().lower().replace(" ", "_").replace("-", "_")
    return text if text in choices else None


def parse_questions(raw, candidates):
    """{"S3": ["surface", "neither"], ...} -> {3: ("surface", "neither")}, only for listed questions.

    Also accepts {"type": ..., "direction": ...} or "surface/neither". A factual question can still
    point down or up ("How long has it been outstanding?" is factual and down). Answers with an
    unknown type are dropped; an unknown direction becomes "neither", as does any not_question.
    """
    allowed, out = set(candidates), {}
    if not isinstance(raw, dict):
        return out
    for key, value in raw.items():
        n = _number(key)
        if n not in allowed:
            continue
        if isinstance(value, dict):
            kind, direction = value.get("type"), value.get("direction")
        elif isinstance(value, (list, tuple)):
            kind, direction = (list(value) + [None, None])[:2]
        else:
            kind, _, direction = str(value).partition("/")
        kind = _pick(kind, TYPES)
        if kind is None:
            continue
        direction = _pick(direction, DIRECTIONS) or "neither"
        if kind == "not_question":
            direction = "neither"
        out[n] = (kind, direction)
    return out


def parse_mirrors(raw, sentence_count):
    """{"S40": "weak"} -> {40: "weak"}. Unknown kinds and numbers are dropped."""
    out = {}
    if isinstance(raw, dict):
        for key, value in raw.items():
            n, kind = _number(key), _pick(value[0] if isinstance(value, (list, tuple)) and value else value, MIRRORS)
            if n and 1 <= n <= sentence_count and kind:
                out[n] = kind
    return out


def phases(questions):
    """Runs of down or up questions in a row: [(kind "D"/"U", length, first, last)].

    questions: {number: (type, direction)} for real questions, in any order. A question with
    direction "neither" ends a run; statements in between do not.
    """
    runs, prev = [], None
    for q in sorted(questions):
        direction = questions[q][1]
        kind = {"down": "D", "up": "U"}.get(direction)
        if kind and runs and runs[-1][0] == kind and runs[-1][3] == prev:
            runs[-1] = (kind, runs[-1][1] + 1, runs[-1][2], q)
        elif kind:
            runs.append((kind, 1, q, q))
        prev = q
    return runs


def down_up_pattern(runs, questions):
    kinds = [r[0] for r in runs]
    if not kinds:
        return "False", "Unclear"
    if "U" not in kinds:
        return "Started", "Unclear"
    if "D" not in kinds:
        return "Ended", "Unclear"
    if "U" not in kinds[kinds.index("D"):]:
        return "False", "Unclear"
    if kinds == ["D", "U"]:
        order = sorted(questions)
        gap = order.index(runs[1][2]) - order.index(runs[0][3])
        return "True", "Smooth" if gap == 1 else "Interrupted"
    return "True", "Noisy"


def count_names(texts, names):
    """Times the Salesperson says any of the Prospect's names (each listed form; longest forms first)."""
    forms = sorted({str(n).strip() for n in (names or []) if str(n).strip() and len(str(n).split()) <= 3},
                   key=len, reverse=True)
    if not forms:
        return 0
    total = 0
    for text in texts:
        taken = []
        for form in forms:
            common = form.lower() in COMMON_WORD_NAMES
            # whole word only; "Sarah's" counts, "Don't" is not "Don"
            pattern = re.compile(r"(?<![\w'’])" + re.escape(form) + r"(?!\w)(?!['’](?!s\b)\w)",
                                 0 if common else re.IGNORECASE)
            for m in pattern.finditer(text):
                if any(m.start() < e and s < m.end() for s, e in taken):
                    continue
                before = text[:m.start()].rstrip(" ,")
                if common and (not before or before[-1] in ".?!"):
                    continue
                taken.append((m.start(), m.end()))
        total += len(taken)
    return total


def counts_from_answers(questions, mirrors, names, turns):
    """Every question, mirror, phase and name measure, keyed by database column."""
    real = {n: v for n, v in questions.items() if v[0] != "not_question"}
    of_type = lambda *ts: {n for n, (k, _) in real.items() if k in ts}         # noqa: E731
    of_dir = lambda d: {n for n, (_, x) in real.items() if x == d}            # noqa: E731
    runs = phases(real)
    pattern, pattern_type = down_up_pattern(runs, real)
    downs = [r[1] for r in runs if r[0] == "D"]
    ups = [r[1] for r in runs if r[0] == "U"]
    strong = sum(1 for k in mirrors.values() if k == "strong")
    weak = sum(1 for k in mirrors.values() if k == "weak")
    speech = [text for speaker, text in turns if speaker == "Salesperson"]
    row = {
        "name_count": count_names(speech, names),
        "mirror_used": "True" if strong + weak else "False",
        "mirrors_strong": strong,
        "mirrors_weak": weak,
        "mirrors_total": strong + weak,
        "down_up_pattern": pattern,
        "downs": len(downs),
        "ups": len(ups),
        "down_depth": max(downs, default=0),
        "up_height": max(ups, default=0),
        "pattern_type": pattern_type,
        "surface": len(of_type("surface")),
        "hunting": len(of_type("hunting")),
        "content_adjustment": len(of_type("content")),
        "importance": len(of_type("importance")),
        "emotional_adjustment": len(of_dir("down") | of_dir("up") | of_type("importance", "emotional")),
        "possibility": len(of_type("possibility")),
        "engagement": len(of_type("engagement", "importance", *CLOSE_TYPES)),   # Rob: importance adds to engagement
        "closes_total": len(of_type(*CLOSE_TYPES)),
    }
    for c in CLOSE_TYPES:
        row[f"close_{c}"] = len(of_type(c))
    return row
