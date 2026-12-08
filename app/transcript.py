"""Read the one-line transcripts and compute the counts done in code (Echo, Pull not Push).

Transcripts look like: "external: Hello?  internal: Hi, Alex from Marshall Freeman ..."
internal = the Marshall Freeman Salesperson, external = the Prospect.
"""
import re

LABEL_RE = re.compile(r"\b(internal|external)\s*:\s*", re.IGNORECASE)
SPEAKER = {"internal": "Salesperson", "external": "Prospect"}
WORD_RE = re.compile(r"[a-z0-9']+")
# a sentence ends at . ? or ! followed by a space or the end, so "info@firm.com.au" stays in one piece
SENTENCE_RE = re.compile(r"\S.*?(?:[.?!]+(?=\s|$)|$)")


def parse_turns(text):
    """Return [(speaker, text)] with consecutive turns by the same speaker merged.

    The transcription splits speech when people talk over each other, so merging
    joins a speaker's fragments back together.
    """
    if not text:
        return []
    parts = LABEL_RE.split(text)
    turns = []
    # parts = [before_first_label, label, text, label, text, ...]
    for label, chunk in zip(parts[1::2], parts[2::2]):
        speaker = SPEAKER[label.lower()]
        chunk = " ".join(chunk.split())
        if not chunk:
            continue
        if turns and turns[-1][0] == speaker:
            turns[-1] = (speaker, turns[-1][1] + " " + chunk)
        else:
            turns.append((speaker, chunk))
    return turns


def format_for_ai(turns):
    """One line per turn, labelled Salesperson or Prospect to match the prompts."""
    return "\n".join(f"{speaker}: {text}" for speaker, text in turns)


def _words(text):
    return WORD_RE.findall(text.lower())


def count_echoes(turns, n=3, min_words=2):
    """Times the Salesperson starts a turn by repeating the last words of the Prospect's previous turn.

    Compares the Prospect's last n words with the Salesperson's first n words (fewer if a turn is
    shorter), ignoring case and punctuation. Matches of fewer than min_words words are not counted,
    so a one-word reply such as "Yes" / "Yes" is not an echo.
    """
    count = 0
    for (prev_speaker, prev_text), (speaker, text) in zip(turns, turns[1:]):
        if prev_speaker != "Prospect" or speaker != "Salesperson":
            continue
        last, first = _words(prev_text), _words(text)
        k = min(n, len(last), len(first))
        if k >= min_words and last[-k:] == first[:k]:
            count += 1
    return count


def count_pull_not_push(turns, min_words=2):
    """Salesperson sentences that are questions versus statements.

    Sentences shorter than min_words words (fragments such as "Yeah.") are not counted.
    """
    questions = statements = 0
    for speaker, text in turns:
        if speaker != "Salesperson":
            continue
        for sentence in SENTENCE_RE.findall(text):
            if len(_words(sentence)) < min_words:
                continue
            if sentence.strip().endswith("?"):
                questions += 1
            else:
                statements += 1
    return questions, statements
