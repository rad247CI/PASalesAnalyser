import json
import re
from pathlib import Path

from app.analysis import parse_classification
from app.fields import (AI_FIELDS, FIELDS_BY_COLUMN, MIRRORS_KEY, NAMES_KEY, QUESTIONS_KEY, normalise,
                        parse_analysis, question_coverage)
from app.tagging import candidate_questions, count_names, format_numbered, salesperson_sentences
from app.transcript import count_echoes, count_pull_not_push, format_for_ai, parse_turns

SAMPLE = ("external: Acme Plumbing. This is Jo.  internal: Hi, Jo. Alex from Marshall Freeman here.  "
          "external: We're still reviewing our clients  internal: Yeah.  external: for debt recovery.  "
          "internal: For debt recovery? What made you come to us?  external: Cash flow.")


def test_parse_turns_merges_split_speech_and_labels_speakers():
    turns = parse_turns(SAMPLE)
    assert [s for s, _ in turns] == ["Prospect", "Salesperson", "Prospect", "Salesperson", "Prospect",
                                     "Salesperson", "Prospect"]
    assert turns[0][1] == "Acme Plumbing. This is Jo."
    assert format_for_ai(turns).splitlines()[1] == "Salesperson: Hi, Jo. Alex from Marshall Freeman here."


def test_parse_turns_joins_consecutive_same_speaker():
    turns = parse_turns("internal: Hello  internal: there.  external: Hi")
    assert turns == [("Salesperson", "Hello there."), ("Prospect", "Hi")]
    assert parse_turns("") == [] and parse_turns(None) == []


def test_echo_counts_repeated_last_words_but_not_single_words():
    turns = parse_turns(SAMPLE)
    assert count_echoes(turns) == 1  # "for debt recovery." -> "For debt recovery?"
    assert count_echoes(parse_turns("external: Yes.  internal: Yes. Great.")) == 0


def test_pull_not_push_counts_sentences_ignoring_fragments():
    questions, statements = count_pull_not_push(parse_turns(SAMPLE))
    # Salesperson: "Hi, Jo." "Alex from Marshall Freeman here." "Yeah."(fragment)
    #              "For debt recovery?" "What made you come to us?"
    assert (questions, statements) == (2, 2)


def test_prompt_json_keys_match_the_fields_exactly():
    text = (Path(__file__).resolve().parent.parent / "prompts" / "analyse_all_sales.txt").read_text(encoding="utf-8")
    spec = text.split("## JSON RESPONSE FORMAT", 1)[1].split("```json", 1)[1]
    prompt_keys = re.findall(r'^"([^"]+)":', spec, re.MULTILINE)
    assert sorted(prompt_keys) == sorted([f.key for f in AI_FIELDS] + [NAMES_KEY, QUESTIONS_KEY, MIRRORS_KEY])


def test_choice_values_in_prompt_match_field_choices():
    text = (Path(__file__).resolve().parent.parent / "prompts" / "analyse_all_sales.txt").read_text(encoding="utf-8")
    spec = text.split("## JSON RESPONSE FORMAT", 1)[1].split("```json", 1)[1]
    for f in AI_FIELDS:
        if f.kind != "choice":
            continue
        line = next(l for l in spec.splitlines() if l.startswith(f'"{f.key}"'))
        assert set(re.findall(r'"([^"]+)"', line.split(":", 1)[1])) == set(f.values), f.key


CALL = ("external: Hello, Sarah speaking.  internal: Hi Sarah, Tom from Marshall Freeman. How are you today?  "
        "external: Good, how are you?  internal: Great, thanks for asking. What made you come to us?  "
        "external: Tried chasing it myself.  internal: How long has it been outstanding? "
        "And how has that affected your cash flow, Sarah?  external: Badly.  "
        "internal: What's the ABN?  external: 123.  internal: What would it mean to have that money back? "
        "Same here, I run a small business too. Shall we get started? Did you say info@firm.com.au? "
        "Will you sign today, Sarah? Yeah.")


def test_salesperson_sentences_are_numbered_and_questions_listed():
    turns = parse_turns(CALL)
    sentences = salesperson_sentences(turns)
    assert sentences[1] == "Hi Sarah, Tom from Marshall Freeman." and sentences[2] == "How are you today?"
    assert "Did you say info@firm.com.au?" in sentences.values()          # an email does not split a sentence
    assert "Yeah." not in sentences.values()                               # one-word fragments are not numbered
    text = format_numbered(turns)
    assert "Salesperson: [S1] Hi Sarah, Tom from Marshall Freeman. [S2] How are you today?" in text
    assert "Prospect: Badly." in text
    listed = candidate_questions(sentences)
    assert text.rstrip().endswith("Questions to classify: " + ", ".join(f"S{n}" for n in listed))
    by_text = {sentences[n] for n in listed}
    assert "How are you today?" in by_text and "Same here, I run a small business too." not in by_text
    unmarked = salesperson_sentences(parse_turns(
        "internal: So what made you call us today. What I will do is email you. When it comes to fees, it's simple. "
        "Would this suit. Have a great day. Have a lovely weekend, Annie."))
    assert candidate_questions(unmarked) == [1]       # starts like a question; announcements and short fragments are not


def test_a_sentence_cut_off_by_the_prospect_is_joined():
    turns = parse_turns("internal: Great. When was the last external: What? internal: time she paid you? "
                        "external: In March, I think, and nothing since then at all really. internal: Right and "
                        "external: So I rang her and she just hung up on me again yesterday. internal: How did that feel?")
    sentences = salesperson_sentences(turns)
    assert sentences[1] == "When was the last time she paid you?"
    assert sentences[2] == "Right and" and sentences[3] == "How did that feel?"   # a long Prospect turn: not joined
    text = format_numbered(turns)
    assert "Salesperson: Great. [S1] When was the last" in text and "Salesperson: (S1 continued) time she paid you?" in text
    assert text.rstrip().endswith("Questions to classify: S1, S3")


def answers(turns, mapping):
    s = {v: k for k, v in salesperson_sentences(turns).items()}
    return {f"S{s[text]}": value for text, value in mapping.items()}


def test_counts_come_from_types_and_directions():
    turns = parse_turns(CALL)
    raw = {f.key: "True" for f in AI_FIELDS if "True" in f.values}
    raw.update({"7. Anchor Setter": "salesperson", "8. Assumptive Frame": "Partly", NAMES_KEY: ["Sarah"],
                MIRRORS_KEY: answers(turns, {"Same here, I run a small business too.": "strong"}),
                QUESTIONS_KEY: answers(turns, {
                    "How are you today?": ["surface", "neither"],
                    "What made you come to us?": ["hunting", "neither"],
                    "How long has it been outstanding?": ["factual", "down"],
                    "And how has that affected your cash flow, Sarah?": ["emotional", "down"],
                    "What's the ABN?": ["factual", "neither"],
                    "What would it mean to have that money back?": ["possibility", "up"],
                    "Shall we get started?": ["direct", "neither"],
                    "Did you say info@firm.com.au?": ["nonsense", "up"],          # unknown type: dropped
                    "Will you sign today, Sarah?": ["either", "sideways"]})})     # unknown direction: neither
    raw[QUESTIONS_KEY]["S99"] = ["direct", "neither"]                                # not listed: ignored
    row = parse_analysis(raw, turns)
    assert row["greeting_rapport"] == "True" and row["anchor_setter"] == "Salesperson"
    assert row["hunting"] == 1 and row["possibility"] == 1 and row["surface"] == 1
    assert (row["downs"], row["down_depth"], row["ups"], row["up_height"]) == (1, 2, 1, 1)
    assert row["emotional_adjustment"] == 3                                 # 2 downs + 1 up, no double counting
    assert (row["close_direct"], row["close_either"], row["closes_total"], row["engagement"]) == (1, 1, 2, 2)
    assert (row["mirrors_strong"], row["mirrors_total"], row["mirror_used"]) == (1, 1, "True")
    assert row["down_up_pattern"] == "True" and row["pattern_type"] == "Interrupted"   # "What's the ABN?" between
    assert row["name_count"] == 3
    assert question_coverage(raw, turns) == (8, len(candidate_questions(salesperson_sentences(turns))))


def test_down_runs_split_by_a_neither_question():
    turns = parse_turns(CALL)
    row = parse_analysis({QUESTIONS_KEY: answers(turns, {
        "What made you come to us?": ["hunting", "down"],
        "How long has it been outstanding?": ["factual", "neither"],
        "And how has that affected your cash flow, Sarah?": ["emotional", "down"],
        "What's the ABN?": ["not_question", "down"]})}, turns)                     # not_question never counts
    assert (row["downs"], row["down_depth"], row["down_up_pattern"], row["pattern_type"]) == (2, 1, "Started", "Unclear")
    assert row["emotional_adjustment"] == 2 and row["hunting"] == 1
    assert row["greeting_rapport"] is None and row["name_count"] == 0       # missing answers stay empty


def test_name_counting_rules():
    assert count_names(["Thanks Sarah, and Sarah's invoice?"], ["Sarah"]) == 2
    assert count_names(["Will you sign? Thanks Will.", "I will call."], ["Will"]) == 1   # common word: only as a name
    assert count_names(["Don't worry Don."], ["Don"]) == 1
    assert count_names(["Hi Mrs Jones, Mrs Jones is it?"], ["Mrs Jones", "Jones"]) == 2   # not counted twice
    assert count_names(["Hi there."], []) == 0


def test_parse_outcome_replies():
    c = parse_classification({"Outcome": "follow up", "Evidence": "Call me Friday", "Confidence": "High"})
    assert c == {"outcome": "Follow Up", "evidence": "Call me Friday", "confidence": "High",
                 "purpose": None, "purpose_evidence": None, "purpose_confidence": None,
                 "qualified": None, "qualified_evidence": None, "sale_type": None}
    assert parse_classification({"Outcome": "Committed"})["outcome"] == "Committed"
    assert parse_classification({"Outcome": "buy in"})["outcome"] == "Buy In"
    assert parse_classification({"Outcome": "Sale"})["outcome"] is None  # old label no longer accepted


def test_importance_adds_to_engagement_and_emotional_adjustment():
    turns = parse_turns(CALL)
    row = parse_analysis({QUESTIONS_KEY: answers(turns, {"What made you come to us?": ["importance", "neither"],
                                                         "Shall we get started?": ["direct", "neither"]})}, turns)
    assert (row["importance"], row["engagement"], row["emotional_adjustment"], row["hunting"]) == (1, 2, 1, 0)


def test_a_question_counts_once_in_emotional_adjustment_whatever_its_direction():
    turns = parse_turns(CALL)
    row = parse_analysis({QUESTIONS_KEY: answers(turns, {
        "What made you come to us?": ["importance", "up"],                 # importance AND up: one question
        "How long has it been outstanding?": ["emotional", "down"],       # emotional AND down: one question
        "What's the ABN?": ["factual", "neither"]})}, turns)              # neither, not emotional: not counted
    assert row["emotional_adjustment"] == 2
    assert (row["importance"], row["ups"], row["downs"]) == (1, 1, 1)
