from sqlalchemy import select

from app import custom as ct
from app import stats as st
from app.analysis import load_prompts, pending_call_ids, process_call
from app.db import calls, custom_answers
from app.importer import import_csv
from conftest import FakeClient, csrf_from, csv_text, make_row


class ChoiceClient:
    """Answers a custom choice test with the next answer from a list."""
    model = "fake-model"

    def __init__(self, answers):
        self.answers, self.prompts = list(answers), []

    def ready(self):
        return True

    def complete_json(self, prompt, transcript):
        self.prompts.append(prompt)
        return {"Answer": self.answers.pop(0), "Evidence": "we want to keep them as a customer"}


def reviewed(app, outcomes):
    """One conversation per outcome (different leads and days), reviewed and tool-analysed, oldest first."""
    import_csv(app.engine, csv_text([make_row(i + 1, lead_id=f"L{i + 1}") for i in range(len(outcomes))]))
    prompts = load_prompts()
    with app.engine.connect() as conn:
        ids = list(conn.execute(select(calls.c.call_id).order_by(calls.c.started_at)).scalars())
    for cid, outcome in zip(ids, outcomes):
        process_call(app.engine, FakeClient(outcome=outcome), prompts, cid)
    return ids


def save(app, **test):
    with app.engine.begin() as conn:
        test["id"] = conn.execute(ct.custom_tests.insert().values(**test)).inserted_primary_key[0]
    return test


def test_phrase_test_counts_sentences_and_can_keep_one_question_type(app):
    ids = reviewed(app, ["Committed", "Follow Up"])
    any_type = save(app, name="Come to us", kind="phrase", question="made you come\nnot said anywhere")
    hunting = save(app, name="Come to us (hunting)", kind="phrase", question="MADE YOU COME", qtype="hunting")
    factual = save(app, name="Come to us (factual)", kind="phrase", question="made you come", qtype="factual")
    for test in (any_type, hunting, factual):
        targets = ct.target_ids(app.engine, test, ct.PHRASE_MODEL)
        assert sorted(targets) == sorted(ids)
        for cid in targets:
            assert ct.run_one(app.engine, None, test, cid)
    with app.engine.connect() as conn:
        assert {r["count"] for r in ct.current_answers(conn, any_type).values()} == {1}
        assert {r["count"] for r in ct.current_answers(conn, hunting).values()} == {1}   # the fake tags it hunting
        assert {r["count"] for r in ct.current_answers(conn, factual).values()} == {0}
    assert ct.target_ids(app.engine, any_type, ct.PHRASE_MODEL) == []            # update skips answered ones
    assert len(ct.target_ids(app.engine, any_type, ct.PHRASE_MODEL, overwrite=True)) == 2


def test_choice_test_breaks_success_down_by_answer_and_filters_a_sample(app, logged_in):
    ids = reviewed(app, ["Committed", "Follow Up", "Committed", "No Commitment"])
    test = save(app, name="Because", kind="choice", question="What matters most to the Prospect?",
                options="Relationship\nReputation\nRevenge\nNot found")
    client = ChoiceClient(["Relationship", "reputation", "Relationship", "something else"])
    for cid in ids:
        assert ct.run_one(app.engine, client, test, cid)
    assert '"Relationship" or "Reputation" or "Revenge" or "Not found"' in client.prompts[0]
    with app.engine.connect() as conn:
        answers = {k: r["answer"] for k, r in ct.current_answers(conn, test).items()}
    assert answers == {ids[0]: "Relationship", ids[1]: "Reputation", ids[2]: "Relationship", ids[3]: ct.UNCLEAR}

    values, tools, choices = ct.stats_columns(app.engine)
    assert tools == [] and choices[0]["column"] == "custom_%d" % test["id"]
    col = choices[0]["column"]
    df = st.build_dataset(app.engine, success=("Committed",), custom=values, custom_tools=tools)
    split = st.breakdown(df, col)
    assert [(r["answer"], r["n"], r["successes"]) for r in split["rows"]] == [("Relationship", 2, 2), ("Reputation", 1, 0)]
    assert split["missing"] == 1                                    # the unclear answer is left out
    only = st.build_dataset(app.engine, success=("Committed",), custom=values, custom_filter=(col, "Relationship"))
    assert sorted(only["call_id"]) == sorted([ids[0], ids[2]])

    page = logged_in.get(f"/stats?mode=regression&success=ai&s1_success=Committed&s1_compare=Follow+Up"
                         f"&s1_compare=No+Commitment&breakdown={col}").get_data(as_text=True)
    assert "Success by Because" in page and 'name="s1_custom"' in page
    page = logged_in.get(f"/stats?mode=regression&success=ai&s1_success=Committed&s1_compare=Follow+Up"
                         f"&s1_custom={col}|Relationship").get_data(as_text=True)
    assert "Because: Relationship" in page


def test_count_test_is_a_tool_in_stats(app):
    ids = reviewed(app, ["Committed", "Follow Up", "Committed"])
    test = save(app, name="Importance asks", kind="count", question="How many times did the Salesperson ask how important it is?")
    client = ChoiceClient(["2", 0, "three"])
    for cid in ids:
        ct.run_one(app.engine, client, test, cid)
    values, tools, _ = ct.stats_columns(app.engine)
    assert [f.label for f in tools] == ["Importance asks (custom)"]
    assert values[tools[0].column] == {ids[0]: 2, ids[1]: 0}     # "three" is not a number: left out
    df = st.build_dataset(app.engine, success=("Committed",), custom=values, custom_tools=tools)
    assert tools[0].column in [f.column for f in st.tools_in(df)]
    lead = st.build_dataset(app.engine, success=("Committed",), custom=values, custom_tools=tools, unit="lead")
    assert tools[0].column in [f.column for f in st.tools_in(lead)]


def test_custom_pages_create_edit_run_and_delete(app, logged_in):
    reviewed(app, ["Committed", "Follow Up"])
    token = csrf_from(logged_in.get("/custom").get_data(as_text=True))
    resp = logged_in.post("/custom/new", data={"csrf_token": token, "name": "Because", "kind": "choice",
                                               "question": "What matters most?", "options": "Only one"})
    assert resp.status_code == 302
    assert "List at least two answers" in logged_in.get("/custom").get_data(as_text=True)
    resp = logged_in.post("/custom/new", data={"csrf_token": token, "name": "Come to us", "kind": "phrase",
                                               "question": "made you come", "qtype": "hunting"})
    test_id = int(resp.headers["Location"].rstrip("/").split("/")[-1])
    page = logged_in.get(f"/custom/{test_id}").get_data(as_text=True)
    assert "Come to us" in page and "No answers yet" in page
    test = ct.get_test(app.engine, test_id)
    for cid in ct.target_ids(app.engine, test, ct.PHRASE_MODEL):
        ct.run_one(app.engine, None, test, cid)
    page = logged_in.get(f"/custom/{test_id}").get_data(as_text=True)
    assert "Answers so far (2 conversations" in page
    assert page.index("The test") < page.index("made you come") < page.index("Answers so far")
    lines = logged_in.get(f"/custom/{test_id}/answers.csv").get_data(as_text=True).strip().splitlines()
    assert lines[0] == "Test,Come to us" and "Phrases,made you come" in lines and "Only question type,hunting" in lines
    header = lines.index("call_id,started_at_local,answer,count,evidence")
    assert lines[header - 1] == "" and len(lines) - header - 1 == 2
    old = ct.version(test)
    logged_in.post(f"/custom/{test_id}/edit", data={"csrf_token": token, "name": "Come to us", "kind": "phrase",
                                                    "question": "come to us", "qtype": ""})
    assert ct.version(ct.get_test(app.engine, test_id)) != old
    assert "No answers yet" in logged_in.get(f"/custom/{test_id}").get_data(as_text=True)   # new wording
    logged_in.post(f"/custom/{test_id}/delete", data={"csrf_token": token})
    assert ct.get_test(app.engine, test_id) is None
    with app.engine.connect() as conn:
        assert conn.execute(select(custom_answers)).first() is None


def test_ai_test_with_a_limit_takes_a_random_sample(app):
    ids = reviewed(app, ["Committed", "Follow Up", "Committed", "No Commitment"])
    test = save(app, name="Because", kind="choice", question="Q", options="A\nB")
    picked = ct.target_ids(app.engine, test, "fake-model", limit=2)
    assert len(picked) == 2 and set(picked) <= set(ids)
