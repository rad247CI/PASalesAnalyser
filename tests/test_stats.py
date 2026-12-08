"""Stats checked against hand-worked answers, and checks that each behaviour uses its own column."""
import math

import numpy as np
import pandas as pd
import pytest

from app import stats as st
from app.fields import STAT_FIELDS


def frame(columns):
    """DataFrame with every stat column present (constant 1 unless given) plus outcome."""
    n = len(columns["outcome"])
    data = {f.column: [1.0] * n for f in STAT_FIELDS}
    data.update(columns)
    return pd.DataFrame(data)


def test_chi_square_matches_hand_worked_yates_value():
    # High behaviour: 30 signed, 10 not. Low behaviour: 10 signed, 30 not.
    # Yates: n(|ad - bc| - n/2)^2 / (r1 r2 c1 c2) = 80 * (800 - 40)^2 / 40^4 = 18.05
    hunting = [5] * 40 + [0] * 40
    outcome = [1] * 30 + [0] * 10 + [1] * 10 + [0] * 30
    r = st.behaviour_outcome_test(frame({"hunting": hunting, "outcome": outcome}), "hunting")
    assert r["chi2"] == pytest.approx(18.05, abs=0.01)
    assert r["p"] == pytest.approx(math.erfc(math.sqrt(18.05 / 2)), rel=1e-6)
    assert (r["n_high"], r["n_low"]) == (40, 40)
    assert (r["high_rate"], r["low_rate"]) == (75.0, 25.0)
    assert r["median"] == 2.5
    assert r["direction"] == "Higher"


def test_each_behaviour_is_tested_on_its_own_column():
    # Only hunting (more -> signed) and close_leaving (more -> not signed) vary; everything else is constant.
    outcome = [1] * 30 + [0] * 10 + [1] * 10 + [0] * 30
    hunting = [5] * 40 + [0] * 40
    leaving = [0] * 30 + [7] * 10 + [0] * 10 + [7] * 30
    out = st.run_behaviour_tests(frame({"hunting": hunting, "close_leaving": leaving, "outcome": outcome}))
    by_col = {r["column"]: r for r in out["results"]}
    assert set(by_col) == {"hunting", "close_leaving"}
    assert by_col["hunting"]["behaviour"] == "Hunting questions"
    assert by_col["hunting"]["median"] == 2.5 and by_col["hunting"]["direction"] == "Higher"
    assert by_col["close_leaving"]["behaviour"] == "Leaving closes"
    assert by_col["close_leaving"]["median"] == 3.5  # its own column's median, not hunting's 2.5
    assert by_col["close_leaving"]["direction"] == "Lower"
    assert out["n"] == 80 and out["positive"] == 40


def test_zero_heavy_counts_split_above_zero():
    values = pd.Series([0, 0, 0, 0, 0, 0, 1, 2, 3, 4])
    high, median = st.split_high(values)
    assert median == 0
    assert high.tolist() == [0, 0, 0, 0, 0, 0, 1, 1, 1, 1]


def test_split_falls_back_when_most_values_are_the_maximum():
    values = pd.Series([1, 1, 1, 1, 1, 1, 0, 0])
    high, median = st.split_high(values)
    assert median == 1
    assert high.tolist() == [1, 1, 1, 1, 1, 1, 0, 0]


def test_constant_behaviour_is_skipped():
    df = frame({"outcome": [1, 0] * 10})
    assert st.behaviour_outcome_test(df, "hunting") is None


def test_benjamini_hochberg_hand_worked():
    q = st.benjamini_hochberg([0.01, 0.04, 0.03, 0.2])
    assert q == pytest.approx([0.04, 0.04 * 4 / 3, 0.04 * 4 / 3, 0.2])


def test_mann_whitney_hand_worked():
    # U = 0 for complete separation of 3 vs 3: exact two-sided p = 2 / C(6, 3) = 0.1
    assert st.mann_whitney(pd.Series([1, 2, 3.0]), pd.Series([4, 5, 6.0])) == pytest.approx(0.1)
    assert st.mann_whitney(pd.Series([2, 2, 2.0]), pd.Series([2, 2, 2.0])) == 1.0
    assert st.mann_whitney(pd.Series([1, 2.0]), pd.Series([4, 5, 6.0])) is None


def test_comparison_finds_changed_behaviour_and_outcome_difference():
    s1 = frame({"hunting": [0] * 40, "outcome": [1] * 8 + [0] * 32})
    s2 = frame({"hunting": [3] * 40, "outcome": [1] * 24 + [0] * 16})
    out = st.run_comparison(s1, s2)
    diff = {r["column"]: r for r in out["diffs"]}["hunting"]
    assert diff["s1_mean"] == 0 and diff["s2_mean"] == 3 and diff["direction"] == "S2 higher"
    assert diff["p"] < 0.001
    assert (out["s1_rate"], out["s2_rate"]) == (20.0, 60.0)
    assert out["outcome_p"] < 0.01
    hunting = next(m for m in out["matrix"] if m["behaviour"] == "Hunting questions")
    assert hunting["interpretation"] == "Changed and matters"
    assert hunting["differs"] == "Yes: S1 < S2"
    assert (hunting["differs"], hunting["success_text"]) == ("Yes: S1 < S2", "Yes: S1 < S2")
    flat = st.run_comparison(s1, frame({"hunting": [3] * 40, "outcome": [1] * 8 + [0] * 32}))
    assert flat["matrix"][0]["interpretation"] == "Changed but no result impact"
    assert flat["matrix"][0]["success_text"] == "No: S1 \u2248 S2"
    assert st.run_comparison(s2, s1)["matrix"][0]["differs"] == "Yes: S1 > S2"
    assert all(m["differs"] == "No: S1 ≈ S2" for m in out["matrix"] if m["changed"] is False)
    assert "S2 shows different behaviours and better results" in out["interpretation"]


def test_matters_needs_success_to_differ_in_either_direction():
    # Pooled, more Hunting wins (S2 uses more and wins more). Same tool, but success equal: doesn't matter here
    s1 = frame({"hunting": [0] * 40, "outcome": [1] * 8 + [0] * 32})
    s2 = frame({"hunting": [3] * 40, "outcome": [1] * 24 + [0] * 16})
    hunting = st.run_comparison(s1, s2)["matrix"][0]
    assert hunting["interpretation"] == "Changed and matters"
    assert hunting["effective"] == "Yes: more use wins"
    # pooled, less Hunting wins; S1 uses more and wins less, so S2's lower use is the way that works
    a = frame({"hunting": [2] * 30 + [6] * 30, "outcome": [0] * 30 + [1] * 6 + [0] * 24})
    b = frame({"hunting": [0] * 30 + [1] * 30, "outcome": [1] * 12 + [0] * 18 + [1] * 30})
    row = next(m for m in st.run_comparison(a, b)["matrix"] if m["behaviour"] == "Hunting questions")
    assert row["use_cmp"] == ">" and row["success_cmp"] == "<"
    assert row["effective"] == "Yes: less use wins" and row["interpretation"] == "Changed and matters"
    # use and success both differ, but within and across samples Hunting is not linked to success
    e = frame({"hunting": [0] * 20 + [3] * 20, "outcome": ([1] * 4 + [0] * 16) * 2})
    f = frame({"hunting": [0] * 5 + [3] * 35, "outcome": [1] * 3 + [0] * 2 + [1] * 21 + [0] * 14})
    row = st.run_comparison(e, f)["matrix"][0]
    assert row["effective"] == "No" and row["use_cmp"] == "<" and row["success_cmp"] == "<"
    assert row["interpretation"] == "Changed, not linked to success" and not row["interpretation"].startswith("Changed and")
    # use changed, success the same: never "matters", even if the tool is linked overall
    c = frame({"hunting": [0] * 20 + [1] * 20, "outcome": [0] * 16 + [1] * 4 + [0] * 4 + [1] * 16})
    d = frame({"hunting": [2] * 20 + [5] * 20, "outcome": [0] * 16 + [1] * 4 + [0] * 4 + [1] * 16})
    row = next(m for m in st.run_comparison(c, d)["matrix"] if m["behaviour"] == "Hunting questions")
    assert row["success_cmp"] == "≈" and row["changed"] and not row["matters"]
    assert row["interpretation"] == "Changed but no result impact"


def test_enough_to_see_compares_expected_and_detectable_gaps():
    # Every S2 conversation is high-Hunting, no S1 one is: shift -1 x (60% - 20%) = -40 points expected.
    # Detectable at 80% confidence, 80% power, base 40%, 40 per sample: 2.123 x sqrt(.24 x .05) x 100 = 23.3
    s1 = frame({"hunting": [0] * 40, "outcome": [1] * 8 + [0] * 32})
    s2 = frame({"hunting": [3] * 40, "outcome": [1] * 24 + [0] * 16})
    out = st.run_comparison(s1, s2)
    assert out["needed"] == pytest.approx(23.25, abs=0.05)
    hunting = out["matrix"][0]
    assert hunting["expected"] == pytest.approx(-40.0)
    assert hunting["enough"] == "Yes: -40.0 pts expected, 23.3 needed"
    # a small shift in use: one in ten conversations moves to high use, too small to see
    t1 = frame({"hunting": [0] * 36 + [3] * 4, "outcome": [1] * 8 + [0] * 32})
    t2 = frame({"hunting": [0] * 32 + [3] * 8, "outcome": [1] * 8 + [0] * 32})
    row = next(m for m in st.run_comparison(t1, t2)["matrix"] if m["behaviour"] == "Hunting questions")
    assert row["enough"].startswith("No:") or row["enough"] == "—"


def test_confidence_never_rounds_up_to_100():
    assert st.confidence_pct(0.0041) == 99.6
    assert st.confidence_pct(0.00001) == 99.9
    assert st.confidence_pct(0.006) == 99 and st.confidence_pct(0.5) == 50


def test_no_change_but_result_differed():
    s1 = frame({"hunting": [0, 1, 2, 3] * 10, "outcome": [1] * 8 + [0] * 32})
    s2 = frame({"hunting": [0, 1, 2, 3] * 10, "outcome": [1] * 24 + [0] * 16})
    row = next(m for m in st.run_comparison(s1, s2)["matrix"] if m["behaviour"] == "Hunting questions")
    assert row["interpretation"] == "No change but result differed" and row["differs"] == "No: S1 \u2248 S2"
    assert row["success_text"] == "Yes: S1 < S2"



def test_comparison_rows_sort_by_category_then_strength():
    s1 = frame({"hunting": [0] * 40, "surface": [0] * 20 + [1] * 20, "outcome": [1] * 8 + [0] * 32})
    s2 = frame({"hunting": [3] * 40, "surface": [0] * 12 + [1] * 28, "outcome": [1] * 24 + [0] * 16})
    m = st.run_comparison(s1, s2, threshold=0.3)["matrix"]
    order = ["Changed and matters", "Changed, works against", "Changed, not linked to success",
             "Changed but no result impact", "No change but result differed", "Did not change meaningfully at all",
             "Too small to analyse"]
    ranks = [order.index(r["interpretation"]) for r in m]
    assert ranks == sorted(ranks)
    same = [r for r in m if r["interpretation"] == m[0]["interpretation"]]
    assert same[0]["behaviour"] == "Hunting questions"                         # strongest use difference first


def test_comparison_says_not_enough_data_for_rarely_used_tools():
    # Solo closes used in 2 of 80 conversations (under 10): no test can tell, so it isn't called "no change"
    s1 = frame({"hunting": [0] * 20 + [3] * 20, "close_solo": [1, 1] + [0] * 38, "outcome": [1, 0] * 20})
    s2 = frame({"hunting": [1] * 20 + [4] * 20, "close_solo": [0] * 40, "outcome": [0, 1] * 20})
    rows = {m["behaviour"]: m for m in st.run_comparison(s1, s2)["matrix"]}
    solo = rows["Solo closes"]
    assert solo["differs"] == "Not enough data" and solo["matters"] is None
    assert solo["interpretation"] == "Too small to analyse" and solo["used"] == 2
    assert solo["effective"] == "Too small"
    assert rows["Hunting questions"]["interpretation"] != "Too small to analyse"
    nine = frame({"close_solo": [1] * 9 + [0] * 71, "outcome": [1, 0] * 40})
    ten = frame({"close_solo": [1] * 10 + [0] * 70, "outcome": [1, 0] * 40})
    pick = lambda out: next(m for m in out["matrix"] if m["behaviour"] == "Solo closes")
    assert pick(st.run_comparison(nine[:40], nine[40:]))["interpretation"] == "Too small to analyse"
    assert pick(st.run_comparison(ten[:40], ten[40:]))["differs"] != "Not enough data"
    assert list(rows)[-1] == "Solo closes" or rows[list(rows)[-1]]["interpretation"] == "Too small to analyse"


def test_empty_sample_is_reported_not_called_no_difference():
    s1 = frame({"outcome": []})
    s2 = frame({"hunting": [0, 1, 2, 3], "outcome": [1, 0, 0, 1]})
    out = st.run_comparison(s1, s2)
    assert out["interpretation"].startswith("Sample 1 has no analysed calls")


def test_confidence_threshold_controls_findings():
    # Rob's Pull questions example: 10 of 43 high-use calls committed vs 6 of 48 low-use, p about 0.28
    pull = [30] * 43 + [10] * 48
    outcome = [1] * 10 + [0] * 33 + [1] * 6 + [0] * 42
    df = frame({"pull_questions": pull, "outcome": outcome})
    strict = st.run_behaviour_tests(df, threshold=0.20)
    loose = st.run_behaviour_tests(df, threshold=0.30)
    row = {r["column"]: r for r in strict["results"]}["pull_questions"]
    assert row["chi2"] == pytest.approx(1.14, abs=0.01) and row["confidence"] == 72
    assert row["high_rate"] == 23.3 and row["low_rate"] == 12.5
    assert strict["findings"] == []
    assert loose["findings"] == ["Success was more likely with more pull questions (23% vs 12%, 72% confidence)"]


def test_logistic_regression_matches_hand_worked_odds_ratio():
    # x = 1: 30 successes, 10 failures (75%); x = 0: 10 successes, 30 failures (25%).
    # Odds ratio = (30/10) / (10/30) = 9. LR = 2[(60 ln .75 + 20 ln .25) - 80 ln .5] = 20.93
    x = [1] * 40 + [0] * 40
    y = [1] * 30 + [0] * 10 + [1] * 10 + [0] * 30
    r = st.regression_for_tool(pd.DataFrame({"hunting": x, "outcome": y}), "hunting")
    assert r["odds_ratio"] == pytest.approx(9.0, abs=0.001)
    expected_lr = 2 * ((60 * math.log(0.75) + 20 * math.log(0.25)) - 80 * math.log(0.5))
    assert r["lr"] == pytest.approx(round(expected_lr, 2), abs=0.01)
    assert (r["pred_low"], r["pred_high"]) == (25.0, 75.0)
    assert r["direction"] == "Higher" and r["stable"]


def test_holding_call_length_constant_removes_a_length_only_effect():
    # Long calls succeed more, and the tool count just tracks call length (+0 or +1 at random-ish).
    rows = []
    for minutes, successes in ((2, 10), (20, 60)):
        for i in range(100):
            rows.append({"duration_s": minutes * 60, "hunting": minutes + (i % 2),
                         "outcome": 1 if (i // 2) < successes // 2 else 0})
    df = pd.DataFrame(rows)
    raw = st.regression_for_tool(df, "hunting")
    controlled = st.regression_for_tool(df, "hunting", control_length=True)
    assert raw["p"] < 0.001 and raw["odds_ratio"] > 1.05            # looks like the tool works
    assert controlled["odds_ratio"] == pytest.approx(1.0, abs=0.01)  # but not at the same call length
    assert controlled["p"] > 0.9


def _curve_data(rate_for):
    rows = []
    for uses in range(11):
        successes = round(40 * rate_for(uses))
        rows += [{"hunting": uses, "outcome": 1 if i < successes else 0} for i in range(40)]
    return pd.DataFrame(rows)


def test_curve_check_finds_a_sweet_spot():
    # Success peaks at 5 uses (80%) and falls to 20% at 0 and 10 uses: a straight line sees nothing.
    df = _curve_data(lambda u: 0.2 + 0.6 * math.exp(-((u - 5) / 2.5) ** 2))
    r = st.regression_for_tool(df, "hunting")
    assert r["odds_ratio"] == pytest.approx(1.0, abs=0.02) and r["p"] > 0.5   # straight line: no effect
    assert r["curve_p"] < 0.001 and r["curve_shape"] == "peaks"
    assert r["sweet_spot"] == pytest.approx(5.0, abs=0.2)
    middle = r["bins"][2]
    assert middle["actual"] > middle["predicted"] + 20                       # residuals: line under-predicts the middle
    assert r["bins"][0]["actual"] < r["bins"][0]["predicted"]                # and over-predicts the ends


def test_curve_check_reports_the_low_point_of_a_u_shape():
    # Rob's Hunting questions pattern: 35% at none, 19% at 1, 16% at 2, 27% at 3 (counts from the real run)
    rows = []
    for uses, n, rate in ((0, 297, 0.35), (1, 506, 0.19), (2, 309, 0.16), (3, 118, 0.27)):
        k = round(n * rate)
        rows += [{"hunting": uses, "outcome": 1 if i < k else 0} for i in range(n)]
    r = st.regression_for_tool(pd.DataFrame(rows), "hunting")
    assert r["odds_ratio"] < 1 and r["curve_shape"] == "dips" and r["curve_p"] < 0.001
    assert r["sweet_spot"] is None and 1.0 < r["low_point"] < 2.5


def test_curve_check_quiet_for_a_straight_line_effect():
    df = _curve_data(lambda u: 1 / (1 + math.exp(-(u - 5) * 0.5)))
    r = st.regression_for_tool(df, "hunting")
    assert r["p"] < 0.001 and r["odds_ratio"] > 1.5
    assert r["curve_p"] > 0.5 and r["sweet_spot"] is None
    assert all(abs(b["actual"] - b["predicted"]) < 6 for b in r["bins"])


def test_success_by_exact_number_of_uses():
    # 0 uses: 10 calls, 2 succeed; 1 use: 10 calls, 5 succeed; 2: 5 calls, 3 succeed; 6 and 9 uses: 2 calls, both succeed
    x = [0] * 10 + [1] * 10 + [2] * 5 + [6, 9]
    y = [1] * 2 + [0] * 8 + [1] * 5 + [0] * 5 + [1] * 3 + [0] * 2 + [1, 1]
    r = st.regression_for_tool(pd.DataFrame({"echo_count": x, "outcome": y}), "echo_count")
    counts = {b["label"]: (b["n"], b["actual"]) for b in r["by_count"]}
    assert counts == {"0": (10, 20.0), "1": (10, 50.0), "2": (5, 60.0), "3": (0, None), "4": (0, None),
                      "5+": (2, 100.0)}
    rates = pd.DataFrame({"echo_count": [v + 0.5 for v in x], "outcome": y})   # per-10-minute style values
    assert st.regression_for_tool(rates, "echo_count")["by_count"] is None


def test_high_count_tools_get_round_number_bands():
    rng = np.random.default_rng(3)
    x = rng.integers(0, 60, 500)                      # 0 to 59 uses; only about 8 zeros, so no zero band
    y = (rng.random(500) < 0.2 + x / 200).astype(int)
    r = st.regression_for_tool(pd.DataFrame({"pull_questions": x, "outcome": y}), "pull_questions")
    bands = r["by_range"]
    assert [b["label"] for b in bands] == ["0\u201315", "16\u201330", "31\u201345", "46\u201360", "61\u201375", "76+"]
    assert sum(b["n"] for b in bands) == 500           # every call is in a band
    low_count = st.regression_for_tool(pd.DataFrame({"echo_count": [0, 1, 2] * 20, "outcome": [0, 1, 1] * 20}),
                                       "echo_count")
    assert low_count["by_range"] is None               # the 0-5+ table is used instead


def test_zero_gets_its_own_band_when_common_enough():
    # Like real Pull questions: 49 zeros, median about 15, 90th percentile about 33
    x = np.array([0] * 49 + list(range(1, 41)) * 30, dtype=float)
    y = np.zeros(len(x))
    labels = [b["label"] for b in st.range_bands(x, y, y)]
    assert labels == ["0", "1\u201310", "11\u201320", "21\u201330", "31\u201340", "41+"]
    few_zeros = np.array([0] * 5 + list(range(1, 300)) * 3, dtype=float)   # like Pull statements: 5 zeros
    labels = [b["label"] for b in st.range_bands(few_zeros, np.zeros(len(few_zeros)), np.zeros(len(few_zeros)))]
    assert labels[0] == "0\u201360" and labels[1] == "61\u2013120"


def test_range_band_widths_and_open_last_band():
    y = np.zeros(200)
    x = np.arange(200) * 0.5                           # 0 to 99.5, 90th percentile about 90
    labels = [b["label"] for b in st.range_bands(x, y, y)]
    assert labels == ["0\u201320", "21\u201340", "41\u201360", "61\u201380", "81\u2013100", "101+"]
    assert sum(b["n"] for b in st.range_bands(x, y, y)) == 200   # half-values fall in a band too
    # the last band holds every call above the previous band, including extreme values
    x = np.array([0, 10, 20, 30, 40, 50, 1000, 5000, 99999] * 10, dtype=float)
    bands = st.range_bands(x, np.zeros(len(x)), np.zeros(len(x)))
    last_lower = int(bands[-1]["label"].rstrip("+"))
    assert bands[-1]["n"] == int((x >= last_lower).sum()) and sum(b["n"] for b in bands) == len(x)


def test_best_split_finds_twin_cohorts():
    # Pull-questions shape: about 14% success below 30 questions, about 60% at 30 or more
    rows = []
    for uses in range(0, 60, 2):
        rate = 0.14 if uses < 30 else 0.60
        rows += [{"pull_questions": uses, "outcome": 1 if i < round(50 * rate) else 0} for i in range(50)]
    r = st.regression_for_tool(pd.DataFrame(rows), "pull_questions")
    split = r["best_split"]
    assert split["at"] == 30 and split["below"] == 14.0 and split["above"] == 60.0
    assert split["n_below"] == 750 and split["n_above"] == 750


def test_rarely_repeated_tools_still_get_counts_and_a_used_view():
    # Solo-close shape: 1206 calls never use it, 24 use it once, none of those commit
    df = pd.DataFrame({"close_solo": [0] * 1206 + [1] * 24, "outcome": [1] * 277 + [0] * 929 + [0] * 24})
    r = st.regression_for_tool(df, "close_solo")
    assert "mostly_binary" not in r                                            # no automatic used-or-not view
    assert [(b["label"], b["n"], b["actual"]) for b in r["by_used"]] == [("None", 1206, 23.0), ("Used", 24, 0.0)]
    assert [b["label"] for b in st.chart_buckets(r) if b["n"]] == ["0", "1"]


def test_curve_labels_use_plain_wording():
    peak = _curve_data(lambda u: 0.2 + 0.6 * math.exp(-((u - 5) / 2.5) ** 2))
    assert st.regression_for_tool(peak, "hunting")["curve_label"] == "sweet spot \u2248 5"
    accelerating = _curve_data(lambda u: 0.1 + 0.8 * (u / 10) ** 3)
    r = st.regression_for_tool(accelerating, "hunting")
    assert r["curve_shape"] == "dips" and r["curve_label"] == "accelerates at higher use"


def test_three_questions_for_hunting():
    # Rob's Hunting data: 35% with none, 19% at 1, 16% at 2, 27% at 3
    rows = []
    for uses, n, rate in ((0, 297, 0.35), (1, 506, 0.19), (2, 309, 0.16), (3, 118, 0.27)):
        k = round(n * rate)
        rows += [{"hunting": uses, "outcome": 1 if i < k else 0} for i in range(n)]
    t = st.regression_for_tool(pd.DataFrame(rows), "hunting")["three"]
    assert t["did"]["none"] == 35.0 and round(t["did"]["used"]) == 19 and t["did"]["p"] < 0.001   # none does better
    assert t["did"]["n_none"] == 297 and t["did"]["n_used"] == 933
    assert t["spot"]["label"].startswith("sour spot") and t["spot"]["p"] < 0.05                 # dip among users
    dead = float(t["spot"]["label"].split("\u2248")[1])
    assert 1.2 < dead < 2.5


def test_three_questions_more_is_better_among_users_only():
    # Echo-like: none 18%, then rising with every extra use
    rows = []
    for uses, n, rate in ((0, 900, 0.18), (1, 200, 0.34), (2, 100, 0.43), (3, 60, 0.6), (4, 40, 0.7)):
        k = round(n * rate)
        rows += [{"echo_count": uses, "outcome": 1 if i < k else 0} for i in range(n)]
    t = st.regression_for_tool(pd.DataFrame(rows), "echo_count")["three"]
    assert t["did"]["used"] > t["did"]["none"]
    assert t["more"]["direction"] == "more is better" and t["more"]["odds_ratio"] > 1.3 and t["more"]["p"] < 0.001


def test_question_share_gets_percentage_bands_like_the_real_data():
    # Real spread: median about 12%, 5th percentile about 3%, 95th about 23%
    rng = np.random.default_rng(5)
    x = np.clip(rng.normal(12.5, 6, 1500), 0, 60)
    y = (rng.random(1500) < 0.15 + x / 100).astype(int)
    r = st.regression_for_tool(pd.DataFrame({"question_share": x, "outcome": y}), "question_share")
    assert r["is_ratio"] and r["by_count"] is None and r["three"] is None
    assert [b["label"] for b in r["by_range"]] == ["under 5%", "5\u201310%", "10\u201315%", "15\u201320%", "20\u201325%", "25%+"]
    assert sum(b["n"] for b in r["by_range"]) == 1500
    assert r["best_split"]["at_display"].endswith("%")


def test_step_uses_the_chosen_elbow_with_separate_lines():
    # Flat at about 12% up to 30 uses, then climbing steeply
    rows = []
    for uses in range(0, 60):
        rate = 0.12 if uses <= 30 else min(0.9, 0.12 + (uses - 30) * 0.025)
        rows += [{"pull_questions": uses, "outcome": 1 if i < round(40 * rate) else 0} for i in range(40)]
    df = pd.DataFrame(rows)
    assert st.regression_for_tool(df, "pull_questions")["step"] is None        # no elbow chosen: no step
    step = st.regression_for_tool(df, "pull_questions", elbow=30)["step"]
    assert step["elbow"] == 30.0 and step["chosen"]
    assert step["below"] == pytest.approx(1.0, abs=0.03) and step["above"] > 1.08 and step["p"] < 0.001
    # by graph column: 0 | 1-15 | 16-30 | 31-45 | 46-60 | 61+ ; after column 3 = elbow at 30
    r = st.regression_for_tool(df, "pull_questions")
    steps = {s["column"]: s for s in r["steps"]}                               # a step for every elbow column
    assert sorted(steps) == [1, 2, 3, 4]                                       # the 61+ column is empty
    assert steps[3]["after_label"] == "16\u201330" and steps[3]["elbow"] == 30.0
    assert steps[3]["values"][4] > steps[3]["values"][1]
    assert r["default_elbow"] == 3                                             # half the columns each side


def test_step_lines_can_jump_at_the_elbow():
    # Twin cohorts: flat 14% up to 30 uses, flat 55% above: separate intercepts capture the jump
    rows = []
    for uses in range(0, 60):
        rate = 0.14 if uses <= 30 else 0.55
        rows += [{"pull_questions": uses, "outcome": 1 if i < round(40 * rate) else 0} for i in range(40)]
    step = st.regression_for_tool(pd.DataFrame(rows), "pull_questions", elbow=30)["step"]
    assert step["at_elbow"] == pytest.approx(14, abs=2) and step["after_elbow"] == pytest.approx(55, abs=3)
    assert step["below"] == pytest.approx(1.0, abs=0.02) and step["above"] == pytest.approx(1.0, abs=0.02)


def test_run_regressions_covers_count_tools_only():
    df = frame({"hunting": [0, 1, 2, 3, 4] * 10, "outcome": [0, 0, 1, 1, 1] * 10})
    out = st.run_regressions(df)
    cols = {r["column"] for r in out["results"]}
    assert cols == {"hunting"}  # everything else is constant; yes/no tools are never included


def test_small_samples_warn():
    out = st.run_behaviour_tests(frame({"hunting": [0, 1, 2], "outcome": [1, 0, 0]}))
    assert any("only 3 records" in w for w in out["warnings"])
