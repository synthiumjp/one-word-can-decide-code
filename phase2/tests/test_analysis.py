"""
Tests for phase2/analyze_phase2.py on synthetic results with known effects.
Run from the repo root:  python -m pytest phase2/tests -q
"""
import json, subprocess, sys
from pathlib import Path
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "phase2" / "analyze_phase2.py"
PHEN = ["agreement_determiner_noun", "agreement_subject_verb", "filler", "island", "case"]
OBJ, SUBJ = "filler-gap-wh_question_object", "filler-gap-wh_question_subject"


def write_run(d, meta, obj_acc, subj_acc, term, that_lp, wh_lp, rng, bom=False):
    d.mkdir(parents=True)
    filler = (obj_acc + subj_acc) / 2
    z = {"overall_accuracy": 0.64 + rng.normal(0, 0.01),
         "paradigm_results": [{"paradigm": OBJ, "accuracy": obj_acc}, {"paradigm": SUBJ, "accuracy": subj_acc}],
         "phenomenon_results": {p: {"accuracy": (filler if p == "filler" else 0.6 + rng.normal(0, 0.02))} for p in PHEN}}
    (d / "zorro_eval.json").write_text(json.dumps(z))
    text = json.dumps(meta)
    (d / "run_meta.json").write_text(("﻿" + text) if bom else text, encoding="utf-8")
    return {"object": {"one_token_term": term, "that_logprob": that_lp, "wh_logprob": wh_lp, "rest_of_margin": 0.1},
            "subject": {"one_token_term": term + 2, "that_logprob": that_lp, "wh_logprob": wh_lp - 2},
            "matches_zorro_eval": True}


def build(tmp, s1_gap, t_effect, w_effect, mode=None, seed=0, drop=()):
    rng = np.random.default_rng(seed)
    p1, p2 = tmp / "phase1_direct", tmp / "phase2"
    (p2 / "phase1_one_token").mkdir(parents=True)
    for s in range(2101, 2109):
        base = rng.normal(0, 0.05)
        for cond, name, lex, acc, term in (
                [("baseline", f"50pct_baseline_seed_{s}", "none", 0.69, 1.2),
                 ("real_grammar", f"50pct_real_lambda_0.5_seed_{s}", "real", 0.78, 2.0)] +
                [("random_grammar", f"50pct_random_lex{i}_lambda_0.5_seed_{s}", i, 0.63, 0.8) for i in ("99", "2026", "31415")]):
            ot = write_run(p1 / name, {"condition": cond, "lexicon_id": lex, "data_frac": 50, "seed": s},
                           acc + base, 0.95, term + rng.normal(0, 0.3), -5.0, -6.5, rng)
            (p2 / "phase1_one_token" / f"{name}.json").write_text(json.dumps(ot))
        write_run(p1 / f"25pct_baseline_seed_{s}", {"condition": "baseline", "lexicon_id": "none", "data_frac": 25, "seed": s},
                  0.5, 0.9, 0.0, -5, -5, rng)
        for arm, name, lex, acc in ([("real_fixed", f"50pct_real_fixed_seed_{s}", "real", 0.70 + s1_gap)] +
                                    [("random_fixed", f"50pct_random_fixed_lex{i}_seed_{s}", i, 0.70) for i in ("99", "2026", "31415")]):
            if name in drop:
                continue
            ot = write_run(p2 / name, {"arm": arm, "lexicon_id": lex, "unary_mode": "correct", "stage": 1, "seed": s},
                           acc + base + rng.normal(0, 0.03), 0.95, 1.5 + rng.normal(0, 0.3), -5, -6.5, rng, bom=True)
            (p2 / name / "one_token.json").write_text(json.dumps(ot))
    if mode:
        for s in range(2101, 2121):
            noise = rng.normal(0, 0.4)
            for arm, lex, dthat, dwh in (("P", "it_comp", 0.0, 0.0), ("T", "that_comp", -t_effect, 0.0),
                                         ("W", "what_pro", 0.0, w_effect), ("R", "real", 0.0, 0.0)):
                name = f"50pct_{arm}_{lex}_{mode}_seed_{s}"
                if name in drop:
                    continue
                that_lp = -5.0 + dthat + noise + rng.normal(0, 0.3); wh_lp = -6.5 + dwh + rng.normal(0, 0.3)
                term = that_lp - wh_lp
                ot = write_run(p2 / name, {"arm": arm, "lexicon_id": lex, "unary_mode": mode, "stage": 2, "seed": s},
                               min(0.99, max(0.01, 0.55 + 0.12 * term + rng.normal(0, 0.03))), 0.95, term, that_lp, wh_lp, rng)
                (p2 / name / "one_token.json").write_text(json.dumps(ot))
    return p1, p2


def run(p1, p2, stage, *extra):
    r = subprocess.run([sys.executable, str(SCRIPT), "--stage", str(stage), "--results-dir", str(p2),
                        "--phase1-dir", str(p1), *extra], capture_output=True, text=True)
    return r


def test_stage1_supported_selects_correct_mode(tmp_path):
    p1, p2 = build(tmp_path, s1_gap=0.08, t_effect=0, w_effect=0)
    r = run(p1, p2, 1); assert r.returncode == 0, r.stderr
    d = json.loads((p2 / "stage1_decision.json").read_text())
    assert d["S1_supported"] is True and d["stage2_unary_mode"] == "correct"
    a = json.loads((p2 / "analysis_stage1.json").read_text())
    c = a["S1_filler_real_fixed_gt_random_fixed"]
    assert c["n"] == 8 and 3.0 < c["mean"] < 5.0          # pooled filler: half of the 8-point object gap
    assert c["ci95_t"][0] < c["mean"] < c["ci95_t"][1]


def test_stage1_null_selects_legacy_mode(tmp_path):
    p1, p2 = build(tmp_path, s1_gap=0.0, t_effect=0, w_effect=0)
    assert run(p1, p2, 1).returncode == 0
    d = json.loads((p2 / "stage1_decision.json").read_text())
    assert d["S1_supported"] is False and d["stage2_unary_mode"] == "legacy"


def test_incomplete_grid_is_refused_and_writes_no_decision(tmp_path):
    p1, p2 = build(tmp_path, 0.08, 0, 0, drop={"50pct_real_fixed_seed_2103"})
    r = run(p1, p2, 1)
    assert r.returncode != 0 and not (p2 / "stage1_decision.json").exists()
    r = run(p1, p2, 1, "--allow-incomplete")
    assert r.returncode == 0 and not (p2 / "stage1_decision.json").exists()


@pytest.mark.parametrize("mode", ["correct", "legacy"])
def test_stage2_recovers_planted_effects(tmp_path, mode):
    p1, p2 = build(tmp_path, s1_gap=0.08 if mode == "correct" else 0.0, t_effect=0.6, w_effect=0.5, mode=mode)
    assert run(p1, p2, 1).returncode == 0
    r = run(p1, p2, 2); assert r.returncode == 0, r.stderr
    a = json.loads((p2 / "analysis_stage2.json").read_text())
    assert a["scoring_mode"] == mode
    h1 = a["H1_term_T_lt_R"]
    assert h1["n"] == 20 and h1["alternative"] == "less" and -1.3 < h1["mean"] < -0.2 and h1["supported"] is True
    assert any(k.startswith("R - earlier") for k in a["descriptive"])
    assert a["H2_term_W_lt_R"]["mean"] < 0
    assert a["H3_term_T_lt_P"]["n"] == 20 and -0.9 < a["H3_term_T_lt_P"]["mean"] < -0.3 and a["H3_term_T_lt_P"]["supported"] is True
    assert a["H4_object_acc_T_lt_R"]["mean"] < 0
    d = a["descriptive"]
    assert d["W - R, log p(what)   [higher]"]["mean"] > 0.2
    assert d["P - R, one-token term"]["status"] in ("inert", "inconclusive", "active")
    assert d["T - R, log p(what)   [unchanged]"]["status"] in ("inert", "inconclusive", "active")
    json.loads((p2 / "analysis_stage2.json").read_text(), parse_constant=lambda c: (_ for _ in ()).throw(ValueError(c)))


def test_stage2_null_is_not_supported(tmp_path):
    p1, p2 = build(tmp_path, 0.08, t_effect=0.0, w_effect=0.0, mode="correct", seed=3)
    assert run(p1, p2, 1).returncode == 0 and run(p1, p2, 2).returncode == 0
    a = json.loads((p2 / "analysis_stage2.json").read_text())
    assert a["H3_term_T_lt_P"]["p"] > 0.05 and a["H3_term_T_lt_P"]["supported"] is False
    assert a["H1_term_T_lt_R"]["supported"] is False


def test_stage2_refuses_runs_in_the_wrong_mode(tmp_path):
    p1, p2 = build(tmp_path, 0.08, 0.6, 0.5, mode="legacy")       # stage 1 will select "correct"
    assert run(p1, p2, 1).returncode == 0
    r = run(p1, p2, 2, "--allow-incomplete")
    assert r.returncode != 0


def test_holm_and_one_sided_p_values():
    sys.path.insert(0, str(ROOT / "phase2"))
    import analyze_phase2 as ap
    import pandas as pd
    from scipy import stats
    adj = ap.holm({"a": 0.01, "b": 0.04, "c": 0.03})
    assert abs(adj["a"] - 0.03) < 1e-12 and abs(adj["c"] - 0.06) < 1e-12 and abs(adj["b"] - 0.06) < 1e-12
    a = pd.Series([1.0, 2.0, 3.0, 4.5], index=[1, 2, 3, 4]); b = pd.Series([1.5, 2.1, 3.9, 4.4, 9.0], index=[1, 2, 3, 4, 5])
    c = ap.contrast(a, b, "less")
    t, p = stats.ttest_rel(a.values, b.loc[[1, 2, 3, 4]].values, alternative="less")
    assert c["n"] == 4 and abs(c["t"] - t) < 1e-9 and abs(c["p"] - p) < 1e-9


def test_excluded_run_still_allows_a_decision_and_drops_only_that_seed(tmp_path):
    p1, p2 = build(tmp_path, 0.08, 0, 0, drop={"50pct_random_fixed_lex99_seed_2104"})
    assert run(p1, p2, 1).returncode != 0
    (p2 / "excluded_runs.txt").write_text("# failed twice\n50pct_random_fixed_lex99_seed_2104\n")
    assert run(p1, p2, 1).returncode != 0                 # not accepted without two logged failures
    (p2 / "grid_log.txt").write_text(
        "[2026-12-01 10:00:00]   FAILED 50pct_random_fixed_lex99_seed_2104 : training (exit 1, 3 min). See train.log\n"
        "[2026-12-01 12:00:00]   FAILED 50pct_random_fixed_lex99_seed_2104 : training (exit 1, 3 min). See train.log\n")
    r = run(p1, p2, 1); assert r.returncode == 0, r.stderr
    d = json.loads((p2 / "stage1_decision.json").read_text())
    assert d["excluded_runs"] == ["50pct_random_fixed_lex99_seed_2104"]
    a = json.loads((p2 / "analysis_stage1.json").read_text())
    c = a["S1_filler_real_fixed_gt_random_fixed"]
    assert c["n"] == 7 and 2104 not in c["seeds"]        # a seed with two of three lexicons does not count


def test_decision_file_is_never_overwritten_with_a_different_mode(tmp_path):
    p1, p2 = build(tmp_path, 0.08, 0, 0)
    assert run(p1, p2, 1).returncode == 0
    assert run(p1, p2, 1).returncode == 0                # same result: fine, file untouched
    (p2 / "stage1_decision.json").write_text(json.dumps({"stage2_unary_mode": "legacy"}))
    assert run(p1, p2, 1).returncode != 0
    assert json.loads((p2 / "stage1_decision.json").read_text())["stage2_unary_mode"] == "legacy"


def test_listing_a_finished_run_as_excluded_is_refused(tmp_path):
    p1, p2 = build(tmp_path, 0.08, 0, 0)
    (p2 / "excluded_runs.txt").write_text("50pct_real_fixed_seed_2101\n")
    assert run(p1, p2, 1).returncode != 0


def test_stage2_uses_only_new_R_runs_and_refuses_unplanned_runs(tmp_path):
    p1, p2 = build(tmp_path, 0.08, 0.6, 0.5, mode="correct", drop={"50pct_R_real_correct_seed_2105"})
    assert run(p1, p2, 1).returncode == 0
    assert run(p1, p2, 2).returncode != 0                  # the stage 1 real run is not a substitute
    r = run(p1, p2, 2, "--allow-incomplete"); assert r.returncode == 0, r.stderr
    a = json.loads((p2 / "analysis_stage2.json").read_text())
    assert a["H1_term_T_lt_R"]["n"] == 19 and 2105 not in a["H1_term_T_lt_R"]["seeds"]
