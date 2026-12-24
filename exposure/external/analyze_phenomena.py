r"""Phenomenon-level screen for word-driven gains (implements exposure/external/PHENOMENON_PLAN.md).

Usage (WSL .venv):
  .venv/bin/python exposure/external/analyze_phenomena.py --part validate
  .venv/bin/python exposure/external/analyze_phenomena.py --part step1
  (--part step2 is added after the search log is committed)

Each part is run once (plan section 10). Outputs: results/exposure/external/phenomena/<part>.json and <part>_cells.csv.

Only exposure_pairs.csv.gz (margin, critical) is read per run; token ids are read once per family, to find
token-identical pairs and to check that every run of a family shares them (analyze_audit choice c8).
Accuracy = share of pairs with margin > 0 (analyze_audit). All gains are in points.
"""
import argparse, csv, gzip, itertools, json, sys
from collections import Counter
from pathlib import Path
import numpy as np, pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_generality as RG                                     # seed lists only

EXT = ROOT / "results/exposure/external"; GEN = EXT / "generality"; DOT = EXT / "generality_bosdot"
OUT = EXT / "phenomena"

# ---- phenomena (plan section 3). BLiMP: linguistics_term of the BLiMP data, commit 3e56b06f -------------------
BLIMP_GROUPS = {
    "anaphor_agreement": "anaphor_gender_agreement anaphor_number_agreement",
    "argument_structure": "causative drop_argument inchoative intransitive passive_1 passive_2 transitive",
    "binding": "principle_A_c_command principle_A_case_1 principle_A_case_2 principle_A_domain_1 principle_A_domain_2 "
               "principle_A_domain_3 principle_A_reconstruction",
    "control_raising": "existential_there_object_raising existential_there_subject_raising expletive_it_object_raising "
                       "tough_vs_raising_1 tough_vs_raising_2",
    "determiner_noun_agreement": "determiner_noun_agreement_1 determiner_noun_agreement_2 determiner_noun_agreement_irregular_1 "
                                 "determiner_noun_agreement_irregular_2 determiner_noun_agreement_with_adj_2 "
                                 "determiner_noun_agreement_with_adj_irregular_1 determiner_noun_agreement_with_adj_irregular_2 "
                                 "determiner_noun_agreement_with_adjective_1",
    "ellipsis": "ellipsis_n_bar_1 ellipsis_n_bar_2",
    "filler_gap_dependency": "wh_questions_object_gap wh_questions_subject_gap wh_questions_subject_gap_long_distance "
                             "wh_vs_that_no_gap wh_vs_that_no_gap_long_distance wh_vs_that_with_gap wh_vs_that_with_gap_long_distance",
    "irregular_forms": "irregular_past_participle_adjectives irregular_past_participle_verbs",
    "island_effects": "adjunct_island complex_NP_island coordinate_structure_constraint_complex_left_branch "
                      "coordinate_structure_constraint_object_extraction left_branch_island_echo_question "
                      "left_branch_island_simple_question sentential_subject_island wh_island",
    "npi_licensing": "matrix_question_npi_licensor_present npi_present_1 npi_present_2 only_npi_licensor_present only_npi_scope "
                     "sentential_negation_npi_licensor_present sentential_negation_npi_scope",
    "quantifiers": "existential_there_quantifiers_1 existential_there_quantifiers_2 superlative_quantifiers_1 superlative_quantifiers_2",
    "s-selection": "animate_subject_passive animate_subject_trans",
    "subject_verb_agreement": "distractor_agreement_relational_noun distractor_agreement_relative_clause "
                              "irregular_plural_subject_verb_agreement_1 irregular_plural_subject_verb_agreement_2 "
                              "regular_plural_subject_verb_agreement_1 regular_plural_subject_verb_agreement_2",
}


def phenomenon_of(bench, paradigm):
    if bench == "zorro": return "zorro/" + paradigm.rsplit("-", 1)[0]
    for g, ps in BLIMP_GROUPS.items():
        if paradigm in ps.split(): return "blimp/" + g
    raise SystemExit(f"blimp paradigm {paradigm} not in any group")


# ---- data -------------------------------------------------------------------------------------------------
ITEMS = json.load(open(ROOT / "exposure/items.json", encoding="utf-8"))["items"]
KEY = [f"{x['bench']}/{x['paradigm']}" for x in ITEMS]
PARS = sorted(set(KEY)); PID = np.array([PARS.index(k) for k in KEY]); NPAR = np.bincount(PID)
PHEN = sorted(set(phenomenon_of(*k.split("/", 1)) for k in PARS))
PAR2PH = np.array([PHEN.index(phenomenon_of(*k.split("/", 1))) for k in PARS])
assert len(PHEN) == 26 and len(PARS) == 90, (len(PHEN), len(PARS))
PAIR_IDS = np.array([x["pair_id"] for x in ITEMS])
_cache = {}


def run(d):
    d = str(d)
    if d not in _cache:
        df = pd.read_csv(Path(d) / "exposure_pairs.csv.gz")
        assert (df["pair_id"].values == PAIR_IDS).all(), f"{d}: pair order differs"
        _cache[d] = (df["margin"].values.astype(float), df["critical"].values.astype(float))
    return _cache[d]


def tokens(d):
    z = np.load(Path(d) / "exposure_tokens.npz")
    return z["good_ids"], z["bad_ids"], z["good_len"], z["bad_len"]


def family_ties(dirs):
    """Token-identical share per paradigm; refuses a family whose runs do not share token ids."""
    ref = tokens(dirs[0])
    for d in dirs[1:]:
        t = tokens(d)
        if not all(np.array_equal(a, b) for a, b in zip(ref, t)):
            raise SystemExit(f"{d}: token ids differ from {dirs[0]}")
    g, b, gl, bl = ref
    G = np.split(g, np.cumsum(gl)[:-1]); B = np.split(b, np.cumsum(bl)[:-1])
    tie = np.array([Counter(x.tolist()) == Counter(y.tolist()) for x, y in zip(G, B)])
    return np.bincount(PID, weights=tie) / NPAR


def par_acc(m): return np.bincount(PID, weights=(m > 0)) / NPAR          # per-paradigm accuracy


def ph_mean(v):                                                          # unweighted mean over a phenomenon's paradigms
    return np.array([v[PAR2PH == i].mean() for i in range(len(PHEN))])


def as_list(x): return x if isinstance(x, list) else [x]


def compare(P, B):
    """P, B: lists matched by seed; an element may be a list of runs (averaged). Returns per-seed paradigm arrays."""
    assert len(P) == len(B)
    act, exf, rest = [], [], []
    for p, b in zip(P, B):
        a_s, e_s, r_s = [], [], []
        for pd_ in as_list(p):
            mp, cp = run(pd_)
            for bd in as_list(b):
                mb, cb = run(bd)
                ab = par_acc(mb)
                a_s.append(par_acc(mp) - ab)
                e_s.append(par_acc(mb - cb + cp) - ab)
                r_s.append(par_acc(mp - cp) - par_acc(mb - cb))
        act.append(np.mean(a_s, 0)); exf.append(np.mean(e_s, 0)); rest.append(np.mean(r_s, 0))
    return np.array(act) * 100, np.array(exf) * 100, np.array(rest) * 100


def tci(x):
    x = np.asarray(x, float); n = len(x)
    if n < 2: return [float("nan")] * 2
    h = stats.t.ppf(0.975, n - 1) * x.std(ddof=1) / np.sqrt(n)
    return [float(x.mean() - h), float(x.mean() + h)]


def phen_table(P, B, tie_share):
    act, exf, rest = compare(P, B)
    ph_seed = np.array([ph_mean(a) for a in act])                      # seeds x phenomena
    oo = tie_share >= 0.99
    out = {}
    for i, ph in enumerate(PHEN):
        sel = PAR2PH == i
        oo_sel = sel & oo
        out[ph] = {"gain": float(ph_seed[:, i].mean()), "seed_ci": tci(ph_seed[:, i]) if len(P) >= 3 else None,
                   "per_seed": ph_seed[:, i].round(3).tolist(),
                   "exchange": float(ph_mean(exf.mean(0))[i]), "remainder": float(ph_mean(rest.mean(0))[i]),
                   "order_only": float(act.mean(0)[oo_sel].mean()) if oo_sel.any() else None,
                   "n_paradigms": int(sel.sum()), "n_order_only": int(oo_sel.sum()),
                   "per_paradigm": {PARS[k]: round(float(act.mean(0)[k]), 2) for k in np.where(sel)[0]}}
    return out


def classify(c, n_seeds, null_max=None):
    g = c["gain"]
    a = g >= 2
    b = True if n_seeds < 3 else bool(c["seed_ci"][0] > 0)
    w1 = bool(np.sign(c["exchange"]) == np.sign(g) and abs(c["exchange"]) >= 0.5 * abs(g))
    w2 = bool(c["remainder"] < 0.5 * g)
    cls = "word-driven" if (w1 and w2) else "not word-driven" if not (w1 or w2) else "mixed"
    res = {"a": bool(a), "b": b, "W1": w1, "W2": w2, "class_if_candidate": cls}
    if null_max is None:
        res["c"] = None; res["candidate"] = bool(a and b)              # null cells and one-seed families
    else:
        res["c"] = bool(g > null_max); res["candidate"] = bool(a and b and res["c"])
    res["status"] = cls if res["candidate"] else "not a candidate"
    return res


def null_splits(base, kind):
    n = len(base)
    if kind == "pairs":                                                  # ordered pairs, one seed per side
        return [([base[i]], [base[j]]) for i, j in itertools.permutations(range(n), 2)]
    k = {"5v5": 5, "4v4": 4, "3v3": 3}[kind]
    out = []
    for g in itertools.combinations(range(n), k):
        rest = [i for i in range(n) if i not in g]
        for h in itertools.combinations(rest, k):
            out.append(([base[i] for i in g], [base[i] for i in h]))
    return out


def random_splits(base, k, n, seed=0):
    rng = np.random.default_rng(seed); out = []
    for _ in range(n):
        p = rng.permutation(len(base)); out.append(([base[i] for i in p[:k]], [base[i] for i in p[k:2 * k]]))
    return out


def null_summary(splits, tie_share):
    """Per phenomenon: max gain over null comparisons, plus the null cells screened by (a), (b) and classified."""
    gains = {ph: [] for ph in PHEN}; cells = []
    for P, B in splits:
        t = phen_table(P, B, tie_share)
        for ph, c in t.items():
            gains[ph].append(c["gain"])
            cl = classify(c, len(P)); cells.append(cl["status"])
    return {"n_comparisons": len(splits), "max_gain": {ph: float(max(v)) for ph, v in gains.items()},
            "cells": dict(Counter(cells)), "n_cells": len(cells),
            "false_alarm_rate": Counter(cells)["word-driven"] / len(cells)}


def screen(name, P, B, tie_share, null):
    t = phen_table(P, B, tie_share); rows = []
    for ph, c in t.items():
        nm = None if null is None else null["max_gain"][ph]
        cl = classify(c, len(P), nm)
        if null is None and cl["candidate"]: cl["status"] = "one seed, not classified"
        c.update(cl); c["null_max"] = nm
        rows.append({"comparison": name, "phenomenon": ph, "n_seeds": len(P), **{k: c[k] for k in
                     ("gain", "exchange", "remainder", "order_only", "null_max", "a", "b", "c", "W1", "W2", "status")},
                     "seed_ci": c["seed_ci"]})
    return t, rows


# ---- validation (plan section 6) --------------------------------------------------------------------------
S8 = list(range(2101, 2109))
P1 = ROOT / "results/phase1_direct"; NG = ROOT / "results/nudge/grid"


def validate():
    base8 = [str(P1 / f"50pct_baseline_seed_{s}") for s in S8]
    base20 = base8 + [str(NG / f"baseline_seed_{s}") for s in range(2109, 2121)]
    real = [str(P1 / f"50pct_real_lambda_0.5_seed_{s}") for s in S8]
    shuf = [[str(P1 / f"50pct_random_lex{l}_lambda_0.5_seed_{s}") for l in (2026, 31415, 99)] for s in S8]
    top = [str(NG / f"that_N_lambda_0.003_seed_{s}") for s in range(2101, 2121)]
    bench = [str(NG / f"benchtuned_ANY_seed_{s}") for s in S8]
    allruns = base20 + real + [x for s in shuf for x in s] + top + bench
    ties = family_ties(allruns)
    n8 = null_summary(null_splits(base8, "4v4"), ties)
    n20 = null_summary(random_splits(base20, 10, 1000, 0), ties)
    res, rows = {"nulls": {"base8_4v4": {k: v for k, v in n8.items()}, "base20_10v10": n20}}, []
    for name, P, B, nl in [("V1", real, shuf, n8), ("V2", top, base20, n20), ("V3", bench, base8, n8)]:
        t, r = screen(name, P, B, ties, nl); res[name] = t; rows += r
    deciding = {"V1": "zorro/filler-gap", "V2": "zorro/filler-gap"}
    res["validated"] = all(res[v][ph]["status"] == "word-driven" for v, ph in deciding.items())
    res["deciding"] = {v: {"phenomenon": ph, **{k: res[v][ph][k] for k in ("gain", "exchange", "remainder", "null_max", "status")}}
                       for v, ph in deciding.items()}
    res["reported"] = {f"{v}:{ph}": {k: res[v][ph][k] for k in ("gain", "exchange", "remainder", "null_max", "status")}
                       for v, ph in [("V2", "blimp/filler_gap_dependency"), ("V3", "blimp/npi_licensing"), ("V3", "zorro/npi_licensing")]}
    return res, rows


# ---- step 1 (plan section 7) ------------------------------------------------------------------------------
def step1():
    e = lambda n: str(EXT / n); g = lambda n: str(GEN / n)
    res, rows, nulls = {"comparisons": {}}, [], {}
    fams = {}
    # Momen: one seed per side, no null
    for nm, p, b in [("M1", "structformer_s1_final_with_pos", "transformer_base_final_2"),
                     ("M2", "structformer_s2_final_with_pos", "transformer_base_final_2"),
                     ("M3", "sf_babylm_1", "tf_babylm_1"), ("M4", "sf_ip_babylm_1", "tf_babylm_1")]:
        fams[nm] = ([e(p)], [e(b)], None, None)
    # Yang
    yb1 = [e(f"linear_only_chunk_{k}") for k in (0, 96, 128)]; yb2 = [e(f"linear_only_{k}") for k in (0, 96, 128)]
    fams["Y1"] = ([e(f"linear_dyck_chunk_{k}") for k in (0, 96, 128)], yb1, "Y1", (yb1, "pairs"))
    fams["Y2"] = ([e(f"TPT_10Mf_{k}") for k in (96, 128)], [e(f"linear_only_{k}") for k in (96, 128)], "Y2", (yb2, "pairs"))
    # PP
    pp = lambda arm: [g(f"pp_{arm}_s{s}") for s in RG.PP_SEEDS]
    ppb = pp("baseline")
    for nm, P, B in [("PP1", pp("shuffle_dyck_steps500"), ppb), ("PP2", pp("control_shuffle_dyck_steps500"), ppb),
                     ("PP3", pp("shuffle_dyck_steps500"), pp("control_shuffle_dyck_steps500"))] + \
                    [(f"PP{4+i}", pp(a), ppb) for i, a in enumerate(["random_numbers_steps500", "nca_steps500", "music_steps500", "c4_ppt_steps500"])]:
        fams[nm] = (P, B, "PP", (ppb, "pairs"))
    # FM1, both context tokens
    s9 = list(RG.FM10["mask"]); s10 = list(RG.FM10["nomask"])
    for nm, root in [("FM1", GEN), ("FM1_dot", DOT)]:
        b10 = [str(root / f"fm10_nomask_s{s}") for s in s10]
        fams[nm] = ([str(root / f"fm10_mask_s{s}") for s in s9], [str(root / f"fm10_nomask_s{s}") for s in s9], nm, (b10, "5v5"))
    # ST
    stb = [g(f"st_Baseline_s{s}") for s in RG.ST_SEEDS]
    for i, m in enumerate(RG.ST_METHODS[1:]):
        fams[f"ST{i+1}"] = ([g(f"st_{m}_s{s}") for s in RG.ST_SEEDS], stb, "ST", (stb, "3v3"))

    ties_by_null = {}
    for nm, (P, B, nkey, nspec) in fams.items():
        flat = [x for x in P + B]
        tk = nkey or nm
        if tk not in ties_by_null:
            members = flat + (nspec[0] if nspec else [])
            if nkey in ("PP", "ST"):                                   # whole family shares one tokenizer
                members = sorted({x for v in fams.values() if v[2] == nkey for x in v[0] + v[1]})
            ties_by_null[tk] = family_ties(sorted(set(members)))
        else:
            family_ties([ *P[:1], *B[:1], *([nspec[0][0]] if nspec else [])])  # same-tokenizer check only
        ties = ties_by_null[tk]
        if nspec and nkey not in nulls:
            nulls[nkey] = null_summary(null_splits(*nspec), ties)
        t, r = screen(nm, P, B, ties, nulls[nkey] if nspec else None)
        res["comparisons"][nm] = t; rows += r
        print(nm, Counter(x["status"] for x in r))
    res["nulls"] = nulls
    tot = Counter(x["status"] for x in rows if not x["comparison"].endswith("_dot"))
    res["summary"] = {"cells": dict(tot), "n_cells": sum(tot.values()),
                      "null_false_alarm_rate_overall": sum(n["cells"].get("word-driven", 0) for n in nulls.values() if True)
                      / sum(n["n_cells"] for n in nulls.values()),
                      "candidates": [{k: x[k] for k in ("comparison", "phenomenon", "gain", "exchange", "remainder", "null_max", "status")}
                                     for x in rows if x["status"] not in ("not a candidate",)]}
    return res, rows


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--part", required=True, choices=["validate", "step1"])
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    out_json = OUT / f"{a.part}.json"
    if out_json.exists(): raise SystemExit(f"{out_json} exists: one look per part (plan section 10)")
    res, rows = validate() if a.part == "validate" else step1()
    res["plan"] = "exposure/external/PHENOMENON_PLAN.md"
    json.dump(res, open(out_json, "w"), indent=1, default=float)
    pd.DataFrame(rows).to_csv(OUT / f"{a.part}_cells.csv", index=False)
    if a.part == "validate":
        print(json.dumps({"validated": res["validated"], "deciding": res["deciding"], "reported": res["reported"],
                          "false_alarm": {k: v["false_alarm_rate"] for k, v in res["nulls"].items()}}, indent=1, default=float))
    else:
        print(json.dumps(res["summary"], indent=1, default=float))


if __name__ == "__main__":
    main()
