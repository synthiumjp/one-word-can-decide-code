r"""Phase 4 audit analysis (implements exposure/external/AUDIT_PLAN.md exactly; see "Choices" below).

Usage (Windows python 3.12 has numpy/scipy/pandas/matplotlib/tokenizers/transformers):
  py -3.12 exposure/external/analyze_audit.py                  # in-house check only (our 50% models as a "pair")
  py -3.12 exposure/external/analyze_audit.py --external       # the external pairs of the plan (run by the orchestrator)
  py -3.12 exposure/external/analyze_audit.py --external --only M1 M3
  py -3.12 exposure/external/analyze_audit.py --build-unigram momen2023 momen2024 yang

Outputs: results/exposure/external/audit.json, audit_per_paradigm.csv, audit_exchange.png (--external);
         results/exposure/external/inhouse_check/{audit.json,audit_per_paradigm.csv,audit_exchange.png} (in-house).

Per pair (P structural, B baseline; run lists are matched by position = seed; seeds averaged):
  D1 per-paradigm dAcc; overall BLiMP, Zorro, and BLiMP+Zorro dAcc (pooled over pairs of items)
  D2 exchange: acc(margin_B - crit_B + crit_P) - acc_B (as analyze_exposure.py P1); unfitted R2 of actual on it
     over critical-token paradigms and over all paradigms (paradigm classes from results/exposure/paradigm_index.csv)
  D3 frequency alignment: mean dAcc signed by unigram direction over paradigms with unigram acc >= .95 or <= .05
  D4 order-only dAcc: mean dAcc over paradigms with >= 99% of pairs token-multiset ties under the tokenizer
  D5 overall dAcc scoring by rest (margin - critical) and by SLOR (margin - unigram log-prob sum difference)
Classification exactly as plan section 5.

Choices where the plan is ambiguous (also written into audit.json["choices"]):
  c1 exchange direction: primary = forward only (B's margin with P's critical term; as P1). Reverse (P's margin with B's
     critical, sign flipped) and their mean are reported as d_acc_exchange_reverse / _sym, not used for A1.
  c2 overall gain = pooled over all 26,400 pairs (not paradigm-mean), mean over seeds, in points. Paradigm-mean also given.
  c3 critical-token / other classes: text-level classes of paradigm_index.csv (same as analyze_exposure.py), not re-derived
     per tokenizer. D4 uses the token-level tie share (>= 0.99) per tokenizer.
  c4 D3 CI: t-interval over seeds of the per-seed D3 if >= 3 seed pairs, else t-interval over paradigms.
     A2 = D3 > 0 and CI lower bound > 0.
  c5 A3 and the structural criterion use the rest-scored gain (not SLOR). SLOR gain is reported.
  c6 R2 is NaN if < 3 paradigms in the set; A1 then fails. D4 NaN (no order-only paradigms) -> that criterion fails.
  c7 unigram accuracy per paradigm: mean(u>0) + 0.5*mean(u==0), u = sum log-unigram of good - bad (all tokens).
  c8 P and B must share token ids for every sentence (same tokenizer); otherwise the pair is refused.
"""
import argparse, csv, gzip, json, os, sys
from collections import Counter
from pathlib import Path
import numpy as np, pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parent.parent.parent
EXT = ROOT / "results" / "exposure" / "external"
UNI = EXT / "unigram"
INH_UNI = ROOT / "results/exposure/robustness/unigram_50pct.npz"

# ---------------- pair table ---------------------------------------------------------------------------------
# P/B: lists of run directory names under results/exposure/external (matched by position). None = not yet scored.
def _ext(names): return [str(EXT / n) for n in names]
PAIRS = {
    "M1": {"P": _ext(["structformer_s1_final_with_pos"]), "B": _ext(["transformer_base_final_2"]),
           "tokenizer": "omarmomen/transformer_base_final_2", "unigram": "momen2023"},
    "M2": {"P": _ext(["structformer_s2_final_with_pos"]), "B": _ext(["transformer_base_final_2"]),
           "tokenizer": "omarmomen/transformer_base_final_2", "unigram": "momen2023"},
    "M3": {"P": _ext(["sf_babylm_1"]), "B": _ext(["tf_babylm_1"]),
           "tokenizer": "omarmomen/tf_babylm_1", "unigram": "momen2024"},
    "M4": {"P": _ext(["sf_ip_babylm_1"]), "B": _ext(["tf_babylm_1"]),
           "tokenizer": "omarmomen/tf_babylm_1", "unigram": "momen2024"},
    "Y1": {"P": _ext([f"linear_dyck_chunk_{k}" for k in (0, 96, 128)]), "B": _ext([f"linear_only_chunk_{k}" for k in (0, 96, 128)]),
           "tokenizer": "xiulinyang/linear_only_chunk_0", "unigram": "yang"},
    "Y2": {"P": _ext([f"TPT_10Mf_{k}" for k in (96, 128)]), "B": _ext([f"linear_only_{k}" for k in (96, 128)]),   # AUDIT_DEVIATIONS D1
           "tokenizer": "xiulinyang/linear_only_chunk_0", "unigram": "yang"},
    # excluded, AUDIT_DEVIATIONS.md D3 (Mita: >5 points off the paper) and D4 (R&B positive control: fails validation)
    "Mita_Dyck": {"P": None, "B": None, "status": "excluded (AUDIT_DEVIATIONS D3)", "secondary": True},
    "Mita_MPstruct": {"P": None, "B": None, "status": "excluded (AUDIT_DEVIATIONS D3)", "secondary": True},
    "Mita_BCC": {"P": None, "B": None, "status": "excluded (AUDIT_DEVIATIONS D3)", "secondary": True},
    "PC_targeted_vs_random": {"P": None, "B": None, "status": "excluded; replaced by nudge-study arms (AUDIT_DEVIATIONS D4)",
                              "positive_control": True},
}
SEEDS_INHOUSE = list(range(2101, 2109))


def inhouse_dirs(pattern):
    out = []
    for s in SEEDS_INHOUSE:
        c = [d for base in ("results/phase1_direct", "results/phase2") for d in [ROOT / base / pattern.format(s=s)] if d.exists()]
        out.append(str(c[0]))
    return out


def pc_cfgs():
    """Positive control replacing R&B (AUDIT_DEVIATIONS D4): nudge-grid arms vs the same-seed nudge baselines, same
    analyze_pair code, in-house tokenizer and unigram table. Written before any grid outcome was looked at."""
    G = ROOT / "results/nudge/grid"
    base8 = inhouse_dirs("50pct_baseline_seed_{s}")
    base20 = base8 + [str(G / f"baseline_seed_{s}") for s in range(2109, 2121)]
    top = [str(G / f"that_N_lambda_0.003_seed_{s}") for s in range(2101, 2121)]
    common = {"tokenizer": "phase1/tokenizer/tokenizer.json", "unigram_path": str(INH_UNI), "positive_control": True}
    return {"PC_benchtuned_vs_baseline": {"P": [str(G / f"benchtuned_ANY_seed_{s}") for s in SEEDS_INHOUSE], "B": base8, **common},
            "PC_that_N_top_vs_baseline": {"P": top, "B": base20, **common}}


def inhouse_cfg():
    return {"P": inhouse_dirs("50pct_real_lambda_0.5_seed_{s}"), "B": inhouse_dirs("50pct_baseline_seed_{s}"),
            "tokenizer": "phase1/tokenizer/tokenizer.json", "unigram_path": str(INH_UNI)}


# ---------------- loading ------------------------------------------------------------------------------------
def split(flat, lens): return np.split(flat, np.cumsum(lens)[:-1])


def critical_mask(a, b):   # same as score_pairs.critical_mask
    excess = Counter(a) - Counter(b); mask = []
    for t in a:
        if excess[t] > 0: mask.append(True); excess[t] -= 1
        else: mask.append(False)
    return mask


def load_run(d, items):
    d = Path(d)
    df = pd.read_csv(d / "exposure_pairs.csv.gz")
    assert (df["pair_id"].values == np.array([x["pair_id"] for x in items])).all(), f"{d}: pair order differs"
    z = np.load(d / "exposure_tokens.npz")
    return {"margin": df["margin"].values.astype(float), "critical": df["critical"].values.astype(float),
            "good_ids": split(z["good_ids"].astype(np.int64), z["good_len"]), "bad_ids": split(z["bad_ids"].astype(np.int64), z["bad_len"]),
            "name": d.name}


def same_tokens(r1, r2):
    return all(np.array_equal(a, b) for a, b in zip(r1["good_ids"], r2["good_ids"])) and \
           all(np.array_equal(a, b) for a, b in zip(r1["bad_ids"], r2["bad_ids"]))


# ---------------- analysis -----------------------------------------------------------------------------------
def r2(a, p):
    a, p = np.asarray(a, float), np.asarray(p, float)
    ok = ~np.isnan(p) & ~np.isnan(a); a, p = a[ok], p[ok]
    if len(a) < 3 or np.sum((a - a.mean()) ** 2) == 0: return float("nan")
    return float(1 - np.sum((a - p) ** 2) / np.sum((a - a.mean()) ** 2))


def tci(x):
    x = np.asarray(x, float); x = x[~np.isnan(x)]; n = len(x)
    if n < 2: return [float("nan")] * 2
    h = stats.t.ppf(0.975, n - 1) * x.std(ddof=1) / np.sqrt(n)
    return [float(x.mean() - h), float(x.mean() + h)]


def analyze_pair(name, cfg, items, pidx, uni_lp):
    key = np.array([f"{x['bench']}/{x['paradigm']}" for x in items]); paradigms = sorted(set(key))
    bench = np.array([x["bench"] for x in items])
    mask = {k: key == k for k in paradigms}
    Pr = [load_run(d, items) for d in cfg["P"]]; Br = [load_run(d, items) for d in cfg["B"]]
    assert len(Pr) == len(Br), "P and B lists must be matched"
    G, Bd = Br[0]["good_ids"], Br[0]["bad_ids"]
    for r in Pr + Br[1:]:
        if not same_tokens(Br[0], r):
            raise SystemExit(f"{name}: {r['name']} token ids differ from {Br[0]['name']}; not a same-tokenizer pair (choice c8)")
    mx = max(max(g.max(initial=0) for g in G), max(b.max(initial=0) for b in Bd))
    assert mx < len(uni_lp), f"{name}: token id {mx} outside unigram table of size {len(uni_lp)}"
    usum_g = np.array([uni_lp[g].sum() for g in G]); usum_b = np.array([uni_lp[b].sum() for b in Bd])
    assert np.isfinite(usum_g).all() and np.isfinite(usum_b).all(), "special/-inf token in unigram sums"
    u = usum_g - usum_b                                              # frequency-only margin
    ties = np.array([Counter(g.tolist()) == Counter(b.tolist()) for g, b in zip(G, Bd)])
    uni_acc = {k: float(np.mean(u[mask[k]] > 0) + 0.5 * np.mean(u[mask[k]] == 0)) for k in paradigms}
    tie_share = {k: float(ties[mask[k]].mean()) for k in paradigms}
    freq_dec = {k: (1 if uni_acc[k] >= .95 else -1 if uni_acc[k] <= .05 else 0) for k in paradigms}
    order_only_tok = [k for k in paradigms if tie_share[k] >= 0.99]
    crit_par = [k for k in paradigms if pidx.loc[k, "class"] == "critical-token"]
    acc = lambda m, k: float(np.mean(m[mask[k]] > 0))
    accs = lambda m, sel: float(np.mean(m[sel] > 0))

    S = len(Pr); per_seed = []
    rows = {k: {"act": [], "exf": [], "exr": [], "act_rest": [], "act_slor": []} for k in paradigms}
    for P, B in zip(Pr, Br):
        mp, mb, cp, cb = P["margin"], B["margin"], P["critical"], B["critical"]
        rp, rb = mp - cp, mb - cb
        sp, sb = mp - u, mb - u                                      # SLOR: margin minus unigram sum margin
        ps = {}
        for k in paradigms:
            m = mask[k]
            ab = np.mean(mb[m] > 0); ap = np.mean(mp[m] > 0)
            rows[k]["act"].append(ap - ab)
            rows[k]["exf"].append(np.mean((mb[m] - cb[m] + cp[m]) > 0) - ab)
            rows[k]["exr"].append(-(np.mean((mp[m] - cp[m] + cb[m]) > 0) - ap))
            rows[k]["act_rest"].append(np.mean(rp[m] > 0) - np.mean(rb[m] > 0))
            rows[k]["act_slor"].append(np.mean(sp[m] > 0) - np.mean(sb[m] > 0))
        allm = np.ones(len(items), bool)
        per_seed.append({
            "gain_all": 100 * (accs(mp, allm) - accs(mb, allm)),
            "gain_blimp": 100 * (accs(mp, bench == "blimp") - accs(mb, bench == "blimp")),
            "gain_zorro": 100 * (accs(mp, bench == "zorro") - accs(mb, bench == "zorro")),
            "rest_gain_all": 100 * (accs(rp, allm) - accs(rb, allm)),
            "slor_gain_all": 100 * (accs(sp, allm) - accs(sb, allm)),
            "acc_P": accs(mp, allm), "acc_B": accs(mb, allm)})
    for k in paradigms:
        for a in rows[k]: rows[k][a] = np.array(rows[k][a])
    mean = lambda f: float(np.mean([s[f] for s in per_seed]))
    dact = {k: rows[k]["act"].mean() for k in paradigms}
    dexf = {k: rows[k]["exf"].mean() for k in paradigms}
    dexr = {k: rows[k]["exr"].mean() for k in paradigms}
    dexs = {k: (dexf[k] + dexr[k]) / 2 for k in paradigms}

    def fit(ex, sel):
        return r2([dact[k] for k in sel], [ex[k] for k in sel])
    d2 = {"r2_critical_forward": fit(dexf, crit_par), "r2_all_forward": fit(dexf, paradigms),
          "r2_critical_reverse": fit(dexr, crit_par), "r2_all_reverse": fit(dexr, paradigms),
          "r2_critical_sym": fit(dexs, crit_par), "r2_all_sym": fit(dexs, paradigms), "n_critical_paradigms": len(crit_par),
          "r2_critical_forward_by_seed": [r2([rows[k]["act"][i] for k in crit_par], [rows[k]["exf"][i] for k in crit_par]) for i in range(S)]}
    # D3
    dec = [k for k in paradigms if freq_dec[k] != 0]
    d3_par = [freq_dec[k] * dact[k] for k in dec]
    d3_seed = [float(np.mean([freq_dec[k] * rows[k]["act"][i] for k in dec])) if dec else float("nan") for i in range(S)]
    d3 = {"n_decided_paradigms": len(dec), "n_toward_unigram": int(sum(1 for k in dec if freq_dec[k] * dact[k] > 0)),
          "mean": float(np.mean(d3_par)) if dec else float("nan"), "mean_points": 100 * float(np.mean(d3_par)) if dec else float("nan"),
          "ci_paradigms": tci(d3_par) if dec else [float("nan")] * 2, "per_seed": d3_seed,
          "ci_seeds": tci(d3_seed) if S >= 3 else None, "ci_used": "seeds" if S >= 3 else "paradigms"}
    d3["ci"] = d3["ci_seeds"] if S >= 3 else d3["ci_paradigms"]
    # D4
    d4v = [dact[k] for k in order_only_tok]
    d4 = {"n_paradigms": len(order_only_tok), "mean_points": 100 * float(np.mean(d4v)) if d4v else float("nan"),
          "paradigms": order_only_tok}
    d1 = {"overall_all_points": mean("gain_all"), "blimp_points": mean("gain_blimp"), "zorro_points": mean("gain_zorro"),
          "paradigm_mean_points": 100 * float(np.mean(list(dact.values()))), "acc_P": mean("acc_P"), "acc_B": mean("acc_B"),
          "per_seed_gain_all": [s["gain_all"] for s in per_seed]}
    d5 = {"rest_gain_points": mean("rest_gain_all"), "slor_gain_points": mean("slor_gain_all"), "raw_gain_points": d1["overall_all_points"],
          "slor_paradigm_mean_points": 100 * float(np.mean([rows[k]["act_slor"].mean() for k in paradigms])),
          "rest_paradigm_mean_points": 100 * float(np.mean([rows[k]["act_rest"].mean() for k in paradigms]))}
    # classification
    gain = d1["overall_all_points"]
    A1 = bool(d2["r2_critical_forward"] >= 0.5)
    A2 = bool(d3["mean"] > 0 and d3["ci"][0] > 0)
    A3 = bool(d5["rest_gain_points"] < 0.5 * gain)
    struct = bool((d4["mean_points"] >= 2) or (d5["rest_gain_points"] >= gain))
    if gain < 1: cls = "no gain"
    elif A1 and A2 and A3 and not struct: cls = "word-shift"
    elif struct and not A1: cls = "structural"
    else: cls = "mixed"
    out = {"name": name, "n_seeds": S, "P": [r["name"] for r in Pr], "B": [r["name"] for r in Br], "D1": d1, "D2": d2, "D3": d3, "D4": d4,
           "D5": d5, "A1": A1, "A2": A2, "A3": A3, "structural_criterion": struct, "class": cls,
           "n_freq_decided": len(dec), "n_token_tie_pairs": int(ties.sum())}
    prow = [{"pair": name, "paradigm": k, "class": pidx.loc[k, "class"], "n": int(mask[k].sum()), "d_acc_actual": dact[k],
             "d_acc_exchange": dexf[k], "d_acc_exchange_reverse": dexr[k], "d_acc_actual_rest": rows[k]["act_rest"].mean(),
             "d_acc_actual_slor": rows[k]["act_slor"].mean(), "unigram_acc": uni_acc[k], "freq_decided": freq_dec[k],
             "token_tie_share": tie_share[k]} for k in paradigms]
    return out, prow


def figure(prows, path):
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    df = pd.DataFrame(prows); names = list(dict.fromkeys(df["pair"]))
    n = len(names); c = min(4, n); r = int(np.ceil(n / c))
    fig, axs = plt.subplots(r, c, figsize=(4 * c, 4 * r), squeeze=False)
    cols = {"critical-token": "tab:red", "order-only": "tab:blue", "other-lexical": "tab:green", "symmetric/other": "tab:gray"}
    for ax, nm in zip(axs.ravel(), names):
        d = df[df["pair"] == nm]
        for cl, g in d.groupby("class"):
            ax.scatter(100 * g.d_acc_exchange, 100 * g.d_acc_actual, s=12, c=cols.get(cl, "k"), label=cl, alpha=.7)
        lim = 100 * max(d.d_acc_actual.abs().max(), d.d_acc_exchange.abs().max(), .02)
        ax.plot([-lim, lim], [-lim, lim], "k--", lw=.7); ax.set_title(nm); ax.set_xlabel("predicted dAcc (exchange, pts)"); ax.set_ylabel("actual dAcc (pts)")
    axs.ravel()[0].legend(fontsize=7)
    for ax in axs.ravel()[n:]: ax.axis("off")
    fig.tight_layout(); fig.savefig(path, dpi=130); plt.close(fig)


def run_pairs(cfgs, outdir, items, pidx):
    results, prows = {}, []
    for name, cfg in cfgs.items():
        if cfg.get("P") is None or cfg.get("B") is None:
            results[name] = {"name": name, "status": cfg.get("status", "placeholder: not scored yet")}; continue
        missing = [d for d in cfg["P"] + cfg["B"] if not (Path(d) / "exposure_pairs.csv.gz").exists()]
        if missing:
            results[name] = {"name": name, "status": "missing runs", "missing": missing}; continue
        up = cfg.get("unigram_path") or str(UNI / f"{cfg['unigram']}.npz")
        if not Path(up).exists():
            results[name] = {"name": name, "status": f"missing unigram table {up}"}; continue
        lp = np.load(up)["logprob"]
        r, pr = analyze_pair(name, cfg, items, pidx, lp)
        r["unigram_table"] = up; r["tokenizer"] = cfg.get("tokenizer"); results[name] = r; prows += pr
        print(f"{name}: gain {r['D1']['overall_all_points']:+.2f} pts  R2crit {r['D2']['r2_critical_forward']:+.3f}  D3 {r['D3']['mean_points']:+.2f}"
              f"  D4 {r['D4']['mean_points']:+.2f}  rest {r['D5']['rest_gain_points']:+.2f}  slor {r['D5']['slor_gain_points']:+.2f}  -> {r['class']}")
    outdir.mkdir(parents=True, exist_ok=True)
    doc = {"plan": "exposure/external/AUDIT_PLAN.md", "choices": [l.strip() for l in __doc__.split("Choices where")[1].splitlines()[1:] if l.strip()],
           "pairs": results}
    json.dump(doc, open(outdir / "audit.json", "w"), indent=2, default=float)
    if prows:
        pd.DataFrame(prows).to_csv(outdir / "audit_per_paradigm.csv", index=False)
        figure(prows, outdir / "audit_exchange.png")
    return results, prows


# ---------------- unigram tables ----------------------------------------------------------------------------
def build_unigram(family):
    from huggingface_hub import hf_hub_download
    corpus_repo = "omarmomen/babylm_10M"
    corpus = hf_hub_download(corpus_repo, "train.txt", repo_type="dataset")
    lines = [l.strip() for l in open(corpus, encoding="utf-8") if l.strip()]
    note = {"family": family, "corpus": f"HF dataset {corpus_repo} train.txt (BabyLM 2023 strict-small 10M)", "n_lines": len(lines)}
    if family in ("momen2023", "momen2024"):
        from transformers import AutoTokenizer
        rid = "omarmomen/transformer_base_final_2" if family == "momen2023" else "omarmomen/tf_babylm_1"
        local = Path(os.environ.get("LOCALAPPDATA", "")) / "sf_models" / rid.split("/")[1]
        tok = AutoTokenizer.from_pretrained(local if local.exists() else rid)
        special = set(tok.all_special_ids); V = len(tok)
        enc = lambda batch: tok(batch, truncation=True, max_length=128)["input_ids"]
        note["tokenizer"] = rid + (" (local snapshot)" if local.exists() else "")
        note["corpus_is_models_training_corpus"] = True
    elif family == "yang":
        from tokenizers import Tokenizer
        rid = "xiulinyang/linear_only_chunk_0"
        tok = Tokenizer.from_file(hf_hub_download(rid, "tokenizer.json")); tok.enable_truncation(max_length=128)
        V = tok.get_vocab_size(); special = {0, 1, 2}   # <unk>, <pad>, <|endoftext|> (tokenizer_config added_tokens_decoder)
        enc = lambda batch: [e.ids for e in tok.encode_batch(batch, add_special_tokens=False)]
        note["tokenizer"] = rid + " (shared by linear_only*/linear_dyck*; TPT adds <s>/<eos> ids 32768/32769, outside this table)"
        note["corpus_is_models_training_corpus"] = ("UNVERIFIED: Yang et al. train on 'BABY/filter' 10M, not available; "
                                                    "the BabyLM 2023 10M corpus is used instead (AUDIT_PLAN section 3 fallback), FLAGGED")
    counts = np.zeros(V, dtype=np.int64)
    for i in range(0, len(lines), 5000):
        for ids in enc(lines[i:i + 5000]):
            counts += np.bincount(np.array(ids, dtype=np.int64), minlength=V)[:V] if len(ids) else 0
    keep = np.array([i not in special for i in range(V)])
    c = np.where(keep, counts + 1, 0).astype(float)
    lp = np.full(V, -np.inf); lp[keep] = np.log(c[keep] / c.sum())
    UNI.mkdir(parents=True, exist_ok=True)
    np.savez(UNI / f"{family}.npz", logprob=lp, counts=counts)
    note.update({"n_tokens": int(counts[keep].sum()), "vocab_size": V, "special_ids": sorted(special),
                 "smoothing": "add-one over non-special ids; special ids = -inf"})
    json.dump(note, open(UNI / f"{family}.json", "w"), indent=2)
    print(family, note)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--external", action="store_true"); ap.add_argument("--only", nargs="*")
    ap.add_argument("--build-unigram", nargs="*")
    ap.add_argument("--positive-control", action="store_true", help="AUDIT_DEVIATIONS D4 control -> external/positive_control/")
    a = ap.parse_args()
    if a.build_unigram:
        for f in a.build_unigram: build_unigram(f)
        return
    spec = json.load(open(ROOT / "exposure/items.json", encoding="utf-8")); items = spec["items"]
    pidx = pd.read_csv(ROOT / "results/exposure/paradigm_index.csv").set_index("paradigm")
    if a.positive_control:
        run_pairs(pc_cfgs(), EXT / "positive_control", items, pidx)
        return
    if a.external:
        cfgs = {k: v for k, v in PAIRS.items() if not a.only or k in a.only}
        run_pairs(cfgs, EXT, items, pidx)
    else:
        res, _ = run_pairs({"inhouse_real_legacy_vs_baseline_50pct": inhouse_cfg()}, EXT / "inhouse_check", items, pidx)
        r = list(res.values())[0]
        an = json.load(open(ROOT / "results/exposure/analysis.json"))
        cells = pd.read_csv(ROOT / "results/exposure/cells.csv"); cs = cells[(cells.condition == "real_legacy") & (cells.reference == "baseline")]
        ct = cs[cs["class"] == "critical-token"]
        print("existing analyze_exposure (real_legacy-baseline cells.csv): R2 critical-token =", r2(ct.d_acc_actual, ct.d_acc_exchange),
              " all =", r2(cs.d_acc_actual, cs.d_acc_exchange), " n_crit =", len(ct))
        print("analysis.json pooled fits (all contrasts) critical-token R2:", an["fits"].get("all|critical-token|d_acc_exchange", {}).get("r2_unfitted"))
        sl = pd.read_csv(ROOT / "results/exposure/robustness/cells_slor.csv")
        sl = sl[(sl.condition == "real_legacy") & (sl.reference == "baseline")]
        print("robustness cells_slor real_legacy-baseline: mean actual_raw %.4f actual_slor %.4f (paradigm-mean, fraction)" % (sl.actual_raw.mean(), sl.actual_slor.mean()))
        print("mine: paradigm-mean raw %.2f pts, slor %.2f pts, rest %.2f pts" % (r["D1"]["paradigm_mean_points"], r["D5"]["slor_paradigm_mean_points"], r["D5"]["rest_paradigm_mean_points"]))


if __name__ == "__main__":
    main()
