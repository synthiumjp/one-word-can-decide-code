r"""Generality check analysis (implements exposure/external/GENERALITY_PLAN.md; written before any full-run score was looked at).

  py -3.12 exposure/external/analyze_generality.py --build-unigram pp fm st   # unigram tables -> results/exposure/external/unigram/gen_*.npz
  py -3.12 exposure/external/analyze_generality.py                            # the one look -> results/exposure/external/generality/analysis/

Uses analyze_audit.analyze_pair unchanged (section-5 classes, D1-D5). Adds, per the plan:
  gates (section 3), per-seed gain t-interval, within-family seed-vs-seed nulls of B models (section 4), readings (section 5).
Choices the plan leaves open (also written to the output):
  g1 null upper-tail share = share of null comparisons with a statistic >= the observed one; "exceeds the null" = observed gain
     > the null maximum (as used for Y2 in D6).
  g2 FM1 uses the 9 paired seeds; the 10th nomask seed (1337) is used only in the FM null.
  g3 FM2 P/B matched by sorted repo id (plan section 1). FM100 runs are scored whatever the gate shows; the gate decides inclusion.
  g4 reading 4 (ST specificity) counts ST comparisons with gain >= 1 regardless of noise, and separately those beyond noise.
"""
import argparse, itertools, json, os, sys
from collections import Counter
from pathlib import Path
import numpy as np, pandas as pd

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT / "exposure/external"))
import analyze_audit as AA
import run_generality as RG

GEN = ROOT / "results/exposure/external/generality"
OUT = GEN / "analysis"
UNI = AA.UNI
STATS = {"gain": lambda r: r["D1"]["overall_all_points"], "D4": lambda r: r["D4"]["mean_points"],
         "rest": lambda r: r["D5"]["rest_gain_points"]}


# ---------------- unigram tables ----------------------------------------------------------------------------
def build_unigram(fam):
    from huggingface_hub import hf_hub_download
    from transformers import AutoTokenizer
    if fam == "pp":
        tok = AutoTokenizer.from_pretrained("sashaboguraev/pythia-160m-ppt-baseline-seed208", subfolder="stage2/final")
        f = hf_hub_download("Skylion007/openwebtext", "plain_text/train/0000.parquet", repo_type="dataset", revision="refs/convert/parquet")
        docs = pd.read_parquet(f)["text"].tolist()
        lines = [l.strip() for d in docs for l in d.split("\n") if l.strip()]
        note = {"corpus": "Skylion007/openwebtext refs/convert/parquet plain_text/train/0000.parquet (1 of 80 shards; stage-2 corpus sample)",
                "n_docs": len(docs), "tokenizer": "sashaboguraev/pythia-160m-ppt-baseline-seed208 stage2/final"}
    elif fam == "fm":
        tok = AutoTokenizer.from_pretrained(RG.FMT_TOK)
        corpus = hf_hub_download("omarmomen/babylm_10M", "train.txt", repo_type="dataset")
        lines = [l.strip() for l in open(corpus, encoding="utf-8") if l.strip()]
        note = {"corpus": "omarmomen/babylm_10M train.txt (BabyLM 2023 strict-small 10M; FM 10M training corpus)",
                "tokenizer": str(RG.FMT_TOK.relative_to(ROOT))}
    elif fam == "st":
        tok = AutoTokenizer.from_pretrained("stacking-babylm-2025/llama_tokenizer_small_3072")
        lines = []
        for n in ("bnc_spoken", "childes", "gutenberg", "open_subtitles", "simple_wiki", "switchboard"):
            f = hf_hub_download("stacking-babylm-2025/babylm2025_text_data", f"original/10M/{n}.train", repo_type="dataset")
            lines += [l.strip() for l in open(f, encoding="utf-8") if l.strip()]
        note = {"corpus": "stacking-babylm-2025/babylm2025_text_data original/10M/*.train (training args: original_strict_small_gold)",
                "tokenizer": "stacking-babylm-2025/llama_tokenizer_small_3072"}
    special = set(tok.all_special_ids); V = len(tok)
    counts = np.zeros(V, dtype=np.int64)
    for i in range(0, len(lines), 5000):
        for ids in tok(lines[i:i + 5000], truncation=True, max_length=128, add_special_tokens=False)["input_ids"]:
            if ids: counts += np.bincount(np.array(ids, dtype=np.int64), minlength=V)[:V]
    keep = np.array([i not in special for i in range(V)])
    c = np.where(keep, counts + 1, 0).astype(float)
    lp = np.full(V, -np.inf); lp[keep] = np.log(c[keep] / c.sum())
    UNI.mkdir(parents=True, exist_ok=True)
    np.savez(UNI / f"gen_{fam}.npz", logprob=lp, counts=counts)
    note.update({"family": fam, "n_lines": len(lines), "n_tokens": int(counts[keep].sum()), "vocab_size": V,
                 "special_ids": sorted(special), "smoothing": "add-one over non-special ids; special ids = -inf",
                 "truncation": "128 tokens per line, no special tokens added"})
    json.dump(note, open(UNI / f"gen_{fam}.json", "w"), indent=2)
    print(fam, note)


# ---------------- comparisons --------------------------------------------------------------------------------
def d(n): return str(GEN / n)


def comparisons():
    C = {}
    pp = lambda arm: [d(f"pp_{arm}_s{s}") for s in RG.PP_SEEDS]
    C["PP1"] = (pp("shuffle_dyck_steps500"), pp("baseline"), "PP")
    C["PP2"] = (pp("control_shuffle_dyck_steps500"), pp("baseline"), "PP")
    C["PP3"] = (pp("shuffle_dyck_steps500"), pp("control_shuffle_dyck_steps500"), "PP")
    for i, arm in enumerate(["random_numbers_steps500", "nca_steps500", "music_steps500", "c4_ppt_steps500"]):
        C[f"PP{4+i}"] = (pp(arm), pp("baseline"), "PP")
    s9 = list(RG.FM10["mask"])
    C["FM1"] = ([d(f"fm10_mask_s{s}") for s in s9], [d(f"fm10_nomask_s{s}") for s in s9], "FM")
    C["FM2"] = ([d(f"fm100_mask_{r}") for r in sorted(RG.FM100["mask"])], [d(f"fm100_nomask_{r}") for r in sorted(RG.FM100["nomask"])], "FM")
    for i, m in enumerate(RG.ST_METHODS[1:]):
        C[f"ST{i+1}"] = ([d(f"st_{m}_s{s}") for s in RG.ST_SEEDS], [d(f"st_Baseline_s{s}") for s in RG.ST_SEEDS], "ST")
    return C


def acc_of(run): return json.load(open(Path(run) / "meta.json"))["accuracy_overall"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--build-unigram", nargs="*")
    a = ap.parse_args()
    if a.build_unigram:
        for f in a.build_unigram: build_unigram(f)
        return
    items = json.load(open(ROOT / "exposure/items.json", encoding="utf-8"))["items"]
    pidx = pd.read_csv(ROOT / "results/exposure/paradigm_index.csv").set_index("paradigm")
    uni = {"PP": np.load(UNI / "gen_pp.npz")["logprob"], "FM": np.load(UNI / "gen_fm.npz")["logprob"],
           "ST": np.load(UNI / "gen_st.npz")["logprob"]}
    cache, real = {}, AA.load_run
    def cached(dd, it):
        if dd not in cache: cache[dd] = real(dd, it)
        return cache[dd]
    AA.load_run = cached
    run = lambda P, B, fam, nm="null": AA.analyze_pair(nm, {"P": P, "B": B}, items, pidx, uni[fam])[0]

    res = {"plan": "exposure/external/GENERALITY_PLAN.md", "choices": [l.strip() for l in __doc__.split("Choices")[1].splitlines()[1:] if l.strip()],
           "gates": {}, "nulls": {}, "comparisons": {}, "readings": {}}
    # ---- gates (section 3)
    rows = RG.manifest()
    accs = {r["name"]: acc_of(d(r["name"])) if (GEN / r["name"] / "meta.json").exists() else None for r in rows}
    fam_of = {r["name"]: r["family"] for r in rows}
    fails = {n: v for n, v in accs.items() if v is None or v < .55}
    res["gates"]["accuracy_ge_55"] = {"n_models": len(accs), "failing": fails,
                                      "by_family_min": {f: min(v for n, v in accs.items() if fam_of[n] == f and v is not None) for f in ("PP", "FM", "ST", "FM100")}}
    fm10b = np.mean([accs[f"fm10_nomask_s{s}"] for s in RG.FM10["nomask"]])
    fm100b = np.mean([accs[f"fm100_nomask_{r}"] for r in RG.FM100["nomask"]])
    fm2_gate = bool(fm100b >= fm10b and not any(fam_of[n] == "FM100" for n in fails))
    res["gates"]["FM2"] = {"fm10_nomask_mean_acc": fm10b, "fm100_nomask_mean_acc": fm100b, "pass": fm2_gate}
    excluded_fams = {f for f in ("PP", "FM", "ST") if any(fam_of[n] == f for n in fails)}
    print("gates:", json.dumps(res["gates"], default=float))

    # ---- nulls (section 4)
    nulls = {}
    b = [d(f"pp_baseline_s{s}") for s in RG.PP_SEEDS]
    nulls["PP"] = [run([x], [y], "PP") for x, y in itertools.permutations(b, 2)]
    b = [d(f"fm10_nomask_s{s}") for s in RG.FM10["nomask"]]
    nulls["FM"] = [run([b[i] for i in g], [b[i] for i in range(10) if i not in g], "FM") for g in itertools.combinations(range(10), 5)]
    b = [d(f"st_Baseline_s{s}") for s in RG.ST_SEEDS]
    nulls["ST"] = []
    for g in itertools.combinations(range(7), 3):
        rest = [i for i in range(7) if i not in g]
        for h in itertools.combinations(rest, 3):
            nulls["ST"].append(run([b[i] for i in g], [b[i] for i in h], "ST"))
    for f, rs in nulls.items():
        res["nulls"][f] = {"n_comparisons": len(rs), "n_seeds_per_side": rs[0]["n_seeds"], "classes": dict(Counter(r["class"] for r in rs)),
                           **{k: {"values": [fn(r) for r in rs], "max": float(np.nanmax([fn(r) for r in rs])),
                                  "q95": float(np.nanquantile([fn(r) for r in rs], .95))} for k, fn in STATS.items()}}
        print("null", f, res["nulls"][f]["n_comparisons"], res["nulls"][f]["classes"], "gain max", round(res["nulls"][f]["gain"]["max"], 2))

    # ---- comparisons
    for nm, (P, B, fam) in comparisons().items():
        if nm == "FM2" and not fm2_gate:
            res["comparisons"][nm] = {"status": "excluded: FM2 gate failed (section 3)"}; print(nm, "excluded"); continue
        if fam in excluded_fams:
            res["comparisons"][nm] = {"status": f"excluded: family {fam} failed the accuracy gate"}; continue
        r = run(P, B, fam, nm)
        g = r["D1"]["per_seed_gain_all"]; ci = AA.tci(g)
        nl = res["nulls"][fam]
        tail = {k: float(np.mean(np.array(nl[k]["values"]) >= STATS[k](r))) for k in STATS}
        beyond = bool(STATS["gain"](r) >= 1 and ci[0] > 0 and STATS["gain"](r) > nl["gain"]["max"])
        res["comparisons"][nm] = {"family": fam, "class": r["class"], "gain": STATS["gain"](r), "gain_seed_ci": ci,
                                  "gain_blimp": r["D1"]["blimp_points"], "gain_zorro": r["D1"]["zorro_points"],
                                  "R2crit": r["D2"]["r2_critical_forward"], "D3": r["D3"]["mean_points"], "D3_ci": r["D3"]["ci"],
                                  "D4": r["D4"]["mean_points"], "rest": r["D5"]["rest_gain_points"], "slor": r["D5"]["slor_gain_points"],
                                  "A1": r["A1"], "A2": r["A2"], "A3": r["A3"], "structural_criterion": r["structural_criterion"],
                                  "null_upper_tail_share": tail, "beyond_seed_noise": beyond, "full": r}
        c = res["comparisons"][nm]
        print(f"{nm}: gain {c['gain']:+.2f} [{ci[0]:+.2f},{ci[1]:+.2f}] blimp {c['gain_blimp']:+.2f} R2 {c['R2crit']:+.2f} D3 {c['D3']:+.2f} "
              f"D4 {c['D4']:+.2f} rest {c['rest']:+.2f} -> {c['class']}  tail {tail['gain']:.3f} beyond {beyond}")

    # ---- readings (section 5)
    comp = {k: v for k, v in res["comparisons"].items() if "class" in v}
    st = {k: v for k, v in comp.items() if v["family"] == "ST"}
    res["readings"] = {
        "1_runs_on_outside_families": {"families_passing_gates": sorted({"PP", "FM", "ST"} - excluded_fams), "FM2_gate": fm2_gate},
        "2_3_beyond_noise_and_class": {k: {"beyond_seed_noise": v["beyond_seed_noise"], "class": v["class"]} for k, v in comp.items()},
        "4_ST_specificity": {
            "n_gain_ge_1": sum(v["gain"] >= 1 for v in st.values()),
            "structural_among_gain_ge_1": sum(v["gain"] >= 1 and v["class"] == "structural" for v in st.values()),
            "n_beyond_noise": sum(v["beyond_seed_noise"] for v in st.values()),
            "structural_among_beyond_noise": sum(v["beyond_seed_noise"] and v["class"] == "structural" for v in st.values()),
            "classes": dict(Counter(v["class"] for v in st.values()))},
        "5_PP": {k: {"gain": comp[k]["gain"], "class": comp[k]["class"], "beyond": comp[k]["beyond_seed_noise"]} for k in ("PP1", "PP2", "PP3") if k in comp}}
    OUT.mkdir(parents=True, exist_ok=True)
    json.dump(res, open(OUT / "generality.json", "w"), indent=1, default=float)
    print(json.dumps(res["readings"], indent=1, default=float))
    print("written", OUT / "generality.json")


if __name__ == "__main__":
    main()
