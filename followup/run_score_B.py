r"""Score every model set of followup/PLAN_B.md on followup/items_B_pairs.json (no analysis, no printing of accuracies).

Sets (PLAN_B section 3):
  base  20 masked baselines (nudge study): results/phase1_direct/50pct_baseline_seed_2101..2108 + results/nudge/grid/baseline_seed_2109..2120
  N     every other run of results/nudge/grid
  S1    results/phase1_direct/50pct_* (legacy training, 50% data)
  S2    results/phase2/50pct_{R_real,T_that_comp,W_what_pro,P_it_comp}_correct_seed_* and results/followup/A/*
  K     results/nudge/grid/baseline_seed_2109..2120/checkpoint-{10000..50000}
  C     results/nudge/causal/*  (causal GPT-2, via exposure/external/score_external.py --causal)
  P     published models, re-scored with exactly the settings recorded in their audit/generality meta.json
        (model_dir, revision, bos id, loader, tokenizer dir); fleeting-memory models also with the '.' context (bos 14)
Masked local runs use followup/score_B.py (output results/followup/B/local/<name>), everything else
exposure/external/score_external.py (output results/followup/B/external/<name>). Resumable: scored models are skipped.
Usage (Windows):  py -3.12 followup/run_score_B.py --sets base   (then N S1 S2 K C P)
"""
import argparse, json, re, subprocess, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PY = sys.executable
ITEMS = ROOT / "followup/items_B_pairs.json"
LOCAL_OUT = ROOT / "results/followup/B/local"
EXT_OUT = ROOT / "results/followup/B/external"
LOG = ROOT / "results/followup/B/score_log.txt"
EXT = ROOT / "results/exposure/external"
P_NAMES = (["transformer_base_final_2", "structformer_s1_final_with_pos", "structformer_s2_final_with_pos",
            "tf_babylm_1", "sf_babylm_1", "sf_ip_babylm_1"]
           + [f"{a}_{s}" for a in ("linear_only_chunk", "linear_dyck_chunk", "linear_only", "TPT_10Mf") for s in (0, 96, 128)]
           + ["mita_baseline_seed0", "mita_mp_struct_seed0", "mita_shuff_dyck_seed0", "mita_universal_v5_seed0",
              "mita_universal_v5_p1_seed0"])
FM_SEEDS = [42, 2347, 9, 616, 46674, 6747, 869, 466, 11111]


def log(m):
    LOG.parent.mkdir(parents=True, exist_ok=True)
    line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {m}"
    print(line, flush=True)
    with open(LOG, "a", encoding="utf-8") as f:
        f.write(line + "\n")


def winpath(p):
    p = str(p)
    m = re.match(r"^/mnt/([a-z])/(.*)$", p)
    return f"{m.group(1).upper()}:\\" + m.group(2).replace("/", "\\") if m else p


def local_jobs(sets):
    J = []
    base = [ROOT / f"results/phase1_direct/50pct_baseline_seed_{s}" for s in range(2101, 2109)] + \
           [ROOT / f"results/nudge/grid/baseline_seed_{s}" for s in range(2109, 2121)]
    if "base" in sets:
        J += [(f"base__{d.name}", d / "final_model", False) for d in base]
    if "N" in sets:
        J += [(f"N__{d.name}", d / "final_model", False) for d in sorted((ROOT / "results/nudge/grid").iterdir())
              if d.is_dir() and not d.name.startswith("baseline_")]
    if "S1" in sets:
        J += [(f"S1__{d.name}", d / "final_model", False) for d in sorted((ROOT / "results/phase1_direct").iterdir())
              if d.is_dir() and d.name.startswith("50pct_") and not d.name.startswith("50pct_baseline_")]
    if "S2" in sets:
        J += [(f"S2__{d.name}", d / "final_model", False) for d in sorted((ROOT / "results/phase2").iterdir())
              if d.is_dir() and re.match(r"50pct_(R_real|T_that_comp|W_what_pro|P_it_comp)_correct_seed_\d+$", d.name)]
        fa = ROOT / "results/followup/A"
        if fa.exists():
            J += [(f"S2__A_{d.name}", d / "final_model", False) for d in sorted(fa.iterdir()) if d.is_dir()]
    if "K" in sets:
        J += [(f"K__baseline_seed_{s}__{c}", ROOT / f"results/nudge/grid/baseline_seed_{s}/checkpoint-{c}", True)
              for s in range(2109, 2121) for c in (10000, 20000, 30000, 40000, 50000)]
    return J


def ext_jobs(sets):
    J = []
    if "C" in sets:
        for d in sorted((ROOT / "results/nudge/causal").iterdir()):
            if d.is_dir() and (d / "meta.json").exists():
                J.append((f"C__{d.name}", d / "meta.json", None))
    if "P" in sets:
        for n in P_NAMES:
            J.append((f"P__{n}", EXT / n / "meta.json", None))
        for s in FM_SEEDS:
            for cond in ("mask", "nomask"):
                mf = EXT / f"generality/fm10_{cond}_s{s}/meta.json"
                J.append((f"P__fm10_{cond}_s{s}", mf, None))
                J.append((f"P__fm10_{cond}_s{s}_bosdot", mf, 14))
        for d in sorted((EXT / "generality").glob("pp_*_s*")):
            J.append((f"P__{d.name}", d / "meta.json", None))
    return J


def run_local(name, mdir, nocheck):
    if (LOCAL_OUT / name / "meta.json").exists():
        return "skip"
    if not (mdir / "config.json").exists():
        log(f"MISSING {name}: {mdir}"); return "missing"
    cmd = [PY, str(ROOT / "followup/score_B.py"), "--model-dir", str(mdir), "--name", name, "--out-root", str(LOCAL_OUT)]
    if nocheck:
        cmd.append("--no-check")
    r = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
    ok = (LOCAL_OUT / name / "meta.json").exists()
    log(f"{'DONE' if ok else 'FAILED'} {name}" + ("" if ok else f": {r.stderr[-800:]}"))
    return "done" if ok else "failed"


def run_ext(name, meta_file, bos_override):
    if (EXT_OUT / name / "meta.json").exists():
        return "skip"
    if not meta_file.exists():
        log(f"MISSING {name}: no {meta_file}"); return "missing"
    m = json.load(open(meta_file, encoding="utf-8"))
    mdir = Path(winpath(m["model_dir"]))
    if not mdir.exists():
        log(f"MISSING {name}: model dir {mdir}"); return "missing"
    cmd = [PY, str(ROOT / "exposure/external/score_external.py"), "--model-dir", str(mdir), "--name", name,
           "--items", str(ITEMS), "--out-root", str(EXT_OUT)]
    if m.get("model_id"):
        cmd += ["--model-id", m["model_id"]]
    if m.get("revision"):
        cmd += ["--revision", m["revision"]]
    if m.get("tokenizer_dir"):
        cmd += ["--tokenizer-dir", winpath(m["tokenizer_dir"])]
    loader = (m.get("load_info") or {}).get("loader", "")
    if loader.startswith("fmt"):
        cmd += ["--loader", "fmt"]
    bos_rec = (m.get("causal_info") or {}).get("bos_id")
    if m.get("causal"):
        cmd += ["--causal", "--bos-id", str(bos_override if bos_override is not None else bos_rec)]
    r = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
    out = EXT_OUT / name / "meta.json"
    if not out.exists():
        log(f"FAILED {name}: {r.stderr[-800:]}"); return "failed"
    new = json.load(open(out, encoding="utf-8"))
    want = bos_override if bos_override is not None else bos_rec
    got = (new.get("causal_info") or {}).get("bos_id")
    if m.get("causal") and got != want:
        log(f"FAILED {name}: bos id {got} differs from recorded/override {want}; output renamed")
        out.rename(out.with_name("meta.BOS_MISMATCH.json")); return "failed"
    if new.get("revision") != m.get("revision"):
        log(f"WARNING {name}: revision {new.get('revision')} vs recorded {m.get('revision')}")
    log(f"DONE {name}")
    return "done"


def check_tokenizers():
    """Token-level balance of every quadruple under every tokenizer used (PLAN_B section 2, checks)."""
    import importlib.util
    spec = importlib.util.spec_from_file_location("mk", ROOT / "followup/make_items_B.py")
    mk = importlib.util.module_from_spec(spec); spec.loader.exec_module(mk)
    quads = json.load(open(ROOT / "followup/items_B.json", encoding="utf-8"))["quads"]
    dirs = {str(ROOT / "phase1/tokenizer")}
    for _, mf, _ in ext_jobs(["C", "P"]):
        if mf.exists():
            m = json.load(open(mf, encoding="utf-8"))
            dirs.add(winpath(m.get("tokenizer_dir") or m["model_dir"]))
    bad = {}
    for d in sorted(dirs):
        try:
            bad[d] = mk.check_tokenizer(quads, d)
        except Exception as e:  # reported, not hidden
            bad[d] = f"ERROR {type(e).__name__}: {e}"
    log(f"TOKENIZER CHECK {json.dumps(bad)}")
    return bad


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sets", nargs="+", default=[], choices=["base", "N", "S1", "S2", "K", "C", "P"])
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--check-tokenizers", action="store_true")
    a = ap.parse_args()
    if a.check_tokenizers:
        check_tokenizers(); return
    lj, ej = local_jobs(a.sets), ext_jobs(a.sets)
    log(f"START sets {a.sets}: {len(lj)} local, {len(ej)} external")
    if a.dry_run:
        for j in lj + ej:
            print(j)
        return
    tally = {}
    for name, mdir, nc in lj:
        k = run_local(name, mdir, nc); tally[k] = tally.get(k, 0) + 1
    for name, mf, bo in ej:
        k = run_ext(name, mf, bo); tally[k] = tally.get(k, 0) + 1
    log(f"FINISHED sets {a.sets}: {tally}")


if __name__ == "__main__":
    main()
