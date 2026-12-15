r"""Download and score the outside families of exposure/external/GENERALITY_PLAN.md (Windows python 3.12, GPU).

  py -3.12 exposure/external/run_generality.py --write-manifest      # -> exposure/external/generality_manifest.csv
  py -3.12 exposure/external/run_generality.py --smoke               # first model of each family, --limit 200 (loading check only)
  py -3.12 exposure/external/run_generality.py                       # all models; resumable (skips runs with meta.json)

Weights go to the HF cache under E:\hf_generality (not committed). Scores go to results/exposure/external/generality/<name>/.
Each run records the Hub commit (--revision) of the snapshot it scored. Log: results/exposure/external/generality/score_log.txt.
"""
import argparse, csv, json, os, subprocess, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
OUT = ROOT / "results/exposure/external/generality"
MAN = ROOT / "exposure/external/generality_manifest.csv"
CACHE = os.environ.get("GEN_HF_CACHE", r"E:\hf_generality")
FMT_TOK = ROOT / "exposure/external/tokenizers/fmt_babylm_full_bpe_8k"

PP_ARMS = ["baseline", "shuffle_dyck_steps500", "control_shuffle_dyck_steps500", "random_numbers_steps500",
           "nca_steps500", "music_steps500", "c4_ppt_steps500"]
PP_SEEDS = [208, 324, 1024]
FM10 = {"mask": {42: "6839403", 2347: "6839424", 9: "6839425", 616: "6839426", 46674: "6839427", 6747: "6839428",
                 869: "6839429", 466: "6839430", 11111: "6839431"},
        "nomask": {42: "6892212", 2347: "6892213", 9: "6892214", 616: "6892216", 46674: "6892217", 6747: "6892218",
                   869: "6892219", 466: "6892220", 11111: "6892221", 1337: "6892222"}}
FM100 = {"mask": ["8465077", "8465082", "8465084", "8465085", "8465086", "8465087", "8465089", "8465090", "8465091", "8465093"],
         "nomask": ["8096895", "8465604_s42", "8465605_s2347", "8465607_s616", "8465608_s46674", "8465609_s6747",
                    "8465610_s869", "8465611_s466", "8465612_s11111", "8465733_s9"]}
ST_METHODS = ["Baseline", "CLIMB_Linear", "CLIMB_Log", "Discrete_Stage_CL_Prop1", "Discrete_Stage_CL_Prop2", "Discrete_Stage_CL_Lin",
              "Continual_Replay_only", "Continual_LR_only", "Continual_LR_and_Replay", "Dynamic_CL_Inf_LR_Only",
              "Dynamic_CL_Replay_and_Inf_LR", "Gradual_Stacking", "Stacking_and_Continual_Pretraining"]
ST_SEEDS = [43, 123, 456, 789, 1024, 1204, 1578]


def manifest():
    rows = []
    for arm in PP_ARMS:
        for s in PP_SEEDS:
            rows.append({"name": f"pp_{arm}_s{s}", "family": "PP", "repo": f"sashaboguraev/pythia-160m-ppt-{arm}-seed{s}",
                         "subfolder": "stage2/final", "extra": "--bos-id 0"})
    for cond, d in FM10.items():
        for s, rid in d.items():
            rows.append({"name": f"fm10_{cond}_s{s}", "family": "FM",
                         "repo": f"fmtmodels/out-babylm_full_bpe_8k-6x6-{'mask_ee002_em10' if cond == 'mask' else 'nomask'}-{rid}_s{s}",
                         "subfolder": "", "extra": "--loader fmt --bos-id 0 --tokenizer-dir FMT_TOK"})
    for cond, ids in FM100.items():
        for rid in ids:
            rows.append({"name": f"fm100_{cond}_{rid}", "family": "FM100",
                         "repo": f"fmtmodels/out-babylm_full_bpe_100M_8k-6x6-{'mask_ee002_em10' if cond == 'mask' else 'nomask'}-{rid}",
                         "subfolder": "", "extra": "--loader fmt --bos-id 0 --tokenizer-dir FMT_TOK"})
    for m in ST_METHODS:
        for s in ST_SEEDS:
            rows.append({"name": f"st_{m}_s{s}", "family": "ST", "repo": f"stacking-babylm-2025/{m}_{s}", "subfolder": "", "extra": ""})
    return rows


def log(m):
    OUT.mkdir(parents=True, exist_ok=True)
    line = f"[{time.strftime('%Y-%m-%dT%H:%M:%S')}] {m}"
    print(line, flush=True)
    with open(OUT / "score_log.txt", "a", encoding="utf-8") as f:
        f.write(line + "\n")


def run(r, limit=None):
    from huggingface_hub import snapshot_download, HfApi
    name = r["name"] + (f"_limit{limit}" if limit else "")
    if (OUT / name / "meta.json").exists():
        log(f"SKIP   {name} (done)"); return True
    sub = r["subfolder"]
    pats = [f"{sub}/*.json", f"{sub}/model.safetensors"] if sub else ["*.json", "*.py", "model.safetensors"]
    t0 = time.time()
    # plain files under local_dir (the cache's symlinks fail on this Windows account: WinError 1314); the commit is pinned
    rev = HfApi().model_info(r["repo"]).sha
    snap = Path(snapshot_download(r["repo"], revision=rev, allow_patterns=pats, local_dir=str(Path(CACHE) / "local" / r["repo"].replace("/", "__"))))
    mdir = snap / sub if sub else snap
    if r["family"] in ("FM", "FM100") and not (mdir / "__init__.py").exists():
        (mdir / "__init__.py").write_text("")     # some repos may lack it; the package import needs one
    extra = r["extra"].replace("FMT_TOK", str(FMT_TOK)).split()
    cmd = [sys.executable, str(ROOT / "exposure/external/score_external.py"), "--causal", "--model-id", r["repo"],
           "--model-dir", str(mdir), "--revision", rev, "--name", r["name"], "--out-root", str(OUT), "--device", "cuda"] + extra
    if limit: cmd += ["--limit", str(limit)]
    (OUT / name).mkdir(parents=True, exist_ok=True)
    with open(OUT / name / "score.out.txt", "w", encoding="utf-8") as fo, open(OUT / name / "score.log", "w", encoding="utf-8") as fe:
        p = subprocess.run(cmd, stdout=fo, stderr=fe, cwd=str(ROOT))
    ok = (OUT / name / "meta.json").exists()
    acc = json.load(open(OUT / name / "meta.json"))["accuracy_overall"] if ok else None
    log(f"{'DONE  ' if ok else 'FAILED'} {name} rev {rev[:10]} exit {p.returncode} {time.time()-t0:.0f}s" + (f" acc {acc:.4f}" if ok else ""))
    return ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--write-manifest", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--families", nargs="*", default=["PP", "FM", "ST", "FM100"])
    ap.add_argument("--bosdot", action="store_true",
                    help="POST HOC (AUDIT_DEVIATIONS D9): FM context token '.' (id 14) instead of the never-trained <|endoftext|>; "
                         "writes to results/exposure/external/generality_bosdot/")
    a = ap.parse_args()
    rows = manifest()
    if a.bosdot:
        global OUT
        OUT = ROOT / "results/exposure/external/generality_bosdot"
        rows = [dict(r, extra=r["extra"].replace("--bos-id 0", "--bos-id 14")) for r in rows if r["family"] == "FM"]
    if a.write_manifest:
        with open(MAN, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
        print(len(rows), "rows ->", MAN); return
    git = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, cwd=str(ROOT)).stdout.strip()
    dirty = subprocess.run(["git", "status", "--porcelain", "--", "exposure/external/score_external.py",
                            "exposure/external/run_generality.py", "exposure/external/tokenizers"],
                           capture_output=True, text=True, cwd=str(ROOT)).stdout.strip()
    if dirty and not a.smoke:
        log("REFUSED: uncommitted changes to the scorer, runner or tokenizers"); sys.exit(1)
    log(f"START {'smoke' if a.smoke else 'full'} families {a.families} commit {git}")
    for fam in a.families:
        fr = [r for r in rows if r["family"] == fam]
        if a.smoke:
            fr = fr[:1]
        for r in fr:
            try:
                run(r, 200 if a.smoke else None)
            except Exception as e:
                log(f"FAILED {r['name']}: {type(e).__name__}: {e}")
    log("FINISHED")


if __name__ == "__main__":
    main()
