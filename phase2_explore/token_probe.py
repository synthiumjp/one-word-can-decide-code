r"""
Exploratory token-level probe on the finished Phase 1A models (version 2).
Reads only; trains nothing. Stores raw per-token results so that any later
analysis (per pair, per token, per category, under any lexicon) can be done
without touching the GPU again.

What is stored
  Shared, once (items.json / items.npz):
    - the token ids of every Zorro sentence scored, per paradigm;
    - the held-out child-directed sentences used, which positions were masked
      (the same for every model), the true token at each, and two flags per
      line saying whether the same string occurs in the 25% / 50% training
      portions.
  Per run (runs/<run>.npz):
    - masked log-probability of every token of every scored Zorro sentence;
    - masked log-probability of the true token at every masked held-out position;
    - the model's mean predicted distribution over the vocabulary at those
      positions.
  At the end everything is packed into one file to attach.

Tokenisation and scoring are those of scripts/evaluate_zorro.py. For the two
filler-gap paradigms all 2,000 pairs are scored and the resulting accuracy is
checked against zorro_eval.json.

Usage (repo root, Windows PowerShell):
    py -3.12 phase2_explore\token_probe.py
Resume-safe: runs that already have a file are skipped.
"""
import argparse, hashlib, json, os, sys, time
from pathlib import Path
import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from transformers import RobertaForMaskedLM                 # noqa: E402
from evaluate_zorro import find_tokenizer                   # noqa: E402

FULL = ["filler-gap-wh_question_object", "filler-gap-wh_question_subject"]
SAMPLED = ["argument_structure-swapped_arguments", "island-effects-adjunct_island",
           "case-subjective_pronoun", "npi_licensing-matrix_question",
           "argument_structure-dropped_argument", "island-effects-coordinate_structure_constraint"]
VERSION = 2


def md5(path):
    return hashlib.md5(open(path, "rb").read()).hexdigest()


def atomic_savez(path, **arrays):
    tmp = str(path) + ".tmp.npz"
    np.savez_compressed(tmp, **arrays)
    os.replace(tmp, path)


def load_zorro_items(tok, zorro_dir, n_sampled, max_full=None):
    """Token ids (with [CLS]/[SEP]) of the sentences to score, identical for every run."""
    items = {}
    for name in FULL + SAMPLED:
        lines = [l.strip() for l in open(zorro_dir / f"{name}.txt", encoding="utf-8") if l.strip()]
        n_pairs = len(lines) // 2
        if name in FULL and max_full:
            idx = list(range(min(n_pairs, max_full)))
        elif name in FULL or n_sampled >= n_pairs:
            idx = list(range(n_pairs))
        else:
            idx = sorted(set(np.linspace(0, n_pairs - 1, n_sampled).round().astype(int).tolist()))
        enc = lambda s: tok(s, truncation=True, max_length=128)["input_ids"]
        items[name] = {"pair_index": idx,
                       "bad": [enc(lines[2 * i]) for i in idx],
                       "good": [enc(lines[2 * i + 1]) for i in idx]}
    return items


@torch.no_grad()
def batched_pll(model, tok, sentences, device, rows_per_batch=384):
    """
    Masked log-probability of every non-special token of every sentence.
    sentences: list of id lists including [CLS] and [SEP].
    Same quantity as ZorroScorer.compute_pseudo_log_likelihood, token by token;
    copies from several sentences share a padded batch.
    """
    special = {tok.cls_token_id, tok.sep_token_id, tok.pad_token_id}
    rows = []                                   # (sentence index, position)
    for s, ids in enumerate(sentences):
        rows.extend((s, p) for p in range(len(ids)) if ids[p] not in special)
    out = [[] for _ in sentences]
    for start in range(0, len(rows), rows_per_batch):
        chunk = rows[start:start + rows_per_batch]
        width = max(len(sentences[s]) for s, _ in chunk)
        batch = torch.full((len(chunk), width), tok.pad_token_id, dtype=torch.long)
        att = torch.zeros((len(chunk), width), dtype=torch.long)
        true = torch.empty(len(chunk), dtype=torch.long)
        pos = torch.empty(len(chunk), dtype=torch.long)
        for r, (s, p) in enumerate(chunk):
            ids = sentences[s]
            batch[r, :len(ids)] = torch.tensor(ids)
            att[r, :len(ids)] = 1
            true[r] = ids[p]; pos[r] = p
            batch[r, p] = tok.mask_token_id
        logits = model(input_ids=batch.to(device), attention_mask=att.to(device)).logits.float()
        ar = torch.arange(len(chunk), device=device)
        lp = torch.log_softmax(logits[ar, pos.to(device)], dim=-1)[ar, true.to(device)].tolist()
        for (s, _), v in zip(chunk, lp):
            out[s].append(v)
    return out


def build_heldout(tok, lines, n_sentences, seed=24680):
    """Fixed masked positions on held-out lines; identical for every model."""
    held = lines[-n_sentences:]
    gen = torch.Generator().manual_seed(seed)
    batches, line_idx, positions, true_ids = [], [], [], []
    for start in range(0, len(held), 64):
        enc = tok(held[start:start + 64], return_tensors="pt", padding=True, truncation=True, max_length=128)
        ids, att = enc["input_ids"], enc["attention_mask"]
        special = (ids == tok.cls_token_id) | (ids == tok.sep_token_id) | (ids == tok.pad_token_id)
        pick = (torch.rand(ids.shape, generator=gen) < 0.15) & (~special) & att.bool()
        if not pick.any():
            continue
        masked = ids.clone(); masked[pick] = tok.mask_token_id
        rows, cols = pick.nonzero(as_tuple=True)
        batches.append((masked, att, rows, cols, ids[rows, cols]))
        line_idx.extend((start + rows).tolist()); positions.extend(cols.tolist())
        true_ids.extend(ids[rows, cols].tolist())
    return held, batches, np.array(line_idx, np.int32), np.array(positions, np.int16), np.array(true_ids, np.int32)


@torch.no_grad()
def heldout_scores(model, batches, vocab, device):
    lps = []
    mass = torch.zeros(vocab, dtype=torch.float64, device=device)
    n = 0
    for masked, att, rows, cols, true in batches:
        logits = model(input_ids=masked.to(device), attention_mask=att.to(device)).logits.float()
        p = torch.softmax(logits[rows.to(device), cols.to(device)], dim=-1)
        lps.append(torch.log(p.gather(1, true.to(device).unsqueeze(1)).squeeze(1) + 1e-30).cpu())
        mass += p.sum(0).double(); n += p.shape[0]
    return torch.cat(lps).numpy(), (mass / max(n, 1)).cpu().numpy()


def flatten(lists):
    return np.array([v for l in lists for v in l], dtype=np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results-dir", default=str(ROOT / "results" / "phase1_direct"))
    ap.add_argument("--zorro-dir", default=str(ROOT / "data" / "zorro" / "Zorro" / "sentences" / "babyberta"))
    ap.add_argument("--childes", default=str(ROOT / "data" / "subsampled" / "childes_50pct" / "ao-childes.txt"))
    ap.add_argument("--childes-25", default=str(ROOT / "data" / "subsampled" / "childes_25pct" / "ao-childes.txt"))
    ap.add_argument("--out-dir", default=str(ROOT / "results" / "phase1_direct_token_probe"))
    ap.add_argument("--n-sampled-pairs", type=int, default=300)
    ap.add_argument("--max-full-pairs", type=int, default=None, help="testing only")
    ap.add_argument("--n-sentences", type=int, default=20000)
    ap.add_argument("--limit", type=int, default=None)
    a = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    results_dir, zorro_dir, out_dir = Path(a.results_dir), Path(a.zorro_dir), Path(a.out_dir)
    for p in (results_dir, zorro_dir, Path(a.childes)):
        if not p.exists():
            raise SystemExit(f"Not found: {p}")
    (out_dir / "runs").mkdir(parents=True, exist_ok=True)

    runs = sorted(d for d in results_dir.iterdir()
                  if d.is_dir() and (d / "final_model").exists() and (d / "run_meta.json").exists())
    if a.limit:
        runs = runs[:a.limit]
    if not runs:
        raise SystemExit("No finished runs found")
    tok = find_tokenizer(runs[0] / "final_model")
    tok_md5 = md5(runs[0] / "final_model" / "tokenizer.json")

    # ---- shared items -------------------------------------------------------
    lines = [l.strip() for l in open(a.childes, encoding="utf-8") if l.strip()]
    split = int(len(lines) * 0.95)                  # training code holds out the last 5%
    if a.n_sentences > len(lines) - split:
        raise SystemExit(f"--n-sentences {a.n_sentences} exceeds the held-out tail ({len(lines) - split} lines)")
    held, batches, h_line, h_pos, h_true = build_heldout(tok, lines, a.n_sentences)
    train50 = set(lines[:split])
    seen50 = np.array([s in train50 for s in held])
    seen25 = np.zeros(len(held), dtype=bool); have25 = Path(a.childes_25).exists()
    if have25:
        l25 = [l.strip() for l in open(a.childes_25, encoding="utf-8") if l.strip()]
        train25 = set(l25[:int(len(l25) * 0.95)])
        seen25 = np.array([s in train25 for s in held])
    items = load_zorro_items(tok, zorro_dir, a.n_sampled_pairs, a.max_full_pairs)
    settings = {"version": VERSION, "n_sampled_pairs": a.n_sampled_pairs, "max_full_pairs": a.max_full_pairs, "n_sentences": a.n_sentences,
                "tokenizer": "evaluate_zorro.find_tokenizer", "tokenizer_md5": tok_md5,
                "childes_lines": len(lines), "have_25pct_file": have25,
                "paradigms_full": FULL, "paradigms_sampled": SAMPLED}
    items_path = out_dir / "items.json"
    if items_path.exists():
        old = json.load(open(items_path))["settings"]
        if old != settings:
            raise SystemExit(f"{out_dir} was created with different settings; use a new --out-dir or delete it.\n"
                             f"old: {old}\nnew: {settings}")
    else:
        json.dump({"settings": settings, "zorro_items": items,
                   "vocab": [tok.convert_ids_to_tokens(i) for i in range(len(tok))],
                   "heldout_sentences": held}, open(items_path, "w"))
        atomic_savez(out_dir / "items.npz", heldout_line=h_line, heldout_pos=h_pos, heldout_true=h_true,
                     heldout_string_in_25pct_train=seen25, heldout_string_in_50pct_train=seen50)
    print(f"{len(runs)} runs found, device {device}; {len(h_true)} masked held-out tokens; "
          f"{sum(len(v['bad']) for v in items.values())} Zorro pairs per run")

    order = FULL + SAMPLED
    mismatch = []
    compared = 0
    for k, run in enumerate(runs):
        out_file = out_dir / "runs" / f"{run.name}.npz"
        if out_file.exists():
            continue
        t0 = time.time()
        if md5(run / "final_model" / "tokenizer.json") != tok_md5:
            raise SystemExit(f"{run.name}: tokenizer differs from the first run's")
        meta = json.load(open(run / "run_meta.json", encoding="utf-8-sig"))
        model = RobertaForMaskedLM.from_pretrained(run / "final_model").to(device).eval()
        arrays, acc = {}, {}
        for name in order:
            bad = batched_pll(model, tok, items[name]["bad"], device)
            good = batched_pll(model, tok, items[name]["good"], device)
            arrays[f"bad|{name}"] = flatten(bad).astype(np.float16)
            arrays[f"good|{name}"] = flatten(good).astype(np.float16)
            # exact sentence totals (the per-token arrays are rounded to 16 bits)
            arrays[f"total_bad|{name}"] = np.array([sum(x) for x in bad], dtype=np.float32)
            arrays[f"total_good|{name}"] = np.array([sum(x) for x in good], dtype=np.float32)
            acc[name] = float(np.mean([sum(g) > sum(b) for g, b in zip(good, bad)]))
        h_lp, vocab_mass = heldout_scores(model, batches, model.config.vocab_size, device)
        official = {}
        z = run / "zorro_eval.json"
        if z.exists():
            official = {p["paradigm"]: p["accuracy"] for p in json.load(open(z))["paradigm_results"]}
            for name in FULL:
                if name in official and not a.max_full_pairs:
                    compared += 1
                    if abs(official[name] - acc[name]) > 0.002:
                        mismatch.append((run.name, name, official[name], acc[name]))
        atomic_savez(out_file, heldout_lp=h_lp.astype(np.float16), vocab_mass=vocab_mass.astype(np.float32),
                     meta=np.array(json.dumps(meta)), accuracy=np.array(json.dumps(acc)),
                     official_accuracy=np.array(json.dumps(official)), **arrays)
        print(f"[{k + 1}/{len(runs)}] {run.name}  {time.time() - t0:.0f}s  "
              f"object {acc[FULL[0]]:.3f} (official {official.get(FULL[0], float('nan')):.3f})")
        del model

    # ---- pack ----------------------------------------------------------------
    files = sorted((out_dir / "runs").glob("*.npz"))
    names, metas, accs, packed = [], [], [], {}
    for f in files:
        d = np.load(f)
        names.append(f.stem); metas.append(str(d["meta"])); accs.append(str(d["accuracy"]))
        for key in d.files:
            if key not in ("meta", "accuracy", "official_accuracy"):
                packed.setdefault(key, []).append(d[key])
    packed = {k: np.stack(v) for k, v in packed.items()}
    common = dict(run_names=np.array(names), run_meta=np.array(metas), run_accuracy=np.array(accs))
    is_filler = lambda k: k.split("|")[-1] in FULL
    part1 = {k: v for k, v in packed.items() if "|" in k and is_filler(k)}
    part2 = {k: v for k, v in packed.items() if not ("|" in k and is_filler(k))}
    path1 = out_dir.parent / (out_dir.name + "_packed_filler.npz")
    path2 = out_dir.parent / (out_dir.name + "_packed_other.npz")
    atomic_savez(path1, items_json=np.array(open(items_path).read()), **common, **part1)
    atomic_savez(path2, **common, **dict(np.load(out_dir / "items.npz")), **part2)
    if mismatch:
        print(f"\nWARNING: {len(mismatch)} filler accuracies differ from zorro_eval.json by more than 0.002:")
        for m in mismatch[:10]:
            print("  ", m)
    elif compared:
        print(f"\nFiller accuracies match zorro_eval.json in all {compared} comparisons made in this session.")
    else:
        print("\nNo comparison with zorro_eval.json was made in this session.")
    print(f"Packed {len(files)} runs. Attach both files:")
    for p in (path1, path2):
        print(f"  {p}  ({p.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
