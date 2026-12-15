r"""
Exploratory test of the "category bias" reading. Trains nothing.

Question: can the Zorro results of each auxiliary-loss arm be reproduced from
the BASELINE model of the same seed by adding one fixed number per word
category to its output logits?

For every arm run A and the baseline run B with the same seed and data fraction:
  1. On held-out child-directed text (fixed masked positions, as in
     token_probe.py) measure A's mean predicted probability mass on each
     category of A's own lexicon (ten categories plus "no category").
  2. Find the eleven logit offsets which, added to B's logits by the category
     of each vocabulary token, make B's mean category masses on the same
     positions equal A's. The offsets do not depend on context or position.
  3. Re-score every Zorro pair with B plus those offsets, using the scoring of
     scripts/evaluate_zorro.py.

Two kinds of offset are tried. "class": the eleven per-category offsets,
also multiplied by 0.5, 2, 4 and 8 to see whether a shift of the same shape
but another size would do. "token": a separate offset for every token that
carries at least 0.01% of predicted mass in both models (the rest share their
category's offset). The token version is still context-free, but it can move
"that" without moving "the".

Predictions written down before this was run:
  P1. With the class offsets at their fitted size, offset(real) minus
      offset(random) on filler-gap object questions has the same sign as the
      actual real-minus-random gap in at least 6 of 8 seeds and is at least
      half its size on average.
  P2. The three role-permuted lexicons come out in the same order under
      offsets as their actual arms did (4101 highest).
  P3. offset(category_only) is close to the actual category_only arm.
  P4. (sanity check, not a test) the real arm's loss on
      argument_structure-swapped_arguments is not reproduced: both sentences
      of those pairs contain the same words, so a context-free shift cancels.
How to read failures: if P1 and P2 fail at the fitted size but hold at a larger
multiple, the shape is right and the size is not explained. If they fail for
class offsets but hold for token offsets, the bias is context-free but lexical,
not categorical. If they fail for both, the effect depends on context.

Usage (repo root, Windows PowerShell):
    py -3.12 phase2_explore\offset_test.py
Writes results\phase1_direct_offset_test.json and ..._offset_test_filler.npz.
Resume-safe per baseline run.
"""
import argparse, json, os, sys, time
from pathlib import Path
import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from transformers import RobertaForMaskedLM                 # noqa: E402
from evaluate_zorro import find_tokenizer                   # noqa: E402
from token_probe import build_heldout, md5                  # noqa: E402

CATS = ["Det", "N", "V", "Pro", "Name", "Adj", "Aux", "P", "Comp", "Wh", "none"]
LEXICONS = {"real": "lexicon.json", "99": "lexicon_random.json",
            "2026": "lexicon_random_additionpermutation2026.json",
            "31415": "lexicon_random_additionpermutation31415.json",
            "4101": "lexicon_rolepermuted_4101.json", "4102": "lexicon_rolepermuted_4102.json",
            "4103": "lexicon_rolepermuted_4103.json"}
SPECIAL = {"[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", "<pad>", "<unk>", "<s>", "</s>", "<mask>", ""}
FILLER = ["filler-gap-wh_question_object", "filler-gap-wh_question_subject"]
MIN_MASS = 1e-4      # classes with less target or baseline mass than this get offset 0
TOK_MIN = 1e-4       # token-level variant: own offset only if mean mass >= this in arm and baseline
SCALES = (0.5, 1, 2, 4, 8)   # class offsets multiplied by these (1 = fitted)


def class_matrix(lexicon, tok, vocab_size, device):
    """(vocab, 11) one-hot: category of each token under this lexicon (training's rule)."""
    M = torch.zeros(vocab_size, len(CATS))
    for tid in range(vocab_size):
        c = "none"
        if tid < len(tok):
            s = tok.decode([tid]).strip().lower()
            if s not in SPECIAL and s in lexicon:
                e = lexicon[s]
                c0 = e.get("cat", "UNK") if isinstance(e, dict) else str(e)
                if c0 in CATS[:-1]:
                    c = c0
        M[tid, CATS.index(c)] = 1.0
    return M.to(device)


@torch.no_grad()
def heldout_probs(model, batches, device):
    """Predicted distribution at every masked held-out position: (n, vocab) on device."""
    out = []
    for masked, att, rows, cols, _true in batches:
        logits = model(input_ids=masked.to(device), attention_mask=att.to(device)).logits.float()
        out.append(torch.softmax(logits[rows.to(device), cols.to(device)], dim=-1))
    return torch.cat(out)


def fit_offsets(base_class_mass, target, iters=500, tol=1e-7):
    """
    base_class_mass: (n, 11) baseline class masses per position (rows sum to 1).
    target: (11,) mean class masses to match.
    Returns offsets d (11,), with d[none] = 0, and the largest remaining mismatch.
    Classes too small to fit are left at 0 and excluded from the match.
    """
    base_mean = base_class_mass.mean(0)
    fit = (target > MIN_MASS) & (base_mean > MIN_MASS)
    fit[CATS.index("none")] = False
    d = torch.zeros(len(CATS), dtype=torch.float64, device=base_class_mass.device)
    M = base_class_mass.double(); t = target.double()
    for _ in range(iters):
        w = M * torch.exp(d)
        cur = (w / w.sum(1, keepdim=True)).mean(0)
        err = (cur - t)[fit].abs().max() if fit.any() else torch.tensor(0.0)
        if err < tol:
            break
        step = torch.log(t.clamp_min(1e-12)) - torch.log(cur.clamp_min(1e-12))
        d = torch.where(fit, (d + 0.7 * step).clamp(-6, 6), d)
    w = M * torch.exp(d)
    cur = (w / w.sum(1, keepdim=True)).mean(0)
    return d.float(), float((cur - t)[fit].abs().max()) if fit.any() else 0.0, cur.float()


def fit_groups(base_group_mass, target, ref, min_mass, iters=3000, tol=1e-7, clamp=12.0):
    """Same fixed-point iteration as fit_offsets for any partition of the vocabulary.
    base_group_mass (n, G), target (G,), ref = index of the group whose offset is fixed at 0."""
    M = base_group_mass.double(); t = target.double()
    fit = (t > min_mass) & (M.mean(0) > min_mass); fit[ref] = False
    d = torch.zeros(M.shape[1], dtype=torch.float64, device=M.device)
    for _ in range(iters):
        w = M * torch.exp(d)
        cur = (w / w.sum(1, keepdim=True)).mean(0)
        if not fit.any() or (cur - t)[fit].abs().max() < tol:
            break
        d = torch.where(fit, (d + 0.7 * (torch.log(t.clamp_min(1e-12)) - torch.log(cur.clamp_min(1e-12)))).clamp(-clamp, clamp), d)
    w = M * torch.exp(d); cur = (w / w.sum(1, keepdim=True)).mean(0)
    return d.float(), (float((cur - t)[fit].abs().max()) if fit.any() else 0.0), int(fit.sum())


def token_offsets(base_probs, arm_mean, cm):
    """Context-free per-TOKEN offsets (vocab,): own offset for every token with mean mass >= TOK_MIN in
    both models, one pooled offset per class for the rest. Nests the class model."""
    cls = cm.argmax(1)
    free = (arm_mean >= TOK_MIN) & (base_probs.mean(0) >= TOK_MIN)
    free_ids = free.nonzero().squeeze(1)
    group = cls + len(free_ids)                          # pooled class groups after the free tokens
    group[free_ids] = torch.arange(len(free_ids), device=cm.device)
    G = torch.zeros(cm.shape[0], len(free_ids) + len(CATS), device=cm.device)
    G[torch.arange(cm.shape[0], device=cm.device), group] = 1.0
    ref = len(free_ids) + CATS.index("none")
    dg, resid, nfit = fit_groups(base_probs @ G, arm_mean @ G, ref, min_mass=1e-6)
    return dg[group], resid, len(free_ids), float(arm_mean[free].sum())


def load_zorro(tok, zorro_dir):
    out = {}
    for f in sorted(zorro_dir.glob("*.txt")):
        lines = [l.strip() for l in open(f, encoding="utf-8") if l.strip()]
        enc = lambda s: tok(s, truncation=True, max_length=128)["input_ids"]
        out[f.stem] = {"bad": [enc(lines[i]) for i in range(0, len(lines) - 1, 2)],
                       "good": [enc(lines[i + 1]) for i in range(0, len(lines) - 1, 2)]}
    return out


@torch.no_grad()
def rescore(model, tok, sentences, offsets, device, rows_per_batch=384):
    """
    offsets: (T, vocab) float tensor on device; row t is added to every logit row.
    Returns plain (n_sent,), adjusted (T, n_sent) float64 on CPU, and the per-token adjusted
    log-probs (T, n_rows) float32 in sentence/position order (rows as in token_probe.batched_pll).
    """
    special = {tok.cls_token_id, tok.sep_token_id, tok.pad_token_id}
    rows = [(s, p) for s, ids in enumerate(sentences) for p in range(len(ids)) if ids[p] not in special]
    plain = torch.zeros(len(sentences), dtype=torch.float64)
    adj = torch.zeros(offsets.shape[0], len(sentences), dtype=torch.float64)
    per_tok = torch.zeros(offsets.shape[0], len(rows), dtype=torch.float32)
    dmax = offsets.max(1, keepdim=True).values
    E = torch.exp(offsets - dmax).T.contiguous()                         # (vocab, T)
    for start in range(0, len(rows), rows_per_batch):
        chunk = rows[start:start + rows_per_batch]
        width = max(len(sentences[s]) for s, _ in chunk)
        batch = torch.full((len(chunk), width), tok.pad_token_id, dtype=torch.long)
        att = torch.zeros((len(chunk), width), dtype=torch.long)
        true = torch.empty(len(chunk), dtype=torch.long); pos = torch.empty(len(chunk), dtype=torch.long)
        sent = torch.empty(len(chunk), dtype=torch.long)
        for r, (s, p) in enumerate(chunk):
            ids = sentences[s]
            batch[r, :len(ids)] = torch.tensor(ids); att[r, :len(ids)] = 1
            true[r] = ids[p]; pos[r] = p; sent[r] = s
            batch[r, p] = tok.mask_token_id
        logits = model(input_ids=batch.to(device), attention_mask=att.to(device)).logits.float()
        ar = torch.arange(len(chunk), device=device)
        logp = torch.log_softmax(logits[ar, pos.to(device)], dim=-1)          # (rows, vocab)
        true_d = true.to(device)
        lp = logp[ar, true_d]
        plain.index_add_(0, sent, lp.double().cpu())
        norm = torch.log(torch.exp(logp) @ E) + dmax.T                        # (rows, T)
        a = (lp[:, None] + offsets[:, true_d].T - norm)                       # (rows, T)
        per_tok[:, start:start + len(chunk)] = a.T.cpu()
        adj.index_add_(1, sent, a.T.double().cpu())
    return plain, adj, per_tok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results-dir", default=str(ROOT / "results" / "phase1_direct"))
    ap.add_argument("--zorro-dir", default=str(ROOT / "data" / "zorro" / "Zorro" / "sentences" / "babyberta"))
    ap.add_argument("--childes", default=str(ROOT / "data" / "subsampled" / "childes_50pct" / "ao-childes.txt"))
    ap.add_argument("--lexicon-dir", default=str(ROOT / "data" / "lexicon"))
    ap.add_argument("--out", default=str(ROOT / "results" / "phase1_direct_offset_test.json"))
    ap.add_argument("--n-sentences", type=int, default=20000)
    ap.add_argument("--max-pairs", type=int, default=None, help="testing only")
    ap.add_argument("--paradigms", default=None, help="testing only: comma-separated subset")
    a = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    results_dir, zorro_dir, out_path = Path(a.results_dir), Path(a.zorro_dir), Path(a.out)
    npz_path = out_path.with_name(out_path.stem + "_filler.npz")
    npz_other = out_path.with_name(out_path.stem + "_other.npz")
    runs = {}
    for d in sorted(results_dir.iterdir()):
        if d.is_dir() and (d / "final_model").exists() and (d / "run_meta.json").exists():
            runs[d.name] = (d, json.load(open(d / "run_meta.json", encoding="utf-8-sig")))
    baselines = [n for n, (_, m) in runs.items() if m["condition"] == "baseline"]
    if not baselines:
        raise SystemExit("No baseline runs found")
    first = runs[baselines[0]][0]
    tok = find_tokenizer(first / "final_model")
    tok_md5 = md5(first / "final_model" / "tokenizer.json")

    lines = [l.strip() for l in open(a.childes, encoding="utf-8") if l.strip()]
    if a.n_sentences > len(lines) - int(len(lines) * 0.95):
        raise SystemExit("--n-sentences exceeds the held-out tail")
    _held, batches, _hl, _hp, _ht = build_heldout(tok, lines, a.n_sentences)
    zorro = load_zorro(tok, zorro_dir)
    if a.paradigms:
        zorro = {k: v for k, v in zorro.items() if k in a.paradigms.split(",")}
    if a.max_pairs:
        zorro = {k: {s: v[s][:a.max_pairs] for s in v} for k, v in zorro.items()}

    # Row index, in rescore()'s output order, of the one token that differs within each filler pair.
    special_ids = {tok.cls_token_id, tok.sep_token_id, tok.pad_token_id}
    wh_ids = {tok.convert_tokens_to_ids("what"), tok.convert_tokens_to_ids("who")}
    that_id = tok.convert_tokens_to_ids("that")
    fw_rows = {}
    for par in FILLER:
        if par not in zorro:
            continue
        fw_rows[par] = {}
        for kind, wanted in (("bad", wh_ids), ("good", {that_id})):
            idx, offset = [], 0
            for ids in zorro[par][kind]:
                words = [t for t in ids if t not in special_ids]
                hits = [k for k, t in enumerate(words) if t in wanted]
                if len(hits) != 1:
                    raise SystemExit(f"{par} {kind}: expected exactly one function word, found {len(hits)}")
                idx.append(offset + hits[0]); offset += len(words)
            fw_rows[par][kind] = torch.tensor(idx)

    done = json.load(open(out_path)) if out_path.exists() else {"settings": None, "baselines": {}}
    settings = {"n_sentences": a.n_sentences, "max_pairs": a.max_pairs, "paradigms": sorted(zorro),
                "tokenizer_md5": tok_md5, "min_mass": MIN_MASS, "categories": CATS,
                "tok_min": TOK_MIN, "scales": list(SCALES), "childes": str(a.childes)}
    if done["settings"] not in (None, settings):
        raise SystemExit(f"{out_path} was made with different settings; delete it or use another --out")
    done["settings"] = settings
    filler_store = dict(np.load(npz_path)) if npz_path.exists() else {}
    if npz_other.exists():
        filler_store.update(dict(np.load(npz_other)))
    is_filler_key = lambda k: k.startswith("token_offsets|") or k.split("|")[-1] in FILLER
    class_mats = None
    print(f"{len(baselines)} baseline runs, {len(runs) - len(baselines)} arm runs, device {device}, "
          f"{sum(len(v['bad']) for v in zorro.values())} Zorro pairs")

    def official(run_dir):
        z = run_dir / "zorro_eval.json"
        return {p["paradigm"]: p["accuracy"] for p in json.load(open(z))["paradigm_results"]} if z.exists() else {}

    for b_name in baselines:
        if b_name in done["baselines"]:
            continue
        t0 = time.time()
        b_dir, b_meta = runs[b_name]
        arms = [n for n, (_, m) in runs.items()
                if m["condition"] != "baseline" and m["seed"] == b_meta["seed"] and m["data_frac"] == b_meta["data_frac"]]
        model = RobertaForMaskedLM.from_pretrained(b_dir / "final_model").to(device).eval()
        if class_mats is None:
            class_mats = {k: class_matrix(json.load(open(Path(a.lexicon_dir) / f, encoding="utf-8")),
                                          tok, model.config.vocab_size, device) for k, f in LEXICONS.items()}
        base_probs = heldout_probs(model, batches, device)                       # (n, vocab)
        base_class = {k: base_probs @ class_mats[k] for k in LEXICONS}
        targets, info = [], {}          # targets: (arm, variant, vocab offsets)
        for a_name in arms:
            a_dir, a_meta = runs[a_name]
            if md5(a_dir / "final_model" / "tokenizer.json") != tok_md5:
                raise SystemExit(f"{a_name}: tokenizer differs")
            cond = a_meta["condition"]
            if cond not in ("real_grammar", "random_grammar", "role_permuted_grammar", "category_only"):
                raise SystemExit(f"{a_name}: unknown condition {cond}")
            lex = "real" if cond in ("real_grammar", "category_only") else str(a_meta.get("lexicon_id"))
            if lex not in LEXICONS:
                raise SystemExit(f"{a_name}: unknown lexicon id {lex}")
            arm_model = RobertaForMaskedLM.from_pretrained(a_dir / "final_model").to(device).eval()
            arm_mean = heldout_probs(arm_model, batches, device).mean(0)         # (vocab,)
            del arm_model
            arm_mass = arm_mean @ class_mats[lex]
            d, resid, achieved = fit_offsets(base_class[lex], arm_mass)
            cls = class_mats[lex].argmax(1)
            for k in SCALES:
                targets.append((a_name, f"class_x{k:g}", (k * d)[cls]))
            dt, t_resid, n_free, free_mass = token_offsets(base_probs, arm_mean, class_mats[lex])
            targets.append((a_name, "token", dt))
            filler_store[f"token_offsets|{b_name}|{a_name}"] = dt.cpu().numpy().astype(np.float32)
            at_clamp = [c for c, x in zip(CATS, d.tolist()) if abs(x) > 5.99]
            if resid > 1e-5 or at_clamp:
                print(f"  WARNING {a_name}: fit residual {resid:.1e}, offsets at clamp: {at_clamp}")
            info[a_name] = {"condition": a_meta["condition"], "lexicon": lex,
                            "offsets": dict(zip(CATS, d.tolist())),
                            "arm_class_mass": dict(zip(CATS, arm_mass.tolist())),
                            "baseline_class_mass": dict(zip(CATS, base_class[lex].mean(0).tolist())),
                            "matched_class_mass": dict(zip(CATS, achieved.tolist())),
                            "fit_residual": resid, "arm_official_accuracy": official(a_dir),
                            "unfitted_classes": [c for c, x, y in zip(CATS, arm_mass.tolist(), base_class[lex].mean(0).tolist())
                                                 if c != "none" and (x <= MIN_MASS or y <= MIN_MASS)],
                            "token_fit": {"residual": t_resid, "n_free_tokens": n_free, "free_token_arm_mass": free_mass,
                                          "offsets_of": {w: float(dt[tok.convert_tokens_to_ids(w)])
                                                         for w in ("that", "what", "who", "the", "a")
                                                         if tok.convert_tokens_to_ids(w) is not None}}}
        del base_probs
        V = model.config.vocab_size
        # self-check rows: zero offsets, and one non-zero target re-done by brute force below
        T = torch.stack([torch.zeros(V, device=device)] + [t[2] for t in targets])
        acc_plain, acc_adj = {}, {n: {} for n in arms}
        for par, sents in zorro.items():
            pb, ab, tb = rescore(model, tok, sents["bad"], T, device)
            pg, ag, tg = rescore(model, tok, sents["good"], T, device)
            if (ab[0] - pb).abs().max() > 1e-3 or (ag[0] - pg).abs().max() > 1e-3:
                raise SystemExit("self-check failed: zero offsets changed the scores")
            acc_plain[par] = float((pg > pb).double().mean())
            for t, (a_name, variant, _) in enumerate(targets):
                acc_adj[a_name].setdefault(variant, {})[par] = float((ag[t + 1] > ab[t + 1]).double().mean())
                if par in FILLER:
                    filler_store[f"{b_name}|{a_name}|{variant}|{par}"] = (ag[t + 1] - ab[t + 1]).numpy().astype(np.float32)
                    if variant in ("class_x1", "token"):
                        filler_store[f"fw_bad|{b_name}|{a_name}|{variant}|{par}"] = tb[t + 1][fw_rows[par]["bad"]].numpy()
                        filler_store[f"fw_good|{b_name}|{a_name}|{variant}|{par}"] = tg[t + 1][fw_rows[par]["good"]].numpy()
                elif variant in ("class_x1", "token"):            # other paradigms: margins, 16-bit
                    filler_store[f"{b_name}|{a_name}|{variant}|{par}"] = (ag[t + 1] - ab[t + 1]).numpy().astype(np.float16)
            if par not in FILLER:
                filler_store[f"{b_name}|plain|{par}"] = (pg - pb).numpy().astype(np.float16)
            if par in FILLER:
                filler_store[f"{b_name}|plain|{par}"] = (pg - pb).numpy().astype(np.float32)
                filler_store[f"fw_bad|{b_name}|plain|{par}"] = tb[0][fw_rows[par]["bad"]].numpy()
                filler_store[f"fw_good|{b_name}|plain|{par}"] = tg[0][fw_rows[par]["good"]].numpy()
        if targets:                                   # brute-force check of one adjusted score
            ids = next(iter(zorro.values()))["good"][0]; p = 1; dvec = targets[0][2]
            x = torch.tensor([ids], device=device); x[0, p] = tok.mask_token_id
            with torch.no_grad():
                ref = float(torch.log_softmax(model(input_ids=x).logits[0, p].float() + dvec, -1)[ids[p]])
            _, _, tk = rescore(model, tok, [ids], dvec[None], device)
            if abs(ref - float(tk[0, 0])) > 1e-3:
                raise SystemExit(f"self-check failed: offset rescoring {float(tk[0, 0])} vs brute force {ref}")
        for a_name in arms:
            info[a_name]["offset_baseline_accuracy"] = acc_adj[a_name]["class_x1"]
            info[a_name]["offset_baseline_accuracy_variants"] = acc_adj[a_name]
        done["baselines"][b_name] = {"meta": b_meta, "plain_accuracy": acc_plain,
                                     "official_accuracy": official(b_dir), "arms": info}
        for path, keep in ((npz_path, True), (npz_other, False)):
            tmpn = str(path) + ".tmp.npz"
            np.savez_compressed(tmpn, **{k: v for k, v in filler_store.items() if is_filler_key(k) == keep})
            os.replace(tmpn, path)
        tmp = str(out_path) + ".tmp"
        with open(tmp, "w") as f:
            json.dump(done, f)
        os.replace(tmp, out_path)            # json last: a baseline counts as done only once its npz is saved
        off = official(b_dir)
        worst = max([abs(acc_plain[p] - off[p]) for p in acc_plain if p in off], default=float("nan"))
        if worst > 0.002 and not a.max_pairs:
            print(f"  WARNING {b_name}: baseline accuracy differs from zorro_eval.json by up to {worst:.4f}")
        print(f"{b_name}: {len(arms)} arms, {time.time() - t0:.0f}s, "
              f"largest difference from official baseline accuracy {worst:.4f}, "
              f"largest fit residual {max(v['fit_residual'] for v in info.values()):.1e}")
        del model

    # ---- summary -------------------------------------------------------------
    def mean(x): return sum(x) / len(x) if x else float("nan")
    for frac in (50, 25):
        rows = {}
        for b in done["baselines"].values():
            if b["meta"]["data_frac"] != frac:
                continue
            for a_name, v in b["arms"].items():
                key = v["condition"] + (":" + v["lexicon"] if v["condition"] in ("random_grammar", "role_permuted_grammar") else "")
                rows.setdefault(key, []).append((v, b))
        if not rows:
            continue
        for par in [p for p in FILLER + ["argument_structure-swapped_arguments"] if p in done["settings"]["paradigms"]]:
            print(f"\n=== {frac}% data, {par}: accuracy (%), mean over seeds ===")
            print(f"{'arm':32s} {'baseline':>9s} {'+class':>7s} {'+token':>7s} {'+cls x2':>7s} {'+cls x4':>7s} {'actual arm':>11s}")
            for key in sorted(rows):
                vs = rows[key]
                print(f"{key:32s} {100 * mean([b['plain_accuracy'][par] for _, b in vs]):9.1f} "
                      + "".join(f"{100 * mean([v['offset_baseline_accuracy_variants'][var][par] for v, _ in vs]):8.1f}"
                                for var in ("class_x1", "token", "class_x2", "class_x4")) + " "
                      f"{100 * mean([v['arm_official_accuracy'].get(par, float('nan')) for v, _ in vs]):11.1f}")
    print("\nAttach these three files:")
    for p in (out_path, npz_path, npz_other):
        print(f"  {p}  ({p.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
