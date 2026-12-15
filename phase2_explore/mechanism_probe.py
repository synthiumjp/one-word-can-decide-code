"""
Exploratory mechanism probe on the finished Phase 1A models. Trains nothing and
changes nothing under results/phase1_direct; it only reads final_model,
run_meta.json and zorro_eval.json from each run and writes one JSON file.

For every run it records:
  A. per-paradigm Zorro accuracy (copied from zorro_eval.json);
  B. where on the filler-gap pairs the score difference comes from: the
     wh-word / complementiser token versus the rest of the sentence;
  C. how the model's output categories behave on held-out child-directed
     sentences, at unmasked and at masked positions, and how well those
     outputs parse under the real lexicon and under the run's own lexicon.

Usage (from the repo root, Windows PowerShell):
    py -3.12 phase2_explore\mechanism_probe.py
Resume-safe: runs already in the output file are skipped.
"""
import argparse, json, sys, time
from pathlib import Path
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from src.grammar.pcfg import PCFG                                   # noqa: E402
from src.grammar.inside_outside import DifferentiableInsideAlgorithm  # noqa: E402
from transformers import RobertaForMaskedLM, AutoTokenizer          # noqa: E402

LEXICONS = {
    "real": "lexicon.json",
    "99": "lexicon_random.json",
    "2026": "lexicon_random_additionpermutation2026.json",
    "31415": "lexicon_random_additionpermutation31415.json",
    "4101": "lexicon_rolepermuted_4101.json",
    "4102": "lexicon_rolepermuted_4102.json",
    "4103": "lexicon_rolepermuted_4103.json",
}
SPECIAL = {"[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", "<pad>", "<unk>", "<s>", "</s>", "<mask>", ""}
FILLER = ["filler-gap-wh_question_object", "filler-gap-wh_question_subject"]


def category_matrix(lexicon, tokenizer, nt_to_idx, device):
    """Same mapping rule as SoftLexicon in scripts/train_constrained.py."""
    M = torch.zeros(len(tokenizer), len(nt_to_idx))
    for tid in range(len(tokenizer)):
        s = tokenizer.decode([tid]).strip().lower()
        if s in SPECIAL or s not in lexicon:
            continue
        e = lexicon[s]
        cat = e.get("cat", "UNK") if isinstance(e, dict) else str(e)
        if cat in nt_to_idx:
            M[tid, nt_to_idx[cat]] = 1.0
    return M.to(device)


@torch.no_grad()
def token_pll(model, tok, sentence, device):
    """Per-token pseudo-log-likelihood, same scoring as scripts/evaluate_zorro.py."""
    ids = tok(sentence, return_tensors="pt", truncation=True, max_length=128)["input_ids"][0]
    special = {tok.cls_token_id, tok.sep_token_id, tok.pad_token_id}
    pos = [i for i in range(len(ids)) if ids[i].item() not in special]
    batch = ids.unsqueeze(0).repeat(len(pos), 1)
    for k, p in enumerate(pos):
        batch[k, p] = tok.mask_token_id
    logits = model(input_ids=batch.to(device)).logits.float()
    lp = torch.log_softmax(logits[torch.arange(len(pos)), pos], dim=-1)
    return [ids[p].item() for p in pos], lp[torch.arange(len(pos)), ids[pos].to(device)].tolist()


def filler_probe(model, tok, zorro_dir, n_pairs, device):
    wh_ids = {tok.convert_tokens_to_ids(w) for w in ("what", "who")}
    that_id = tok.convert_tokens_to_ids("that")
    out = {}
    for name in FILLER:
        lines = [l.strip() for l in open(zorro_dir / f"{name}.txt", encoding="utf-8") if l.strip()]
        agg = {k: 0.0 for k in ("n", "acc_full", "acc_function_word_only", "acc_rest_only",
                                "lp_wh_in_bad", "lp_that_in_good", "lp_rest_bad", "lp_rest_good",
                                "tokens_bad", "tokens_good")}
        for i in range(0, min(len(lines), 2 * n_pairs), 2):
            bad_ids, bad_lp = token_pll(model, tok, lines[i], device)
            good_ids, good_lp = token_pll(model, tok, lines[i + 1], device)
            wi = next((k for k, t in enumerate(bad_ids) if t in wh_ids), None)
            ti = next((k for k, t in enumerate(good_ids) if t == that_id), None)
            if wi is None or ti is None:
                continue
            fb, fg = bad_lp[wi], good_lp[ti]
            rb, rg = sum(bad_lp) - fb, sum(good_lp) - fg
            agg["n"] += 1
            agg["acc_full"] += (fg + rg) > (fb + rb)
            agg["acc_function_word_only"] += fg > fb
            agg["acc_rest_only"] += rg > rb
            agg["lp_wh_in_bad"] += fb; agg["lp_that_in_good"] += fg
            agg["lp_rest_bad"] += rb; agg["lp_rest_good"] += rg
            agg["tokens_bad"] += len(bad_ids); agg["tokens_good"] += len(good_ids)
        n = max(agg.pop("n"), 1)
        out[name] = {k: v / n for k, v in agg.items()}
        out[name]["n"] = n
    return out


@torch.no_grad()
def category_probe(model, tok, sentences, mats, insides, device, window=12, n_parse=300):
    """mats / insides: dict name -> matrix / inside algorithm ('real' always, 'own' if different)."""
    gen = torch.Generator().manual_seed(12345)
    acc = {}

    def add(k, v, w=1.0):
        a = acc.setdefault(k, [0.0, 0.0]); a[0] += float(v); a[1] += float(w)

    for start in range(0, len(sentences), 64):
        chunk = sentences[start:start + 64]
        enc = tok(chunk, return_tensors="pt", padding=True, truncation=True, max_length=128)
        ids, att = enc["input_ids"].to(device), enc["attention_mask"].to(device)
        special = (ids == tok.cls_token_id) | (ids == tok.sep_token_id) | (ids == tok.pad_token_id)
        word = (~special) & att.bool()

        # unmasked pass
        probs = torch.softmax(model(input_ids=ids, attention_mask=att).logits.float(), -1)
        add("unmasked_prob_of_input_token", probs.gather(2, ids.unsqueeze(-1)).squeeze(-1)[word].sum(), word.sum())
        for name, M in mats.items():
            cat = probs @ M
            row = M[ids]
            live = word & (row.sum(-1) > 0)
            dead = word & (row.sum(-1) == 0)
            add(f"unmasked_mass_on_input_category[{name}]", (cat * row).sum(-1)[live].sum(), live.sum())
            add(f"unmasked_mass_on_no_category_tokens_at_no_category_positions[{name}]",
                (1 - cat.sum(-1))[dead].sum(), dead.sum())
            add(f"unmasked_mass_on_no_category_tokens_at_category_positions[{name}]",
                (1 - cat.sum(-1))[live].sum(), live.sum())
            add(f"share_of_positions_with_no_category[{name}]", dead.sum(), word.sum())
            if start < n_parse:
                for b in range(ids.shape[0]):
                    m = int(word[b].sum().item())
                    n = min(m, window)
                    if n < 2:
                        continue
                    lc = torch.log(cat[b, 1:1 + n] + 1e-30)
                    lp = insides[name].compute_inside(["x"] * n, initial_scores=lc)
                    add(f"parse_log_prob_of_unmasked_outputs[{name}]", max(float(lp), -1e4))
                    hard = torch.log(M[ids[b, 1:1 + n]] + 1e-30)
                    lph = insides[name].compute_inside(["x"] * n, initial_scores=hard)
                    add(f"parse_log_prob_of_input_itself[{name}]", max(float(lph), -1e4))

        # masked pass (15% of word positions, fixed random stream)
        pick = (torch.rand(ids.shape, generator=gen) < 0.15).to(device) & word
        if pick.any():
            mids = ids.clone(); mids[pick] = tok.mask_token_id
            mp = torch.softmax(model(input_ids=mids, attention_mask=att).logits.float(), -1)
            add("masked_log_prob_of_true_token",
                torch.log(mp.gather(2, ids.unsqueeze(-1)).squeeze(-1)[pick] + 1e-30).sum(), pick.sum())
            for name, M in mats.items():
                cat = mp @ M
                row = M[ids]
                live = pick & (row.sum(-1) > 0)
                dead = pick & (row.sum(-1) == 0)
                add(f"masked_mass_on_true_category[{name}]", (cat * row).sum(-1)[live].sum(), live.sum())
                add(f"masked_mass_on_no_category_tokens_at_no_category_positions[{name}]",
                    (1 - cat.sum(-1))[dead].sum(), dead.sum())
    return {k: (v[0] / v[1] if v[1] else None) for k, v in acc.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results-dir", default=str(ROOT / "results" / "phase1_direct"))
    ap.add_argument("--zorro-dir", default=str(ROOT / "data" / "zorro" / "Zorro" / "sentences" / "babyberta"))
    ap.add_argument("--childes", default=str(ROOT / "data" / "subsampled" / "childes_50pct" / "ao-childes.txt"))
    ap.add_argument("--lexicon-dir", default=str(ROOT / "data" / "lexicon"))
    ap.add_argument("--out", default=str(ROOT / "results" / "phase1_direct_mechanism.json"))
    ap.add_argument("--n-pairs", type=int, default=300)
    ap.add_argument("--n-sentences", type=int, default=2000)
    ap.add_argument("--limit", type=int, default=None, help="probe only the first N runs (testing)")
    a = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    results_dir, zorro_dir, out_path = Path(a.results_dir), Path(a.zorro_dir), Path(a.out)
    for p in (results_dir, zorro_dir, Path(a.childes)):
        if not p.exists():
            raise SystemExit(f"Not found: {p}")

    # Held-out sentences: the end of the file, which training never saw (last 5% is validation).
    lines = [l.strip() for l in open(a.childes, encoding="utf-8") if l.strip()]
    held_out = lines[-a.n_sentences:]

    grammar = PCFG(); grammar.build_phase1_grammar()
    nt_to_idx = grammar.get_nonterminal_index()
    lex = {k: json.load(open(Path(a.lexicon_dir) / v, encoding="utf-8")) for k, v in LEXICONS.items()}
    insides = {k: DifferentiableInsideAlgorithm(grammar=grammar, lexicon_map=v, device=str(device))
               for k, v in lex.items()}

    done = json.load(open(out_path)) if out_path.exists() else {}
    runs = sorted(d for d in results_dir.iterdir()
                  if d.is_dir() and (d / "final_model").exists() and (d / "run_meta.json").exists())
    if a.limit:
        runs = runs[:a.limit]
    print(f"{len(runs)} runs found, {len(done)} already probed, device {device}")

    mats_cache = {}
    for k, run in enumerate(runs):
        if run.name in done:
            continue
        t0 = time.time()
        meta = json.load(open(run / "run_meta.json", encoding="utf-8-sig"))
        tok = AutoTokenizer.from_pretrained(run / "final_model")
        model = RobertaForMaskedLM.from_pretrained(run / "final_model").to(device).eval()
        if not mats_cache:
            mats_cache.update({name: category_matrix(l, tok, nt_to_idx, device) for name, l in lex.items()})
        lex_id = str(meta.get("lexicon_id", "none"))
        mats = {"real": mats_cache["real"]}
        ins = {"real": insides["real"]}
        if lex_id in mats_cache and lex_id != "real":
            mats["own"] = mats_cache[lex_id]; ins["own"] = insides[lex_id]

        rec = {"meta": meta}
        z = run / "zorro_eval.json"
        if z.exists():
            zj = json.load(open(z))
            rec["paradigm_accuracy"] = {p["paradigm"]: p["accuracy"] for p in zj["paradigm_results"]}
        rec["filler"] = filler_probe(model, tok, zorro_dir, a.n_pairs, device)
        rec["categories"] = category_probe(model, tok, held_out, mats, ins, device)
        done[run.name] = rec
        json.dump(done, open(out_path, "w"), indent=1)
        print(f"[{k + 1}/{len(runs)}] {run.name}  {time.time() - t0:.0f}s")
        del model

    # Summary by condition and data fraction (mean over runs)
    def mean(xs):
        xs = [x for x in xs if x is not None]
        return sum(xs) / len(xs) if xs else float("nan")
    groups = {}
    for name, r in done.items():
        key = (r["meta"].get("data_frac"), r["meta"].get("condition"))
        groups.setdefault(key, []).append(r)
    print("\n=== Summary (mean over runs) ===")
    for key in sorted(groups, key=str):
        g = groups[key]
        print(f"\n{key[0]}% data, {key[1]}  (n={len(g)})")
        for p in FILLER:
            f = lambda k: mean([r["filler"][p][k] for r in g])
            print(f"  {p.split('-')[-1]:22s} acc {f('acc_full'):.3f} | function word only {f('acc_function_word_only'):.3f}"
                  f" | rest only {f('acc_rest_only'):.3f} | lp that {f('lp_that_in_good'):.2f} wh {f('lp_wh_in_bad'):.2f}"
                  f" | rest good {f('lp_rest_good'):.2f} bad {f('lp_rest_bad'):.2f}")
        for ck in sorted({k for r in g for k in r["categories"]}):
            print(f"  {ck:75s} {mean([r['categories'].get(ck) for r in g]):.4f}")
    print(f"\nWrote {out_path}")


if __name__ == "__main__":
    main()
