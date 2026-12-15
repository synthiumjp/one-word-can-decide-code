r"""Critical-token decomposition for an external HF masked LM (phase 4, external replication).

Same scoring as exposure/score_pairs.py (masked pseudo-log-likelihood of every non-special
token, margin = sum lp(good) - sum lp(bad), critical = multiset token difference, rest =
margin - critical), but for an arbitrary Hugging Face model + its own tokenizer.

Differences forced by the external models (see report):
  * Rows are batched in groups of EQUAL sequence length, so no padding is ever used. The
    StructFormer remote code ignores attention_mask and treats token id 0 as padding, so
    padded batches would change the scores. (--rows-per-batch 1 gives fully independent
    scoring; the StructFormer parser also calibrates distances with a batch-wide max, see
    external/README notes in the report.)
  * The tokenizer is used exactly as shipped (tok(s) adds <s> ... </s>; mask token from the
    tokenizer; no prefix space unless the tokenizer adds one). The critical-token mask works
    on token ids, so any tokenizer works.

Usage (Windows python, GPU):
    py -3.12 exposure/external/score_external.py --model-dir <dir> --model-id omarmomen/x --name x
    py -3.12 exposure/external/score_external.py --model-id omarmomen/x --name x   # downloads top-level files
Writes results/exposure/external/<name>/{exposure_pairs.csv.gz, exposure_tokens.npz, meta.json,
paradigm_accuracy.json}. --limit N scores only the first N pairs (smoke test; writes to <name>_limitN).
"""
import argparse, csv, gzip, json, os, sys, time
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent.parent


def critical_mask(a, b):
    excess = Counter(a) - Counter(b)
    mask = []
    for t in a:
        if excess[t] > 0:
            mask.append(True); excess[t] -= 1
        else:
            mask.append(False)
    return mask


@torch.no_grad()
def token_scores(model, tok, sentences, device, rows_per_batch=128, log=None):
    """Masked log-prob of every non-special token; no padding (rows batched by equal length)."""
    special = set(tok.all_special_ids)
    out = [[] for _ in sentences]
    by_len = defaultdict(list)
    for s, ids in enumerate(sentences):
        for p in range(len(ids)):
            if ids[p] not in special:
                by_len[len(ids)].append((s, p))
    total = sum(len(v) for v in by_len.values()); done = 0; t0 = time.time()
    for L in sorted(by_len):
        rows = by_len[L]
        for start in range(0, len(rows), rows_per_batch):
            chunk = rows[start:start + rows_per_batch]
            batch = torch.empty((len(chunk), L), dtype=torch.long)
            pos = torch.empty(len(chunk), dtype=torch.long); true = torch.empty(len(chunk), dtype=torch.long)
            for r, (s, p) in enumerate(chunk):
                batch[r] = torch.tensor(sentences[s]); true[r] = sentences[s][p]; pos[r] = p
                batch[r, p] = tok.mask_token_id
            logits = model(input_ids=batch.to(device), attention_mask=torch.ones_like(batch).to(device)).logits
            logits = logits.reshape(len(chunk), L, -1)
            ar = torch.arange(len(chunk), device=device)
            lp = torch.log_softmax(logits[ar, pos.to(device)].float(), dim=-1)[ar, true.to(device)].tolist()
            for (s, p), v in zip(chunk, lp):
                out[s].append((p, v))
            done += len(chunk)
        if log and time.time() - t0 > 60:
            log(f"  {done}/{total} rows, {time.time()-t0:.0f}s"); t0 = time.time()
    res = []
    for o in out:
        o.sort(); res.append([v for _, v in o])
    return res


@torch.no_grad()
def causal_token_scores(model, seqs, bos_id, device, rows_per_batch=64, log=None):
    """log p(token | left context) for every token of every sequence (token ids, no specials).

    bos_id not None: the input is [bos] + ids and every token is scored (len(ids) values).
    bos_id None: the input is ids and the first token is not scored (len(ids)-1 values), the
    behaviour of minicons IncrementalLMScorer with bos_token=False (used by Yang et al.).
    Rows are batched by equal length, so no padding is used.
    """
    by_len = defaultdict(list)
    for s, ids in enumerate(seqs):
        by_len[len(ids)].append(s)
    out = [None] * len(seqs); total = len(seqs); done = 0; t0 = time.time()
    for L in sorted(by_len):
        rows = by_len[L]
        for start in range(0, len(rows), rows_per_batch):
            chunk = rows[start:start + rows_per_batch]
            ids = torch.tensor([seqs[r] for r in chunk], dtype=torch.long)
            inp = torch.cat([torch.full((len(chunk), 1), bos_id, dtype=torch.long), ids], 1) if bos_id is not None else ids
            logits = model(input_ids=inp.to(device), attention_mask=torch.ones_like(inp).to(device)).logits.float()
            if bos_id is not None:
                logits, tgt = logits[:, :-1], ids
            else:
                logits, tgt = logits[:, :-1], ids[:, 1:]
            tgt = tgt.to(device)
            lp = (logits.gather(-1, tgt.unsqueeze(-1)).squeeze(-1) - torch.logsumexp(logits, -1)).cpu().tolist()
            for r, v in zip(chunk, lp):
                out[r] = v
            done += len(chunk)
        if log and time.time() - t0 > 60:
            log(f"  {done}/{total} sequences, {time.time()-t0:.0f}s"); t0 = time.time()
    return out


def load_custom(model_dir, device):
    """Minimal adapter for old (transformers 4.x) remote-code models under transformers 5.

    The modelling .py shipped with the checkpoint (read and checked beforehand: only torch /
    transformers imports, no I/O) is imported from the local file and the module is built
    directly; PreTrainedModel.from_pretrained is bypassed because 5.x calls internals
    (all_tied_weights_keys) the old class lacks. Weights come from pytorch_model.bin with
    torch.load(weights_only=True) and are loaded with strict=True (tied output/embedding
    weight included), so any key mismatch is an error.
    """
    import importlib.util
    cfg = json.load(open(model_dir / "config.json"))
    mod_name, cls_name = cfg["auto_map"]["AutoModelForMaskedLM"].split(".")
    cfg_mod, cfg_cls = cfg["auto_map"]["AutoConfig"].split(".")
    assert mod_name == cfg_mod
    spec = importlib.util.spec_from_file_location(mod_name, model_dir / f"{mod_name}.py")
    mod = importlib.util.module_from_spec(spec); sys.modules[mod_name] = mod; spec.loader.exec_module(mod)
    CC = getattr(mod, cfg_cls)
    # the 2024 config classes assign num_labels before super().__init__, which transformers 5 rejects
    CC.num_labels = property(lambda s_: s_.__dict__.get("_nl", 1), lambda s_, v: s_.__dict__.__setitem__("_nl", v))
    config = CC(**{k: v for k, v in cfg.items() if k not in ("architectures", "auto_map")})
    model = getattr(mod, cls_name)(config)
    sd = torch.load(model_dir / "pytorch_model.bin", map_location="cpu", weights_only=True)
    res = model.load_state_dict(sd, strict=True)
    return model, {"loader": f"custom:{mod_name}.{cls_name}", "missing": list(res.missing_keys),
                   "unexpected": list(res.unexpected_keys)}


def load_fmt(model_dir, device):
    """Fleeting-memory transformer (fmtmodels/*, GENERALITY_PLAN.md section 2).

    The repo's modelling files (read in full 9 Dec 2026: torch / numpy / transformers imports only, no I/O) are imported as
    a local package. GPT.forward returns last-position logits unless targets are given, so the adapter passes
    targets = input ids (the loss is ignored) to get logits at every position. Weights from model.safetensors, loaded
    strictly except for (a) the tied lm_head / wte weight if only one copy was saved and (b) the attn.bias causal-mask
    buffer (a fixed lower-triangular matrix built by the constructor), both recorded.
    """
    import importlib.util
    from types import SimpleNamespace
    from safetensors.torch import load_file
    pkg = "fmt_remote"
    spec = importlib.util.spec_from_file_location(pkg, model_dir / "__init__.py", submodule_search_locations=[str(model_dir)])
    mod = importlib.util.module_from_spec(spec); sys.modules[pkg] = mod; spec.loader.exec_module(mod)
    import importlib
    cmod = importlib.import_module(f"{pkg}.configuration_fleetingmemorytransformers")
    mmod = importlib.import_module(f"{pkg}.modeling_fleetingmemorytransformers")
    cfg = json.load(open(model_dir / "config.json"))
    assert cfg["model_type"] == "fleetingmemorytransformers"
    config = cmod.GPTConfig(**{k: v for k, v in cfg.items() if k not in ("architectures", "model_type")})
    model = mmod.GPT(config)
    sd = load_file(str(model_dir / "model.safetensors"))
    if "lm_head.weight" not in sd and "transformer.wte.weight" in sd:
        sd["lm_head.weight"] = sd["transformer.wte.weight"]
    if "transformer.wte.weight" not in sd and "lm_head.weight" in sd:
        sd["transformer.wte.weight"] = sd["lm_head.weight"]
    res = model.load_state_dict(sd, strict=False)
    bad_missing = [k for k in res.missing_keys if not k.endswith("attn.bias")]
    assert not bad_missing and not res.unexpected_keys, (bad_missing, res.unexpected_keys)
    assert model.lm_head.weight.data_ptr() == model.transformer.wte.weight.data_ptr()

    class Adapter(torch.nn.Module):
        def __init__(self, m):
            super().__init__(); self.m = m
        def forward(self, input_ids, attention_mask=None):
            return SimpleNamespace(logits=self.m(input_ids, targets=input_ids)["logits"])
    return Adapter(model), {"loader": "fmt:modeling_fleetingmemorytransformers.GPT (targets=input_ids for full logits)",
                            "wm_mask": cfg.get("wm_mask"), "missing_buffers": list(res.missing_keys)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-id", default=None)
    ap.add_argument("--model-dir", type=Path, default=None, help="local snapshot (top-level files)")
    ap.add_argument("--revision", default=None)
    ap.add_argument("--name", required=True)
    ap.add_argument("--items", type=Path, default=ROOT / "exposure" / "items.json")
    ap.add_argument("--out-root", type=Path, default=ROOT / "results" / "exposure" / "external")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--rows-per-batch", type=int, default=128)
    ap.add_argument("--device", default=None)
    ap.add_argument("--fp16", action="store_true")
    ap.add_argument("--causal", action="store_true", help="causal LM: log p(token | left context)")
    ap.add_argument("--bos-id", type=int, default=None,
                    help="causal: token id prepended as context when the tokenizer does not add one (default tok.bos_token_id)")
    ap.add_argument("--papermetric", action="store_true",
                    help="causal: also compute accuracy as minicons bos_token=False, mean surprisal, first token unscored")
    ap.add_argument("--threads", type=int, default=None, help="torch CPU threads (default: half the cores)")
    ap.add_argument("--tokenizer-dir", type=Path, default=None, help="tokenizer files when the model repo has none (GENERALITY_PLAN)")
    ap.add_argument("--loader", default=None, choices=["fmt"], help="fmt: fleeting-memory transformer adapter (causal)")
    a = ap.parse_args()
    import transformers
    from transformers import AutoModelForMaskedLM, AutoTokenizer
    model_dir = a.model_dir
    revision = a.revision
    if model_dir is None:
        from huggingface_hub import snapshot_download
        model_dir = Path(snapshot_download(a.model_id, revision=revision, ignore_patterns=["*/*", "*.safetensors.index.json"]))
        revision = revision or model_dir.name
    elif revision is None and (model_dir / "REVISION").exists():
        revision = (model_dir / "REVISION").read_text().strip()
    device = torch.device(a.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    spec = json.load(open(a.items, encoding="utf-8"))
    items = spec["items"][: a.limit] if a.limit else spec["items"]
    tok = AutoTokenizer.from_pretrained(a.tokenizer_dir or model_dir)
    if a.causal or a.threads:
        torch.set_num_threads(a.threads or max(1, (os.cpu_count() or 2) // 2))
    if a.loader == "fmt":
        assert a.causal, "--loader fmt is a causal model"
        model, load_info = load_fmt(model_dir, device)
        model = model.to(device).eval()
    elif a.causal:
        from transformers import AutoModelForCausalLM
        cfg_json = json.load(open(model_dir / "config.json"))
        assert "auto_map" not in cfg_json, "custom modelling code: not loaded by the causal path"
        model, info = AutoModelForCausalLM.from_pretrained(model_dir, output_loading_info=True)
        assert not info.get("missing_keys"), f"weights not loaded: {sorted(info['missing_keys'])[:10]}"
        model = model.to(device).eval()
        load_info = {"loader": "AutoModelForCausalLM", "model_type": cfg_json.get("model_type"),
                     "unexpected_keys": sorted(info.get("unexpected_keys") or [])[:20]}
    elif "auto_map" in json.load(open(model_dir / "config.json")):
        model, load_info = load_custom(model_dir, device)
        model = model.to(device).eval()
    else:
        model = AutoModelForMaskedLM.from_pretrained(model_dir).to(device).eval()
        load_info = {"loader": "AutoModelForMaskedLM"}
    if a.fp16:
        model = model.half()
    log = lambda m: print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)
    special = set(tok.all_special_ids)
    causal_extra = {}
    if a.causal:
        # content ids = the tokenizer's own output with special tokens removed; context token =
        # the leading special token the tokenizer adds (Mita: <s>) or else --bos-id / tok.bos_token_id
        def enc(s):
            ids = tok(s, truncation=True, max_length=128)["input_ids"]
            return [t for t in ids if t not in special]
        probe = tok("The cat sat.")["input_ids"]
        tok_adds_bos = len(probe) > 0 and probe[0] in special
        bos_id = probe[0] if tok_adds_bos else (a.bos_id if a.bos_id is not None else tok.bos_token_id)
        assert bos_id is not None
        causal_extra = {"bos_id": bos_id, "bos_token": tok.convert_ids_to_tokens([bos_id])[0],
                        "tokenizer_adds_special": tok.convert_ids_to_tokens(probe),
                        "scored_tokens": "every non-special token given [bos]+left context; trailing eos not scored"}
        good = [enc(x["good"]) for x in items]; bad = [enc(x["bad"]) for x in items]
        log(f"{a.name}: {len(items)} pairs, device {device}, bos {bos_id}, example ids {good[0]}")
        lp_good = causal_token_scores(model, good, bos_id, device, min(a.rows_per_batch, 64), log)
        lp_bad = causal_token_scores(model, bad, bos_id, device, min(a.rows_per_batch, 64), log)
        if a.papermetric:
            pg = causal_token_scores(model, good, None, device, min(a.rows_per_batch, 64), log)
            pb = causal_token_scores(model, bad, None, device, min(a.rows_per_batch, 64), log)
    else:
        enc = lambda s: tok(s, truncation=True, max_length=128)["input_ids"]
        good = [enc(x["good"]) for x in items]; bad = [enc(x["bad"]) for x in items]
        log(f"{a.name}: {len(items)} pairs, device {device}, example ids {good[0]}")
        lp_good = token_scores(model, tok, good, device, a.rows_per_batch, log)
        lp_bad = token_scores(model, tok, bad, device, a.rows_per_batch, log)
    words = lambda ids: [t for t in ids if t not in special]

    rows, hits = [], defaultdict(list)
    mean_hits, pm_hits = defaultdict(list), defaultdict(list)
    if not (a.causal and a.papermetric):
        pg = pb = [None] * len(items)
    for x, g, b, lg, lb, pgi, pbi in zip(items, good, bad, lp_good, lp_bad, pg, pb):
        wg, wb = words(g), words(b)
        assert len(wg) == len(lg) and len(wb) == len(lb)
        mg, mb = critical_mask(wg, wb), critical_mask(wb, wg)
        margin = sum(lg) - sum(lb)
        crit = sum(v for v, m in zip(lg, mg) if m) - sum(v for v, m in zip(lb, mb) if m)
        rows.append({"bench": x["bench"], "paradigm": x["paradigm"], "pair_id": x["pair_id"],
                     "margin": round(margin, 5), "critical": round(crit, 5), "rest": round(margin - crit, 5),
                     "n_crit_good": sum(mg), "n_crit_bad": sum(mb),
                     "crit_good_tokens": " ".join(tok.convert_ids_to_tokens([t for t, m in zip(wg, mg) if m])),
                     "crit_bad_tokens": " ".join(tok.convert_ids_to_tokens([t for t, m in zip(wb, mb) if m]))})
        hits[(x["bench"], x["paradigm"])].append(margin > 0)
        if a.causal:
            mean_hits[(x["bench"], x["paradigm"])].append(sum(lg) / len(lg) > sum(lb) / len(lb))
            if a.papermetric:
                pm_hits[(x["bench"], x["paradigm"])].append(
                    (sum(pgi) / len(pgi) if pgi else 0.0) > (sum(pbi) / len(pbi) if pbi else 0.0))

    out = a.out_root / (a.name + (f"_limit{a.limit}" if a.limit else ""))
    out.mkdir(parents=True, exist_ok=True)
    flat = lambda L: np.array([v for s in L for v in s])
    lens = lambda L: np.array([len(s) for s in L], dtype=np.int32)
    np.savez_compressed(out / "exposure_tokens.npz", good_ids=flat([words(g) for g in good]).astype(np.int32),
                        bad_ids=flat([words(b) for b in bad]).astype(np.int32),
                        good_lp=flat(lp_good).astype(np.float32), bad_lp=flat(lp_bad).astype(np.float32),
                        good_len=lens(lp_good), bad_len=lens(lp_bad))
    with gzip.open(out / "exposure_pairs.csv.gz", "wt", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    acc = lambda v: sum(v) / len(v)
    per_bench = {}
    for (bn, _), v in hits.items():
        per_bench.setdefault(bn, []).extend(v)
    # paradigm-averaged accuracy per benchmark (each paradigm weighted equally)
    para_mean = {bn: float(np.mean([acc(v) for (b2, _), v in hits.items() if b2 == bn])) for bn in per_bench}
    json.dump({f"{b}/{p}": {"n": len(v), "accuracy": acc(v)} for (b, p), v in sorted(hits.items())},
              open(out / "paradigm_accuracy.json", "w"), indent=1)
    def summarise(h):
        pb_ = {}
        for (bn, _), v in h.items():
            pb_.setdefault(bn, []).extend(v)
        return {"overall": acc([x for v in h.values() for x in v]),
                "per_bench_pairs": {k: acc(v) for k, v in pb_.items()},
                "per_bench_paradigm_mean": {bn: float(np.mean([acc(v) for (b2, _), v in h.items() if b2 == bn])) for bn in pb_}}
    if a.causal:
        causal_extra["accuracy_mean_logprob_with_bos"] = summarise(mean_hits)
        if a.papermetric:
            causal_extra["accuracy_papermetric_nobos_mean"] = summarise(pm_hits)
            json.dump({f"{b}/{p}": {"n": len(v), "accuracy": acc(v)} for (b, p), v in sorted(pm_hits.items())},
                      open(out / "paradigm_accuracy_papermetric.json", "w"), indent=1)
    meta = {"name": a.name, "causal": a.causal, "causal_info": causal_extra, "model_id": a.model_id, "revision": revision, "model_dir": str(model_dir),
            "tokenizer_dir": str(a.tokenizer_dir) if a.tokenizer_dir else None,
            "tokenizer": {"class": type(tok).__name__, "vocab_size": len(tok), "mask_token": tok.mask_token,
                          "mask_token_id": tok.mask_token_id, "special_ids": sorted(special),
                          "adds_special": "tok(s) -> %s" % tok.convert_ids_to_tokens(good[0])[:2] + "..."},
            "load_info": load_info, "transformers": transformers.__version__, "torch": torch.__version__, "device": str(device),
            "rows_per_batch": a.rows_per_batch, "padding": "none (equal-length batches)",
            "items_sha256": spec["items_sha256"], "n_pairs": len(rows), "limit": a.limit,
            "accuracy_overall": acc([h for v in hits.values() for h in v]),
            "accuracy_per_bench_pairs": {k: acc(v) for k, v in per_bench.items()},
            "accuracy_per_bench_paradigm_mean": para_mean,
            "n_pairs_per_bench": {k: len(v) for k, v in per_bench.items()}}
    json.dump(meta, open(out / "meta.json", "w"), indent=2)
    log(f"{a.name}: done; overall {meta['accuracy_overall']:.4f} per-bench {meta['accuracy_per_bench_pairs']}")


if __name__ == "__main__":
    main()
