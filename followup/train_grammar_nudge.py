r"""Grammar loss (scripts/train_constrained.py, unmodified) plus the positional nudge of nudge/train_nudge.py.

followup/PLAN_A.md, section 3. The frozen trainer is imported, not copied. Three of its module globals are
replaced for the duration of its main():
  * CHILDESDataset -> the training set (first call) is nudge/train_nudge.NudgeDataset, which yields the same
    token ids plus per-token context fields; the validation set (second call) is the original class.
  * MLMCollator    -> the original collator, plus stacking of the context fields when a batch carries them.
  * ConstrainedTrainer -> a subclass whose train() is ConstrainedTrainer.train with one added term per step:
    the nudge term of NudgeTrainer (lam * mean -log p(w) for lam > 0; |lam| * mean -log(1-p(w)) for lam < 0),
    over masked word-initial positions whose previous word has the chosen category.
With no --nudge-word, nothing is replaced and train_constrained.main() runs as is. With --nudge-lambda 0 the
term is computed under no_grad for logging only, so the weights must equal train_constrained's (equivalence
check E-a, followup/tests/run_equivalence_A.py).

The context categories come from --nudge-lexicon (default: the real lexicon), independent of the grammar's
--lexicon-path, so that eligibility is identical in both arms of PLAN_A.

Usage: all train_constrained.py arguments, plus
  --nudge-word that --nudge-lambda -0.5 --nudge-context-category N [--nudge-lexicon data/lexicon/lexicon.json]
"""
import argparse
import importlib.util
import json
import subprocess
import sys
import time
from pathlib import Path

import torch

_here = Path(__file__).resolve().parent
_root = _here.parent


def _import_from_file(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# train_nudge imports train_constrained (as module "train_constrained"); reuse that one instance.
_nudge = _import_from_file("train_nudge", _root / "nudge" / "train_nudge.py")
tc = _nudge._constrained
NudgeDataset, NudgeCollator = _nudge.NudgeDataset, _nudge.NudgeCollator
eligibility_mask, aux_loss, unlikelihood_loss = _nudge.eligibility_mask, _nudge.aux_loss, _nudge.unlikelihood_loss
make_cat_codes, single_token_id = _nudge.make_cat_codes, _nudge.single_token_id

_ORIG_DATASET, _ORIG_COLLATOR, _ORIG_TRAINER = tc.CHILDESDataset, tc.MLMCollator, tc.ConstrainedTrainer
NUDGE = {}          # filled by main(): word, lam, context, lexicon, cat_codes


def _git_head():
    try:
        h = subprocess.run(["git", "-C", str(_root), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
        d = subprocess.run(["git", "-C", str(_root), "status", "--porcelain", "--", "followup", "nudge", "scripts"],
                           capture_output=True, text=True).stdout.strip()
        return {"git_head": h, "git_dirty_followup_nudge_scripts": bool(d)}
    except Exception as e:      # noqa: BLE001
        return {"git_error": str(e)}


class _DatasetFactory:
    """First construction = training set (with context fields); second = validation set (original)."""
    calls = 0

    def __new__(cls, texts, tokenizer, max_length):
        _DatasetFactory.calls += 1
        if _DatasetFactory.calls == 1:
            return NudgeDataset(texts, tokenizer, NUDGE["lexicon"], NUDGE["cat_codes"], max_length)
        if _DatasetFactory.calls == 2:
            return _ORIG_DATASET(texts, tokenizer, max_length)
        raise RuntimeError("CHILDESDataset constructed more than twice")


class _Collator:
    def __init__(self, tokenizer, mlm_probability):
        self.base = _ORIG_COLLATOR(tokenizer, mlm_probability)
        self.wrapped = NudgeCollator(self.base)

    def __call__(self, batch):
        if "nudge_start" in batch[0]:
            return self.wrapped(batch)
        return self.base(batch)


class GrammarNudgeTrainer(_ORIG_TRAINER):
    """ConstrainedTrainer.train with the nudge term added (marked NUDGE below); everything else verbatim."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.nudge_word_id = single_token_id(self.tokenizer, NUDGE["word"])
        self.nudge_lam = NUDGE["lam"]
        self.nudge_ctx = NUDGE["cat_codes"][NUDGE["context"]]
        self.nudge_log = {"step": [], "aux_nll": [], "n_eligible": [], "mean_logp": []}

    def train(self):
        print(f"\nStarting CONSTRAINED + NUDGE training for {self.config.max_steps:,} steps...")
        print(f"  Lambda (grammar weight): {self.lambda_constraint}  every {self.grammar_every_n_steps}")
        print(f"  NUDGE word {NUDGE['word']!r} id {self.nudge_word_id} lambda {self.nudge_lam} "
              f"context {NUDGE['context']} (code {self.nudge_ctx})")
        self.model.train()
        data_iter = iter(self.train_dataloader)
        start_time = time.time()
        running_mlm_loss = running_grammar_loss = running_total_loss = 0.0
        num_samples = grammar_steps_in_window = 0
        nud_aux = 0.0
        nud_n = 0
        nud_lp = 0.0

        while self.global_step < self.config.max_steps:
            try:
                batch = next(data_iter)
            except StopIteration:
                data_iter = iter(self.train_dataloader)
                batch = next(data_iter)
            batch = {k: v.to(self.device) for k, v in batch.items()}
            nudge_start = batch.pop("nudge_start")            # NUDGE
            nudge_prev = batch.pop("nudge_prev_cat")          # NUDGE

            is_grammar_step = (self.global_step % self.grammar_every_n_steps == 0)
            with torch.amp.autocast("cuda"):
                outputs = self.model(**batch)
                mlm_loss = outputs.loss

            if is_grammar_step:
                if self.aux_mode == "category":
                    grammar_loss, grammar_metrics = self._compute_category_loss(
                        logits=outputs.logits.float(), input_ids=batch['input_ids'],
                        labels=batch['labels'], attention_mask=batch['attention_mask'])
                else:
                    grammar_loss, grammar_metrics = self._compute_grammar_loss(
                        logits=outputs.logits.float(), input_ids=batch['input_ids'],
                        attention_mask=batch['attention_mask'])
                effective_lambda = self.lambda_constraint * self.grammar_every_n_steps
                total_loss = mlm_loss + effective_lambda * grammar_loss
                self._last_grammar_metrics = grammar_metrics
                running_grammar_loss += grammar_loss.item()
                grammar_steps_in_window += 1
            else:
                total_loss = mlm_loss

            # ---- NUDGE term (every step) ----
            elig = eligibility_mask(batch["labels"], nudge_start, nudge_prev, self.nudge_ctx)
            if self.nudge_lam != 0.0:
                aux, n_e, lp_sum = aux_loss(outputs.logits, elig, self.nudge_word_id)
                if n_e > 0:
                    if self.nudge_lam > 0:
                        total_loss = total_loss + self.nudge_lam * aux
                    else:
                        total_loss = total_loss + (-self.nudge_lam) * unlikelihood_loss(
                            outputs.logits, elig, self.nudge_word_id)
                    nud_aux += float(aux.detach())
            else:
                with torch.no_grad():
                    aux, n_e, lp_sum = aux_loss(outputs.logits.detach(), elig, self.nudge_word_id)
                    nud_aux += float(aux) if n_e > 0 else 0.0
            nud_n += n_e
            nud_lp += lp_sum
            # ---- end NUDGE ----

            self.scaler.scale(total_loss).backward()
            self.scaler.unscale_(self.optimizer)
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.config.max_grad_norm)
            self.scaler.step(self.optimizer)
            self.scaler.update()
            self.scheduler.step()
            self.optimizer.zero_grad()

            running_mlm_loss += mlm_loss.item()
            running_total_loss += total_loss.item()
            num_samples += 1
            self.global_step += 1

            if self.global_step % self.config.logging_steps == 0:
                avg_mlm = running_mlm_loss / num_samples
                avg_total = running_total_loss / num_samples
                avg_grammar = (running_grammar_loss / grammar_steps_in_window if grammar_steps_in_window > 0 else 0.0)
                elapsed = time.time() - start_time
                lr = self.scheduler.get_last_lr()[0]
                gm = self._last_grammar_metrics
                mlp = (nud_lp / nud_n) if nud_n > 0 else float("nan")
                print(f"Step {self.global_step:>6} | Total: {avg_total:.4f} | MLM: {avg_mlm:.4f} | "
                      f"Grammar: {avg_grammar:.4f} | Nudge aux {nud_aux / num_samples:.4f} nElig {nud_n} "
                      f"mean logp(w) {mlp:.4f} | LR: {lr:.2e} | {self.global_step / elapsed:.1f} steps/s | "
                      f"Scored: {gm['scored']}/{gm['attempted']}")
                self.train_losses.append(avg_total)
                self.mlm_losses.append(avg_mlm)
                self.grammar_losses.append(avg_grammar)
                for k, v in (("step", self.global_step), ("aux_nll", nud_aux / num_samples),
                             ("n_eligible", nud_n), ("mean_logp", mlp)):
                    self.nudge_log[k].append(v)
                running_mlm_loss = running_grammar_loss = running_total_loss = 0.0
                num_samples = grammar_steps_in_window = 0
                nud_aux, nud_n, nud_lp = 0.0, 0, 0.0

            if self.global_step % self.config.eval_steps == 0:
                self.evaluate()
                self.model.train()
            if self.global_step % self.config.save_steps == 0:
                self.save_checkpoint()

        self.save_checkpoint(final=True)
        with open(self.output_dir / "nudge_log.json", "w") as f:
            json.dump({**{k: v for k, v in NUDGE.items() if k in ("word", "lam", "context", "lexicon_path")},
                       "word_id": self.nudge_word_id, "log": self.nudge_log}, f, indent=1)
        print(f"\nConstrained + nudge training complete in {(time.time() - start_time) / 3600:.2f} hours")
        return self.train_losses


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    p = argparse.ArgumentParser(add_help=False)
    p.add_argument("--nudge-word", default=None)
    p.add_argument("--nudge-lambda", type=float, default=0.0)
    p.add_argument("--nudge-context-category", default="N")
    p.add_argument("--nudge-lexicon", default=str(_root / "data" / "lexicon" / "lexicon.json"))
    ns, rest = p.parse_known_args(argv)
    if ns.nudge_word is None:
        if ns.nudge_lambda != 0.0:
            raise SystemExit("ERROR: --nudge-lambda != 0 requires --nudge-word")
        sys.argv = ["train_constrained.py"] + rest
        return tc.main()
    lex = tc.load_lexicon(Path(ns.nudge_lexicon))
    codes = make_cat_codes(lex)
    if ns.nudge_context_category not in codes:
        raise SystemExit(f"ERROR: unknown category {ns.nudge_context_category!r}")
    NUDGE.update(word=ns.nudge_word, lam=ns.nudge_lambda, context=ns.nudge_context_category,
                 lexicon=lex, cat_codes=codes, lexicon_path=ns.nudge_lexicon)
    # record the nudge settings next to train_constrained's own config.json
    out = None
    if "--output-dir" in rest:
        out = Path(rest[rest.index("--output-dir") + 1])
        out.mkdir(parents=True, exist_ok=True)
        with open(out / "nudge_config.json", "w") as f:
            json.dump({"word": ns.nudge_word, "lambda": ns.nudge_lambda, "context": ns.nudge_context_category,
                       "nudge_lexicon": ns.nudge_lexicon, "script": "followup/train_grammar_nudge.py",
                       **_git_head()}, f, indent=2)
    tc.CHILDESDataset, tc.MLMCollator, tc.ConstrainedTrainer = _DatasetFactory, _Collator, GrammarNudgeTrainer
    try:
        sys.argv = ["train_constrained.py"] + rest
        return tc.main()
    finally:
        tc.CHILDESDataset, tc.MLMCollator, tc.ConstrainedTrainer = _ORIG_DATASET, _ORIG_COLLATOR, _ORIG_TRAINER


if __name__ == "__main__":
    sys.exit(main())
