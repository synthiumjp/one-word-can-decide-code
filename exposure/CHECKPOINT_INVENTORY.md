# Phase 4, step 3: public child-scale checkpoint inventory (1 Dec 2026)

Desk research by a Claude Code subagent: Hugging Face API file listings, model cards, config.json, and papers on arXiv or the ACL Anthology.
To confirm LM heads, it range-read pickled tensor names; no full weight files were downloaded.
V = verified on the HF page or in the paper; I = inferred.
The main session spot-checked four repos (rows 1, 5 and 6): weights and modelling code are present as reported.

**Bottom line:**
- There are 6 clean matched pairs. That nominally clears the threshold of about 5.
- They come from only 2 groups and 3 method families: the StructFormer parser network, Dyck pre-pretraining, and Tree-Planted Transformer (TPT) attention supervision.
- Another 9 pairs are usable with caveats, for about 15 in total.
- None of the papers reports per-paradigm Zorro results.
- Only Mita et al. 2026 reports BLiMP at the subtask level, so the per-paradigm gains must be computed by scoring the checkpoints ourselves.

## A. Clean usable pairs

| # | Paper | Baseline | Structural variant | Type / size / data | Match | Reported numbers |
|---|---|---|---|---|---|---|
| 1-2 | Momen, Arps & Kallmeyer 2023, arXiv 2310.20589 = 2023.conll-babylm.29 (V) | `omarmomen/transformer_base_final_2` | `omarmomen/structformer_s1_final_with_pos`, `omarmomen/structformer_s2_final_with_pos` | Masked LM, 12 layers, 768 dim, 32k BPE; ~110M vs ~133M parameters (I); BabyLM 2023 strict-small, 10M (V) | Same tokenizer, batch size, steps and pipeline (V); parameter count differs | 12 BLiMP categories (Table 3); no Zorro |
| 3-4 | Momen 2024 MSc thesis, arXiv 2403.09714 (V) | `omarmomen/tf_babylm_1` | `omarmomen/sf_babylm_1` (m=0), `omarmomen/sf_ip_babylm_1` (m=4) | Masked LM, 8 layers, 512 dim, 16k BPE; ~34M vs ~41M (I); 10M (V) | Same setup (V); parameter count differs | 12 BLiMP categories plus the BLiMP supplement |
| 5 | Yang, Bisazza, Schneider & Wilcox 2026, arXiv 2602.09992 (V); HF collection `xiulinyang/posh-bench` | `xiulinyang/linear_only_chunk_{0,96,128}` | `xiulinyang/linear_dyck_chunk_{0,96,128}` (shuffled k-Dyck pre-pretraining) | Causal GPT-2-mini, 29.6M parameters; "BABY/filter" 10M (V) | Same hyperparameters, 3 seeds (V); pairing taken from repo names (I) | BLiMP and Zorro macro averages only |
| 6 | same paper | `xiulinyang/linear_only_{0,96,128}` (sentence-level) | `xiulinyang/TPT_10Mf_{0,96,128}` | as above; plain GPT-2 at inference (V) | Sentence-level baseline is the match (I) | as above |

**Flags:**
- **Row 6:**
  - `TPT_10Mf_0`'s training.log says seed=128, so the seed labels may be wrong.
  - TPT adds `<s>` and `<eos>` tokens (vocab 32770), so scoring must copy its input format.
  - `linear_only_0` reports perplexity 3.37, against ~180 for the chunk models.
- **Momen models (rows 1-4):** all need `trust_remote_code`, and their code was written for transformers 4.18-4.34. Our environment runs 5.0, so expect porting work. Licence MIT.
- **xiulinyang models (rows 5-6):** no licence tag.

## B. Usable with caveats

- **7-10. Momen 2023, StructRoBERTa family:**
  - Pairs: `omarmomen/roberta_base_32k_final` (plain `RobertaForMaskedLM`) against `structroberta_{s1,s2,sx,sx2}_final`.
  - The baseline was uploaded after the paper, and the paper doesn't compare against it.
- **11-13. Mita, Müller-Eberstein, Yamaguchi & Oseki 2026, 2026.babylm-main.15:**
  - Pairs: `chemicaltree1092/gpt2-baseline-..._en_nld_zho_equal_seed0` against Dyck, MP-struct and BCC variants.
  - GPT-2 small, ~98M parameters.
  - Repo attribution is inferred, because the paper doesn't link the repos.
  - Only seed 0 of the baseline exists.
  - Training data is en/nl/zh 100M, so only about a third is English.
  - Reports 67 BLiMP subtasks.
- **14-15. Chesi et al. 2026 (NeTS Lab), 2026.babylm-main.53:**
  - Pairs: `NeTSlab/hawk_mopbf_en_nl_zh_equal` against `hawk_{film,switch}_mopbf_...`.
  - Custom Hawk RNN and MorPiece tokenizer.
  - Multilingual data; category-level results only.
- **Non-structural positive control (not counted): Renduchintala & Bhatia 2026, arXiv 2604.17930:**
  - GPT-2 124M on 100M FineWeb tokens, with targeted synthetic BLiMP data at 1%.
  - Covers 9 paradigms, including `only_npi_scope`.
  - The pure-FineWeb baseline is not on HF; the 1% random-synthetic model serves as the baseline.

## C. Near-misses

| Candidate | Why it fails |
|---|---|
| CLIMB / MAO-CLIMB POS curricula (`cambridge-climb/*`) | Saved without `lm_head` tensors, so they can't be scored |
| ELC-ParserBERT (`RufusB/ELC_ParserBERT_10M`) | No matched baseline |
| McGill POS-tree bias | HF organisation returns 404 |
| Chen & Portelance 2023 | Baseline not released |
| POS curriculum masking (`3van/*`) | Repos have no weights |
| Syntactic Smoothing | Repo is empty |
| Oba et al. 2023 | No baseline |
| Pushdown Layers | One raw `model.pt`, no baseline |
| MissUG | 0.7B parameters; baselines not released |
| Hu et al. 2025 (pythia-160m on C4) | Not child scale; no LM head |
| Goldfish Dyck series | No paper |
| Wang et al. 2026 (arXiv 2610.16837) | 0.8B+ tokens; no checkpoints |
| Güven et al. 2025, Kumar et al. 2025 | No checkpoints |
| MicroBERT | Not English |
| BabyBERTa and the BabyLM organiser baselines | No structural twin |

## Implication for venue (PLAN.md step 3 rule)

- The count of about 6 clean pairs clears the threshold only barely, and the families are narrow: two masked StructFormer variants and two causal GPT-2-mini variants.
- A credible checkpoint re-analysis would cover rows 1-6, plus Mita et al. (subtask-level BLiMP gives a published per-paradigm check).
- It would add Renduchintala & Bhatia as a positive control, because its targeted data should load on critical tokens by construction.
- The engineering risk is the Momen custom code under transformers 5.0.
