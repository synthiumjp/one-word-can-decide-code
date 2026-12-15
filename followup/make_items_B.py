r"""Items for followup/PLAN_B.md: filler x gap quadruples with balanced token multisets.

Cells (frame: NAME EMBED that/WH the N1 AUX V [the N2] .):
    nn  NAME EMBED that the N1 AUX V the N2 .   grammatical
    fg  NAME EMBED WH   the N1 AUX V .          grammatical
    ng  NAME EMBED that the N1 AUX V .          ungrammatical
    fn  NAME EMBED WH   the N1 AUX V the N2 .   ungrammatical
nn + fg and ng + fn contain the same words (multiset), so any per-word preference cancels in the
balanced comparison S(nn) + S(fg) > S(ng) + S(fn).

Factors: filler WH in {what (N2 inanimate), who (N2 animate)} x vocabulary in {familiar, heldout}.
Familiar = names / nouns / transitive verbs that occur in exposure/items.json (BLiMP + Zorro);
held-out = words that do not occur there and occur >= 20 times in the 50% AO-CHILDES training text.
Word pools are hand-curated (lexicon categories are noisy) and filtered here; each familiar/held-out pair
of pools is cut to equal size by caliper matching on log frequency (|log ratio| <= 0.35), and the frequency summary is recorded.
Embedding verbs and auxiliaries are shared by both vocabularies. Transitive verbs must end an utterance in at most
10% of their training-text occurrences (an upper bound on object-less use, since wh-questions also end on the verb).

Usage (stdlib only):  python3 followup/make_items_B.py            -> followup/items_B.json, items_B_words.json
Tokenizer balance check (Windows python with transformers):  py -3.12 followup/make_items_B.py --check-tokenizer DIR
"""
import argparse, collections, json, math, random, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SEED, N_PER_CELL, MIN_FREQ, CALIPER, MAX_END_RATE = 20261210, 1000, 20, 0.35, 0.10
EMBED = ["knows", "forgot", "remembers", "found out", "figured out"]
AUX = ["could", "should", "would", "will", "can", "might"]
POOLS = {
    "names": (["sarah", "william", "adam", "peter", "joseph", "thomas", "paul", "sally", "sam", "eric", "michael",
               "david", "john", "mary", "george", "donald"],
              ["ross", "naima", "alex", "ethan", "nathaniel", "manuela", "max", "matthew", "ursula", "bob", "ryan",
               "bert", "robin", "tom", "mike", "emma", "katie", "ruby", "harry", "lucy"]),
    "animate": (["boy", "girl", "lady", "man", "woman", "teacher", "doctor", "child", "friend", "brother", "sister",
                 "dog", "cat", "bear", "horse", "duck", "bird", "pig", "lion", "mouse", "sheep", "chicken", "turtle",
                 "snake", "rabbit", "person"],
                ["kid", "bunny", "monkey", "cow", "tiger", "elephant", "frog", "puppy", "kitty", "clown", "farmer",
                 "policeman", "fireman", "nurse", "queen", "princess", "witch", "cowboy", "aunt", "kitten", "pony",
                 "monster", "kittie", "doggie", "horsie", "donkey", "fox", "lamb", "kangaroo", "giraffe", "birdie"]),
    "inanimate": (["book", "car", "ball", "box", "chair", "picture", "hat", "truck", "train", "paper", "cup", "apple",
                   "toy", "cake", "egg", "boat", "ring", "camera", "window", "pen", "shoe", "banana", "dress", "bread",
                   "plate", "mirror", "shirt", "engine", "present", "pie"],
                  ["bottle", "spoon", "button", "phone", "letter", "puzzle", "cookie", "cheese", "bag", "tape",
                   "airplane", "microphone", "brush", "table", "tree", "juice", "sandwich", "blanket", "pillow",
                   "crayon", "sock", "block", "towel", "hammer", "basket", "balloon", "candle", "pencil", "house", "bed",
                   "doll", "bowl", "wheel", "backpack"]),
    "verbs": (["use", "bring", "keep", "take", "need", "find", "make", "fix", "wear", "carry", "lift", "wash", "hit",
               "love"],
              ["hold", "throw", "build", "feed", "grab", "dump", "wipe", "fill", "borrow", "pull", "touch", "cover",
               "squeeze"]),
}
CAT = {"names": "Name", "animate": "N", "inanimate": "N", "verbs": "V"}


def load():
    items = json.load(open(ROOT / "exposure/items.json", encoding="utf-8"))["items"]
    fam = collections.Counter(w for x in items for s in (x["good"], x["bad"]) for w in s.lower().split())
    lex = json.load(open(ROOT / "data/lexicon/lexicon.json", encoding="utf-8"))
    freq, end = collections.Counter(), collections.Counter()
    for line in open(ROOT / "data/subsampled/childes_50pct/ao-childes.txt", encoding="utf-8"):
        t = line.lower().split()
        freq.update(t)
        for i, w in enumerate(t):   # verb not followed by a word: an upper bound on object-less use
            nx = t[i + 1] if i + 1 < len(t) else "."
            if not nx.isalpha():
                end[w] += 1
    end_rate = {w: end[w] / freq[w] for w in POOLS["verbs"][0] + POOLS["verbs"][1] if freq[w]}
    return fam, lex, freq, end_rate


def pools(fam, lex, freq, end_rate):
    out, summary = {}, {}
    for key, (F, H) in POOLS.items():
        ok = lambda w: (w.isalpha() and (lex.get(w) or {}).get("cat") == CAT[key] and freq[w] >= MIN_FREQ
                        and (key != "verbs" or end_rate.get(w, 1.0) <= MAX_END_RATE))
        Fk = [w for w in F if ok(w) and fam[w] > 0]
        Hk = [w for w in H if ok(w) and fam[w] == 0]
        dropped = sorted(set(F) - set(Fk)) + sorted(set(H) - set(Hk))
        # caliper matching: all familiar x held-out pairs with |log freq ratio| <= CALIPER, taken greedily from the
        # closest, each word used once; words without a partner within the caliper are left out
        cand = sorted((abs(math.log(freq[f]) - math.log(freq[h])), f, h) for f in Fk for h in Hk
                      if abs(math.log(freq[f]) - math.log(freq[h])) <= CALIPER)
        used, pairs = set(), []
        for _, f, h in cand:
            if f not in used and h not in used:
                used |= {f, h}
                pairs.append((f, h))
        fsel, hsel = sorted(p[0] for p in pairs), sorted(p[1] for p in pairs)
        if len(pairs) < 5:
            raise SystemExit(f"pool {key}: only {len(pairs)} matched pairs")
        lf = lambda ws: sum(math.log(freq[w]) for w in ws) / len(ws)
        out[key] = {"familiar": fsel, "heldout": hsel}
        summary[key] = {"n": len(pairs), "mean_log_freq_familiar": round(lf(fsel), 3),
                        "mean_log_freq_heldout": round(lf(hsel), 3), "dropped_by_filters": dropped,
                        "unmatched": sorted(set(Fk + Hk) - {w for p in pairs for w in p}),
                        "pairs": pairs}
    return out, summary


def build(P):
    rng = random.Random(SEED)
    quads, seen = [], set()
    for wh in ["what", "who"]:
        for voc in ["familiar", "heldout"]:
            n2pool = P["inanimate" if wh == "what" else "animate"][voc]
            k = 0
            while k < N_PER_CELL:
                nm, emb, aux = rng.choice(P["names"][voc]), rng.choice(EMBED), rng.choice(AUX)
                v, n1 = rng.choice(P["verbs"][voc]), rng.choice(P["animate"][voc])
                n2 = rng.choice([x for x in n2pool if x != n1])
                key = (wh, voc, nm, emb, aux, v, n1, n2)
                if key in seen:
                    continue
                seen.add(key)
                head = f"{nm} {emb}"
                quads.append({"filler": wh, "vocab": voc,
                              "nn": f"{head} that the {n1} {aux} {v} the {n2} .",
                              "fg": f"{head} {wh} the {n1} {aux} {v} .",
                              "ng": f"{head} that the {n1} {aux} {v} .",
                              "fn": f"{head} {wh} the {n1} {aux} {v} the {n2} ."})
                k += 1
    return quads


def check_words(quads):
    for q in quads:
        g = collections.Counter(q["nn"].split() + q["fg"].split())
        b = collections.Counter(q["ng"].split() + q["fn"].split())
        assert g == b, q
    assert len({(q["nn"], q["fg"]) for q in quads}) == len(quads), "duplicate quadruples"


def check_tokenizer(quads, tok_dir):
    from transformers import AutoTokenizer, PreTrainedTokenizerFast
    p = Path(tok_dir)
    tok = (PreTrainedTokenizerFast(tokenizer_file=str(p / "tokenizer.json")) if (p / "tokenizer.json").exists()
           and not (p / "tokenizer_config.json").exists() else AutoTokenizer.from_pretrained(str(p)))
    bad = 0
    for q in quads:
        enc = lambda s: tok(s, add_special_tokens=False)["input_ids"]
        g = collections.Counter(enc(q["nn"]) + enc(q["fg"]))
        b = collections.Counter(enc(q["ng"]) + enc(q["fn"]))
        bad += g != b
    print(f"{tok_dir}: {bad} of {len(quads)} quadruples unbalanced at token level")
    return bad


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check-tokenizer", nargs="*", default=None)
    a = ap.parse_args()
    fam, lex, freq, end_rate = load()
    P, summary = pools(fam, lex, freq, end_rate)
    for k in P:
        assert not set(P[k]["familiar"]) & set(P[k]["heldout"])
    quads = build(P)
    check_words(quads)
    if a.check_tokenizer is not None:
        sys.exit(1 if any(check_tokenizer(quads, d) for d in a.check_tokenizer) else 0)
    (ROOT / "followup/items_B_words.json").write_text(json.dumps(
        {"seed": SEED, "min_freq": MIN_FREQ, "caliper_log_ratio": CALIPER, "max_verb_end_rate": MAX_END_RATE,
         "verb_end_rate": {w: round(r, 4) for w, r in end_rate.items()}, "embed": EMBED, "aux": AUX, "pools": P, "summary": summary},
        indent=1), encoding="utf-8")
    (ROOT / "followup/items_B.json").write_text(json.dumps({"seed": SEED, "n_per_cell": N_PER_CELL,
                                                            "quads": quads}, indent=0), encoding="utf-8")
    # the same items as pairs, in the exposure/items.json format, so the existing scorers can be reused:
    # pair "nogap" = (nn good, fn bad); pair "gap" = (fg good, ng bad); balanced = margin_nogap + margin_gap > 0
    pairs = []
    for i, q in enumerate(quads):
        par = f"{q['filler']}_{q['vocab']}"
        pairs.append({"bench": "B", "paradigm": f"{par}_nogap", "pair_id": i, "good": q["nn"], "bad": q["fn"]})
        pairs.append({"bench": "B", "paradigm": f"{par}_gap", "pair_id": i, "good": q["fg"], "bad": q["ng"]})
    import hashlib
    sha = hashlib.sha256(json.dumps(pairs, sort_keys=True).encode("utf-8")).hexdigest()
    (ROOT / "followup/items_B_pairs.json").write_text(json.dumps({"items_sha256": sha, "items": pairs}, indent=0),
                                                      encoding="utf-8")
    for k, s in summary.items():
        print(k, s["n"], "logfreq F/H", s["mean_log_freq_familiar"], s["mean_log_freq_heldout"],
              "dropped", s["dropped_by_filters"])
    print(len(quads), "quadruples")


if __name__ == "__main__":
    main()
