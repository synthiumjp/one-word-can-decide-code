import json

with open("lexicon.json") as f:
    lex = json.load(f)

NUM_WORDS = {
    "one","two","three","four","five","six","seven","eight","nine","ten",
    "eleven","twelve","thirteen","fourteen","fifteen","sixteen","seventeen",
    "eighteen","nineteen","twenty","thirty","forty","fifty","sixty",
    "seventy","eighty","ninety","hundred","thousand","million"
}

for word, entry in lex.items():

    # Patch verbs missing num
    if entry["cat"] == "V":
        if "num" not in entry["features"]:
            entry["features"]["num"] = "both"

    # Patch numerical words
    if word in NUM_WORDS:
        entry["cat"] = "Det"
        if "features" not in entry:
            entry["features"] = {}
        entry["features"]["num"] = "pl"

with open("lexicon_patched.json", "w") as f:
    json.dump(lex, f, indent=2)
