import argparse, json, os, random
from datasets import load_dataset

# Belebele config -> our lang code
CFG = {"en": "eng_Latn", "ne": "npi_Deva", "rom": "npi_Latn"}

ap = argparse.ArgumentParser()
ap.add_argument("--n", type=int, default=20)
ap.add_argument("--out", default="data/items.jsonl")
ap.add_argument("--seed", type=int, default=0)
a = ap.parse_args()

sets = {}
for lang, cfg in CFG.items():
    try:
        sets[lang] = load_dataset("facebook/belebele", cfg, split="test")
    except Exception as e:  # npi_Latn is missing upstream -> romanized gap, see plan
        print(f"skip {lang} ({cfg}): {e}")
assert "en" in sets and "ne" in sets, "need at least eng_Latn and npi_Deva"

# Belebele has ~4 questions per passage; dedupe on English passage text so distractors are distinct passages.
en = sets["en"]
by_passage = {}
for i, r in enumerate(en):
    by_passage.setdefault(r["flores_passage"], []).append(i)
firsts = [v[0] for v in by_passage.values()]  # one question per unique passage
rng = random.Random(a.seed)
rng.shuffle(firsts)
picks = firsts[: a.n]
assert len(firsts) > 5, "dataset too small"

# Shared plan across languages: gold, distractors, order, unanswerable source.
plans = []
for gi in picks:
    others = [x for x in firsts if x != gi]
    r = random.Random(f"{a.seed}-{gi}")
    d = r.sample(others, 3)
    rest = [x for x in others if x not in d]
    u = r.choice(rest)  # passage not among the chunks
    order = [gi] + d
    r.shuffle(order)
    plans.append(dict(gold=gi, order=order, unans=u))

os.makedirs(os.path.dirname(a.out), exist_ok=True)
with open(a.out, "w") as f:
    for lang, ds in sets.items():
        for p in plans:
            g = ds[p["gold"]]
            opts = {str(k): g[f"mc_answer{k}"] for k in range(1, 5)}
            f.write(json.dumps(dict(
                id=p["gold"], lang=lang, question=g["question"],
                reference=opts[g["correct_answer_num"]],
                chunks=[ds[j]["flores_passage"] for j in p["order"]],
                gold_idx=p["order"].index(p["gold"]),
                unans_question=ds[p["unans"]]["question"],
            ), ensure_ascii=False) + "\n")
print(f"wrote {len(plans)} items x {len(sets)} langs -> {a.out}")
