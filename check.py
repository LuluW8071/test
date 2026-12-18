import argparse, json, os, re
import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("--inp", default="out/gen.jsonl")
ap.add_argument("--show", type=int, default=12)
a = ap.parse_args()

DEV = re.compile(r"[ऀ-ॿ]")
LAT = re.compile(r"[A-Za-z]")
EN_WORDS = set("the of and to in is that for it was on with as by at from are this be or an not which has have were they their been its but also had who can will".split())
# hand-built; misfires on name-heavy answers, tune after reading failures
ROM_WORDS = set("""ko ka ki ma le lai ra ho hun hunuhunchha chha chhan chhu chhaina thiyo thiye thie thiyo yo yi tyo ti haru bhanda bhandai
garnuhos garne garyo garyun gareko garera garna hunchha hunecha bhayo bhaeko bhaera bhane bhanera pani tara ni nai matra
sabai kehi kasari kina kaha kahile ko-ho jun jasto jastai ek dui tin char paanch dherai thorai pachhi pahile ahile aba
yaha tyaha uni usle unle aafu aaphno afno bata dekhi samma sanga sath sahit bina bare barema ullekh sandarbha jaankari
jankari anusar lagi vitra bhitra mathi tala yasko tyasko yaso tyaso naam sthan byakti sanstha mukhya tathya saransh
bhaneko bhanyo dieko dinu diyeko rakhe rahe rahyo raheko sakchha sakdaina parchha paryo huna hune hudaina kina ho-ki
ni ta hai re ra-pani tapai timi ma-le hami haami mero tero hamro unko uniharu""".split())
ABSTAIN = {
    "en": r"does not contain|do not contain|no information|not (?:mentioned|provided|available)|cannot (?:be )?(?:answer|determin|find)|doesn't contain",
    "ne": r"छैन|उल्लेख भएको छैन|उपलब्ध छैन",
    "rom": r"chhaina|chhain\b|chaina|ullekh (?:chhaina|bhaeko chhaina)|upalabdha chhaina",
}
BUL = re.compile(r"^\s*(?:[-*•–]|\d+[.)]|[०-९]+[.)।])\s+")
NUM = re.compile(r"^\s*([0-9०-९]+)\s*[.)।:]\s*\S")


def clean(t):
    t = re.sub(r"\s*\[\d+\](?:\[\d+\])*", "", t)
    return "\n".join(l.rstrip() for l in t.strip().splitlines())


def words(t):
    return re.findall(r"[^\W\d_]+", t.lower())


def lang_check(t, lang):
    dev, lat = len(DEV.findall(t)), len(LAT.findall(t))
    w = words(t)
    if lang == "ne":
        if dev + lat == 0:
            return "no_letters"
        r = dev / (dev + lat)
        return None if r >= 0.8 else ("latin_output" if dev == 0 or r < 0.2 else "mixed_script")
    if dev:
        return "devanagari_in_" + lang
    if len(w) < 8:
        return None  # too short for a word-ratio test
    en = sum(x in EN_WORDS for x in w) / len(w)
    rom = sum(x in ROM_WORDS for x in w) / len(w)
    if lang == "en":
        return None if en >= 0.15 else "not_english"
    if en >= 0.25 and rom < 0.1:
        return "english_drift"
    return None if rom >= 0.08 else "not_romanized_nepali"


def fmt_check(t, task, lang):
    lines = [l for l in t.splitlines() if l.strip()]
    n = len(words(t))
    if task == "numbered":
        nums = [int(re.sub(r"[०-९]", lambda m: str(ord(m.group()) - 0x966), NUM.match(l).group(1))) for l in lines if NUM.match(l)]
        if not 3 <= len(nums) <= 5: return "bad_item_count"
        if nums != list(range(1, len(nums) + 1)): return "bad_sequence"
        return "extra_lines" if len(lines) - len(nums) > 1 else None
    if task == "comma":
        if len(lines) != 1: return "not_one_line"
        if t.count(",") < 3: return "too_few_commas"
        return "has_marker" if BUL.match(lines[0]) else None
    if task == "bullets":
        b = [l for l in lines if re.match(r"^\s*[-*•–]\s+", l)]
        if len(b) != 3: return "bad_bullet_count"
        return "extra_lines" if len(lines) - 3 > 1 else None
    if task == "summary":
        if "\n\n" in t: return "blank_line"
        if any(BUL.match(l) for l in lines): return "has_marker"
        return "too_long" if n > 70 else None
    if task == "short_qa":
        if any(BUL.match(l) for l in lines): return "has_marker"
        if len([s for s in re.split(r"[.?!।]+", t) if s.strip()]) > 2: return "too_many_sentences"
        return "too_long" if n > 45 else None
    if task == "unanswerable":
        return None if re.search(ABSTAIN[lang], t, re.I) else "answered_anyway"


rows = [json.loads(l) for l in open(a.inp)]
out = []
for r in rows:
    ans = clean(r["answer"] or "")
    h = dict(prompt=r["prompt"], mode=r["mode"], task=r["task"], lang=r["lang"], id=r["id"],
             error=bool(r["error"]), empty=not ans and not r["error"], truncated=r["finish_reason"] == "length",
             chars=len(ans), reasoning_chars=len(r["reasoning"] or ""), latency=r["latency"],
             ttft=r.get("ttft"), ttft_answer=r.get("ttft_answer"), decode_tps=r.get("decode_tps"), overall_tps=r.get("overall_tps"),
             comp_tokens=(r["usage"] or {}).get("completion_tokens"), prompt_tokens=(r["usage"] or {}).get("prompt_tokens"),
             lang_fail=None, fmt_fail=None, answer=ans)
    if r["error"]: h["lang_fail"] = h["fmt_fail"] = "error"
    elif not ans: h["lang_fail"] = h["fmt_fail"] = "empty"
    else:
        # unanswerable: abstain sentence is checked in format; language still applies
        h["lang_fail"] = lang_check(ans, r["lang"])
        h["fmt_fail"] = fmt_check(ans, r["task"], r["lang"])
    h["lang_ok"], h["fmt_ok"] = h["lang_fail"] is None, h["fmt_fail"] is None
    h["all_pass"] = h["lang_ok"] and h["fmt_ok"]
    out.append(h)

df = pd.DataFrame(out)
os.makedirs("reports", exist_ok=True)
df.to_csv("reports/check_records.csv", index=False)
pd.set_option("display.width", 200, "display.max_rows", 200)
pct = lambda s: (s.mean() * 100).round(1)


def show(title, t):
    print(f"\n== {title} ==\n{t}")
    t.to_csv("reports/check_" + re.sub(r"\W+", "_", title.lower()) + ".csv")


show("health by mode,lang", df.groupby(["mode", "lang"]).agg(
    n=("id", "size"), empty=("empty", "sum"), truncated=("truncated", "sum"), errors=("error", "sum"),
    avg_chars=("chars", "mean"), avg_reasoning_chars=("reasoning_chars", "mean"),
    avg_latency=("latency", "mean"), avg_ttft=("ttft", "mean"), avg_ttft_answer=("ttft_answer", "mean"),
    avg_decode_tps=("decode_tps", "mean"), avg_overall_tps=("overall_tps", "mean"), total_time_s=("latency", "sum"), avg_prompt_tok=("prompt_tokens", "mean"), avg_comp_tok=("comp_tokens", "mean")).round(1))
show("language adherence % by prompt,mode,lang", df.groupby(["prompt", "mode", "lang"])["lang_ok"].apply(pct).unstack())
show("format adherence % by task,lang", df.groupby(["task", "lang"])["fmt_ok"].apply(pct).unstack())
show("format adherence % by prompt,mode,task", df.groupby(["prompt", "mode", "task"])["fmt_ok"].apply(pct).unstack())
show("all-pass % by prompt,mode,lang", df.groupby(["prompt", "mode", "lang"])["all_pass"].apply(pct).unstack())
show("abstain % (unanswerable)", df[df.task == "unanswerable"].groupby(["prompt", "mode", "lang"])["fmt_ok"].apply(pct).unstack())
fails = pd.concat([df[~df.lang_ok].assign(reason=df.lang_fail), df[~df.fmt_ok].assign(reason=df.fmt_fail)])
show("failure reasons", fails.groupby(["reason", "lang"]).size().unstack(fill_value=0))

print(f"\n== first {a.show} failing answers ==")
for _, r in df[~df.all_pass].head(a.show).iterrows():
    print(f"--- {r['prompt']}/{r['mode']}/{r['task']}/{r['lang']}/{r['id']} lang={r['lang_fail']} fmt={r['fmt_fail']}\n{r['answer'][:500]}")
print(f"\n== answered anyway (read by hand) ==")
for _, r in df[df.fmt_fail == "answered_anyway"].head(a.show).iterrows():
    print(f"--- {r['prompt']}/{r['mode']}/{r['lang']}/{r['id']}\n{r['answer'][:300]}")
