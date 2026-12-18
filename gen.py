import argparse, itertools, json, os, time
from concurrent.futures import ThreadPoolExecutor
from openai import OpenAI
from prompts import LANGS, TASKS, system_msg, user_msg

ap = argparse.ArgumentParser()
ap.add_argument("--items", default="data/items.jsonl")
ap.add_argument("--out", default="out/gen.jsonl")
ap.add_argument("--base-url", default="http://localhost:8080/v1")
ap.add_argument("--model", default="qwen4-35b-a3b")
ap.add_argument("--langs", nargs="+", default=LANGS)
ap.add_argument("--modes", nargs="+", default=["low", "off"])
ap.add_argument("--prompts", nargs="+", default=["baseline", "v2"])
ap.add_argument("--tasks", nargs="+", default=TASKS)
ap.add_argument("--limit", type=int, help="items per language")
ap.add_argument("--penalty0", action="store_true", help="off mode with presence_penalty 0 (side experiment)")
ap.add_argument("--seed", type=int, default=42)
ap.add_argument("--conc", type=int, default=2)
a = ap.parse_args()

client = OpenAI(base_url=a.base_url, api_key="x", timeout=900)
os.makedirs(os.path.dirname(a.out), exist_ok=True)

items = [json.loads(l) for l in open(a.items)]
byl = {}
for it in items:
    byl.setdefault(it["lang"], []).append(it)

# resume: skip keys already on disk
key = lambda r: (r["prompt"], r["mode"], r["task"], r["id"], r["lang"])
done = set()
if os.path.exists(a.out):
    done = {key(json.loads(l)) for l in open(a.out)}

# Thinking budget counts toward max_tokens; too small -> empty answers (config failure, not model failure).
BUDGET = {"low": 3500, "off": 800}


def sampling(mode):
    if mode == "low":
        return dict(temperature=1.0, top_p=0.95, extra_body=dict(top_k=20, min_p=0.0))
    pp = 0.0 if a.penalty0 else 1.5
    return dict(temperature=0.7, top_p=0.8, presence_penalty=pp, extra_body=dict(top_k=20))


jobs = []
for lang in a.langs:
    for it in byl.get(lang, [])[: a.limit]:
        for mode, prompt, task in itertools.product(a.modes, a.prompts, a.tasks):
            jobs.append((lang, it, mode, prompt, task))

jobs = [j for j in jobs if (j[3], j[2], j[4], j[1]["id"], j[0]) not in done]


def run(job):
    lang, it, mode, prompt, task = job
    sysm = system_msg(prompt, lang)
    usrm = user_msg(task, lang, it["chunks"], it["question"], it["unans_question"])
    rec = dict(prompt=prompt, mode=mode, task=task, id=it["id"], lang=lang,
               question=it["unans_question"] if task == "unanswerable" else it["question"],
               reference=None if task == "unanswerable" else it["reference"],
               expect_refusal=task == "unanswerable",
               chunks=it["chunks"], gold_idx=it["gold_idx"],
               system=sysm, user=usrm, penalty0=a.penalty0,
               answer=None, reasoning=None, finish_reason=None, usage=None, timings=None, latency=None, error=None)
    t0 = time.time()
    try:
        # reasoning_effort goes top-level; inside chat_template_kwargs alone it 500s.
        r = client.chat.completions.create(
            model=a.model, seed=a.seed, max_tokens=BUDGET[mode], reasoning_effort=mode,
            messages=[{"role": "system", "content": sysm}, {"role": "user", "content": usrm}],
            **sampling(mode))
        c = r.choices[0]
        rec.update(answer=c.message.content or "", finish_reason=c.finish_reason,
                   # llama-server returns reasoning_content, newer vLLM returns reasoning
                   reasoning=next((v for k in ("reasoning_content", "reasoning") if (v := (c.message.model_extra or {}).get(k))), None),
                   usage=r.usage.model_dump() if r.usage else None,
                   timings=(r.model_extra or {}).get("timings"))
    except Exception as e:
        rec["error"] = repr(e)
    rec["latency"] = time.time() - t0
    return rec


errs = trunc = n = 0
# writes happen in the main thread only; --conc matches the server's max-num-seqs
with open(a.out, "a") as f, ThreadPoolExecutor(a.conc) as pool:
    for rec in pool.map(run, jobs):
        errs += bool(rec["error"])
        trunc += rec["finish_reason"] == "length"
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        f.flush()
        n += 1
        if n % 20 == 0:
            print(f"{n}/{len(jobs)} errors={errs} truncated={trunc}", flush=True)

rows = [json.loads(l) for l in open(a.out)]
json.dump(rows, open(a.out.replace(".jsonl", ".json"), "w"), ensure_ascii=False, indent=1)
print(f"done: new={n} total={len(rows)} errors={errs} truncated={trunc}")
