import argparse, asyncio, json, os, re
import pandas as pd
from openai import AsyncOpenAI
from ragas.llms import llm_factory
from ragas.embeddings import HuggingFaceEmbeddings
from ragas.metrics.collections import (AnswerRelevancy, ContextRecall, ContextRelevance, FactualCorrectness,
                                       Faithfulness, ResponseGroundedness)

ap = argparse.ArgumentParser()
ap.add_argument("--inp", default="out/gen.jsonl")
ap.add_argument("--out", default="reports/ragas_scores.csv")
ap.add_argument("--slice", type=int, help="random sample of N records (judge validation)")
ap.add_argument("--conc", type=int, default=4)
a = ap.parse_args()

STRIP_CITATIONS = True  # keep constant across runs
# Judge: OpenAI-compatible, URL ends in /v1, must be stronger than the generator and handle Nepali.
client = AsyncOpenAI(base_url=os.environ["JUDGE_BASE_URL"], api_key=os.environ.get("JUDGE_API_KEY", "x"))
llm = llm_factory(os.environ["JUDGE_MODEL"], client=client)
emb = HuggingFaceEmbeddings(model="BAAI/bge-m3")
M = dict(faith=Faithfulness(llm), ground=ResponseGroundedness(llm), relev=AnswerRelevancy(llm, emb),
         fact=FactualCorrectness(llm), ctx_rel=ContextRelevance(llm), ctx_rec=ContextRecall(llm))


def clean(t):
    return re.sub(r"\s*\[\d+\]", "", t).strip() if STRIP_CITATIONS else t.strip()


rows = [json.loads(l) for l in open(a.inp)]
rows = [r for r in rows if not r["error"] and not r["expect_refusal"] and (r["answer"] or "").strip()]
df = pd.DataFrame(rows)
if a.slice:
    df = df.sample(min(a.slice, len(df)), random_state=0)
sem = asyncio.Semaphore(a.conc)
fails = {k: 0 for k in M}


async def score(name, **kw):
    async with sem:
        for i in range(3):
            try:
                return float((await M[name].ascore(**kw)).value)
            except Exception:
                await asyncio.sleep(2 ** i)
    fails[name] += 1
    return float("nan")  # blank, never zero


async def per_record(r):
    ans, ctx = clean(r["answer"]), r["chunks"]
    jobs = dict(faith=score("faith", user_input=r["question"], response=ans, retrieved_contexts=ctx),
                ground=score("ground", response=ans, retrieved_contexts=ctx))
    if r["task"] == "short_qa":
        jobs["relev"] = score("relev", user_input=r["question"], response=ans)
        jobs["fact"] = score("fact", response=ans, reference=r["reference"])
    res = await asyncio.gather(*jobs.values())
    return dict(prompt=r["prompt"], mode=r["mode"], task=r["task"], lang=r["lang"], id=r["id"], **dict(zip(jobs, res)))


async def per_item(r):
    res = await asyncio.gather(score("ctx_rel", user_input=r["question"], retrieved_contexts=r["chunks"]),
                               score("ctx_rec", user_input=r["question"], retrieved_contexts=r["chunks"], reference=r["reference"]))
    return dict(lang=r["lang"], id=r["id"], ctx_rel=res[0], ctx_rec=res[1])


async def main():
    recs = await asyncio.gather(*[per_record(r) for r in df.to_dict("records")])
    # retrieval metrics don't depend on the model's answer: once per (lang,id)
    items = df[df.task == "short_qa"].drop_duplicates(["lang", "id"]).to_dict("records")
    ctx = await asyncio.gather(*[per_item(r) for r in items])
    return pd.DataFrame(recs), pd.DataFrame(ctx)


sc, ctx = asyncio.run(main())
os.makedirs(os.path.dirname(a.out), exist_ok=True)
sc.to_csv(a.out, index=False)
ctx.to_csv(a.out.replace(".csv", "_context.csv"), index=False)
pd.set_option("display.width", 200)
print(sc.groupby(["prompt", "mode", "lang"])[["faith", "ground", "relev", "fact"]].mean().round(3))
print(ctx.groupby("lang")[["ctx_rel", "ctx_rec"]].mean().round(3))
print("metric failures:", fails)
