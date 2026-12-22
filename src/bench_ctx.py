"""Context-length x concurrency x reasoning benchmark.
Every request is a fresh single-turn prompt (no history resent). A random nonce at the start defeats prefix caching.
Per request: prompt tokens, TTFT (first streamed token), first answer token, decode tok/s, latency, reasoning tokens.
Per round: `conc` requests start together; wall time gives aggregate throughput."""
import argparse, asyncio, json, random, time, httpx
from openai import AsyncOpenAI

ap = argparse.ArgumentParser()
ap.add_argument("--base-url", default="http://localhost:8082")
ap.add_argument("--model", default="qwen4-35b-a3b")
ap.add_argument("--modes", nargs="+", default=["off", "low"])
ap.add_argument("--conc", type=int, nargs="+", default=[1, 4, 8, 16])
ap.add_argument("--sizes", type=int, nargs="+", default=[8192, 16384, 30000])
ap.add_argument("--samples", type=int, default=8, help="requests per cell")
ap.add_argument("--out", default="out/mtp4/bench_ctx.jsonl")
a = ap.parse_args()
client = AsyncOpenAI(base_url=a.base_url + "/v1", api_key="x", timeout=600)
rng = random.Random(1)
BASE = "\n\n".join(c for l in open("data/items.jsonl") for c in json.loads(l)["chunks"] if json.loads(l)["lang"] == "en")
MAX_TOK = {"off": 300, "low": 1500}
TASK = "\n\nSummarize the text above in about 120 words."


async def calibrate():
    async with httpx.AsyncClient(timeout=60) as h:
        txt = BASE[:20000]
        r = await h.post(a.base_url + "/tokenize", json=dict(model=a.model, prompt=txt, add_special_tokens=False))
        j = r.json(); n = j.get("count") or len(j["tokens"])
    return len(txt) / n  # chars per token


def prompt(target, cpt):
    body = (BASE * (int(target * cpt / len(BASE)) + 2))[: int((target - 40) * cpt)]
    return f"Document {rng.getrandbits(48):x}\n\n{body}{TASK}"


def sampling(mode):
    if mode == "off":
        return dict(temperature=0.7, top_p=0.8, presence_penalty=1.5, extra_body=dict(top_k=20))
    return dict(temperature=1.0, top_p=0.95, extra_body=dict(top_k=20, min_p=0.0))


async def one(mode, text):
    t0 = time.perf_counter(); tf = ta = None; usage = None; fin = None
    try:
        s = await client.chat.completions.create(
            model=a.model, stream=True, stream_options={"include_usage": True}, max_tokens=MAX_TOK[mode],
            reasoning_effort={"off": "none"}.get(mode, mode), messages=[{"role": "user", "content": text}], **sampling(mode))
        async for ch in s:
            if ch.usage: usage = ch.usage
            if not ch.choices: continue
            d = ch.choices[0].delta
            if ch.choices[0].finish_reason: fin = ch.choices[0].finish_reason
            r = getattr(d, "reasoning_content", None) or getattr(d, "reasoning", None)
            now = time.perf_counter()
            if tf is None and (d.content or r): tf = now - t0
            if ta is None and d.content: ta = now - t0
    except Exception as e:
        return dict(error=str(e)[:160])
    tot = time.perf_counter() - t0
    comp = usage.completion_tokens if usage else None
    det = getattr(usage, "completion_tokens_details", None) if usage else None
    rt = (getattr(det, "reasoning_tokens", None) or 0) if det else 0
    return dict(prompt_tokens=usage.prompt_tokens if usage else None, completion_tokens=comp, reasoning_tokens=rt,
                ttft=tf, ttft_answer=ta, latency=tot, finish=fin,
                decode_tps=(comp - 1) / (tot - tf) if comp and tf and tot > tf and comp > 1 else None)


async def main():
    cpt = await calibrate(); print("chars/token", round(cpt, 2), flush=True)
    out = open(a.out, "a"); bad = 0
    for mode in a.modes:
        await one(mode, prompt(512, cpt))  # warm-up
        for conc in a.conc:
            for size in a.sizes:
                rounds = -(-a.samples // conc)
                for rd in range(rounds):
                    t0 = time.perf_counter()
                    res = await asyncio.gather(*[one(mode, prompt(size, cpt)) for _ in range(conc)])
                    wall = time.perf_counter() - t0
                    gen = sum(r.get("completion_tokens") or 0 for r in res)
                    for r in res:
                        r.update(mode=mode, conc=conc, target=size, round=rd, wall=wall, agg_tps=gen / wall)
                        out.write(json.dumps(r) + "\n")
                    out.flush()
                    errs = sum("error" in r for r in res); bad = bad + errs if errs else 0
                    ok = [r for r in res if "error" not in r]
                    print(f"{mode:>4} c{conc} {size:>6}: " + (f"ptok {ok[0]['prompt_tokens']} ttft {sum(r['ttft'] for r in ok)/len(ok):.2f}s wall {wall:.1f}s" if ok else "ALL FAILED " + res[0]["error"][:60]) + (f"  [{errs} err]" if errs else ""), flush=True)
                    if bad >= 6: print("aborting: server not responding"); return

asyncio.run(main())
