# Nepali RAG eval

Compares prompts (`baseline`, `v2`) and reasoning modes (`low`, `off`) of a vLLM-served model on Belebele (en / ne / romanized ne), for short QA and other tasks in `src/prompts.py`.

## Layout

| File | Role |
|---|---|
| `deploy/` | Dockerfile + compose files to serve the model on `:8082` |
| `src/prep_data.py` | Belebele -> `data/items.jsonl` |
| `src/prompts.py` | Languages, tasks, prompt templates |
| `src/gen.py` | Query the server -> `out/gen.jsonl` (resumable) |
| `src/check.py` | Rule-based checks (format, language, abstain) -> `reports/check_*.csv` |
| `src/ragas_eval.py` | LLM-judge scores -> `reports/ragas_scores.csv` |

`data/`, `out/`, `reports/` are generated and git-ignored.

## Run

```bash
# setup
uv venv .venv && uv pip install -p .venv/bin/python -r requirements.txt
source .venv/bin/activate

# 1. serve model (needs GPU; optional: export HF_TOKEN=... VLLM_API_KEY=...)
podman compose -f deploy/compose.podman.yml up -d --build   # or: docker compose -f deploy/compose.vllm.yml up -d

# 2. data
python src/prep_data.py --n 20            # --n 5 smoke, --n 100 full

# 3. generate (smoke first, then drop the filters; reruns resume)
python src/gen.py --langs ne --tasks short_qa --limit 5
python src/gen.py

# 4. evaluate
python src/check.py
JUDGE_BASE_URL=http://host/v1 JUDGE_MODEL=<name> JUDGE_API_KEY=<key> python src/ragas_eval.py --slice 50
```

## Notes
- `npi_Latn` is missing upstream, so `prep_data.py` skips romanized Nepali until you add that set.
- Don't pass `--reasoning off` to llama-server; use `--jinja`, 1 slot, 64K ctx.
- Have a native speaker review the ne/rom wording in `src/prompts.py` and ~50 answers per language.
