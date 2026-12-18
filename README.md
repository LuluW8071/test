# Nepali RAG eval

Setup: `uv venv .venv && uv pip install -p .venv/bin/python -r requirements.txt`

1. `python prep_data.py --n 5` (smoke) / `--n 20` / `--n 100`
2. `python gen.py --model <name> --langs ne --tasks short_qa --limit 5` (smoke), then drop the filters. Resumes on rerun.
3. `python check.py` (free, rule-based). Read failures, tune `ROM_WORDS`/`ABSTAIN` in check.py.
4. `JUDGE_BASE_URL=.../v1 JUDGE_MODEL=... JUDGE_API_KEY=... python ragas_eval.py --slice 50`, then full.
5. Native-speaker review of ne/rom wording in `prompts.py` and ~50 answers per language.

llama-server: `--jinja`, 1 slot, 64K. Do not pass `--reasoning off`. `npi_Latn` is missing upstream, so `prep_data.py` skips it until you add a romanized set.
