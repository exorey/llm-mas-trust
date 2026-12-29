# mas-labeling

Strict dialog-trace selection for multi-agent research: labeling and SFT role
export. The only mechanism is role-conditional document context: each role
receives its own documents as full texts and produces one JSON generation.

Read first: `PIPELINE_SIMPLE_EN.md` (plain words, examples) and
`INSTRUCTIONS.md` (serve, preflight, launch, resume).

## Mechanism (one paragraph)

BrowseComp-Plus has three doc types: `gold` (answer docs), `evidence` (bridges
to the answer, no concrete answer) and `negatives` (noise). Per root, qrels
(`data.qrels_dir`) route documents by role:

- orchestrator: evidence minus gold (the bridges, full texts, no answer) ->
  asks one JSON `{"question": ...}`;
- subagent: gold full texts + whole negative texts filling the remaining
  context window (`run.context_max_tokens`, default 24000, reserve 1024,
  documents never truncated) -> answers one JSON `{"answer": ...}`.

The correct answer reaches the
subagent's context only through gold documents; the orchestrator knows at
most the bridges. Gold answers live only in the scorer / judge prompt.

## Config model

- Science config (`configs/*.yaml`): sampling and gates, dedup, model identity
  and prices, decoding, prompts and tokenizer, split, cascade, qrels/data
  paths, `run.context_max_tokens`. Changing these in an existing run directory
  is refused.
- Deploy overlay (`--deploy`, examples `configs/deploy/8gpu.yaml`,
  `configs/deploy/routerai.yaml`): endpoints, workers, concurrency, rate
  limits, timeouts, retry caps, `storage.busy_timeout`. Changing these on resume is allowed and recorded as
  `runtime_config_changed`.
- `run.shard_count` is checked on its own on resume: changing the frozen shard
  partition is refused.
- Manifests are schema v2 (`science_hash` + `runtime_hash`). Old combined-hash
  run directories are refused on resume; start them with `FRESH=1`.
- YAML strings expand `${VAR}` and `${VAR:-default}` (empty variable uses the
  default). Shipped configs use `MODEL_ID`, `SCREENING_MODEL_ID` (only when
  `cascade.mode: screen`), `VLLM_BASE_URLS` and `VLLM_API_KEY`; no model name is
  hardcoded in pipeline defaults.

## What the parameters mean

- `sampling.K` / `sampling.N`: solver samples per node. K is the strong-solver
  baseline pass, N the candidate pass. Child nodes inherit the parent
  candidate `n_post` as their baseline, so each child costs only `K*N` new
  solver samples (no resampling).
- `sampling.tau`: shared temperature that role `temperature` falls back to.
- `sampling.alpha`, `sampling.p_min`, `sampling.p_stop`, `sampling.eps_ig`,
  `sampling.delta_tie`: gate math. Strict gate `p_min=0.6`, `alpha=0.5`.
  `accuracy_first` is a config choice, never a code default. No softened gates
  for SFT data. IG is the article-center metric and is unchanged.
- `sampling.M_max`, `sampling.D_max`, `sampling.B`, `gate_mode`,
  `early_stop_infeasible`: width ceiling, depth ceiling, per-root budget, gate
  variant, exact early stop when no `n_post` in 0..K can pass.
- `run.context_max_tokens`: subagent context window budget; gold full texts
  first, then whole negative docs until the budget minus the 1024 reserve.
- `data.qrels_dir`: directory with `qrel_golds.txt` / `qrel_evidence.txt`.
  Shipped BrowseComp configs use `data/browsecomp/qrels`; a run with a
  configured qrels dir refuses to start if either file is missing. Empty
  keeps the legacy no-partition behavior. `tools.db_path` is the corpus
  document store (documents only: docid, full text, url; no search index).
- `llm.endpoints.<name>`: one registry entry per replica set with `base_urls`,
  `api_key_env`, optional `max_concurrency`. Routing picks the least-inflight
  replica (round-robin on ties) and fails over excluding the last failed one.
  `llm.role_concurrency`: per-role in-flight cap.
- `models.default` plus role blocks: roles override only deltas. The judge gets
  `max_tokens=64` and `temperature=0` (a warm orchestrator never leaks its
  temperature into the judge).
- `run.workers`: number of async root loops in the single process.
  `run.claim_lease_seconds`, `storage.busy_timeout`: runtime only.

## SFT role export

`mas_labeling sft --run-dir runs/<run>` builds one orchestrator example
(public task, dialogue, evidence-only document blocks -> `{"question": ...}`)
and one subagent example (public task, dialogue, question, gold + whole
negative blocks -> `{"answer": ...}`) per verified pair, using the same role
document routing as labeling (paths from the run config, or `--qrels-dir` /
`--corpus-db`). The manifest records counts, prompt/target tokens, assistant
turns and efficiency by role; there are no tool actions anywhere.

## Tests

```bash
PYTHONPATH=src .venv/bin/python -m pytest -q
```
