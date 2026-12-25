# Deploy & Run — mas-labeling (A100)

## 1. Environment

```bash
pip install 'transformers>=4.44,<5.0' 'huggingface-hub>=0.25,<2.0'
pip install -r requirements.txt
pip install 'vllm>=0.6'          # separately, on the GPU host
```

> `transformers` MUST be 4.x. Version 5.x removes `all_special_tokens_extended`
> and breaks vLLM's tokenizer loading. `huggingface-hub` MUST be <2.0 or
> `litellm`/`datasets` break.

## 2. Prepare data (needs internet + HF_TOKEN)

```bash
scripts/prepare_browsecomp.sh
```

Downloads + decrypts the 830 BrowseComp-Plus questions, builds the SQLite FTS5
corpus. Output goes to `data/browsecomp/` (gitignored).

## 3. Serve vLLM (separate terminal / screen)

```bash
scripts/serve_vllm_a100.sh
```

Serves `Qwen/Qwen2.5-72B-Instruct` on `127.0.0.1:8000` (TP=2, bf16).
Wait until `curl http://127.0.0.1:8000/v1/models` returns 200.

If it hangs >20 min, check `vllm.log` — likely cause is `transformers>=5`.

## 4. Run the labeling pipeline

```bash
scripts/run_labeling_a100.sh
```

Resume is the default (reuses cached LLM calls + completed nodes).
Set `FRESH=1` to restart, `SHARDS="0"` / `"1"` for horizontal workers.

## 5. Export SFT examples (after labeling completes)

```bash
scripts/export_sft.sh
```

## 6. Held-out evaluation (optional)

```bash
scripts/run_eval_a100.sh
```

## 7. Status check (any time)

```bash
PYTHONPATH=src .venv/bin/python -m mas_labeling status --run-dir runs/<run-name>
```

## Quick reference

| Step | Command |
|------|---------|
| Install | `pip install -r requirements.txt` + `pip install 'vllm>=0.6'` |
| Data | `scripts/prepare_browsecomp.sh` |
| Serve | `scripts/serve_vllm_a100.sh` |
| Run | `scripts/run_labeling_a100.sh` |
| Export | `scripts/export_sft.sh` |
| Eval | `scripts/run_eval_a100.sh` |
