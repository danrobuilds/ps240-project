# Experiment Harness Documentation

Concise reference for the `ps240-project` codebase, its two evaluation tracks, and every test run executed so far. For full numerical results, see `RESULTS.md`.

## 1. Architecture & Data Flow

Both experiment tracks evaluate on the exact same [HumorDB](https://huggingface.co/datasets/kreimanlab/HumorDB) splits (`train`: 2,136, `validation`: 703, `test`: 706; target `range_ratings_mean` on a 1–10 scale) and converge on a single prediction CSV contract read by `scripts/evaluate.py`:

```text
HumorDB (kreimanlab/HumorDB)
  ├── Track A: Frozen encoder + ridge decoder
  │     src/data.py -> scripts/extract_features.py (src/encoders.py)
  │       -> outputs/features/<encoder>_<split>.npz
  │       -> scripts/train_decoder.py
  │       -> outputs/models/<encoder>_ridge.joblib
  │       -> outputs/predictions/<encoder>_ridge_{validation,test}.csv
  │
  └── Track B: Zero-shot frontier multimodal LLM
        src/data.py -> scripts/zero_shot_llm.py (OpenAI / Anthropic / Gemini)
          -> outputs/predictions/<provider>_<model>[_effort-<e>]_zeroshot_test.csv
                          │
                          ▼ (all outputs/predictions/*_test.csv)
                 scripts/evaluate.py (src/evaluation.py)
                   ├── outputs/metrics/test_metrics.csv
                   └── outputs/figures/<method>_test_scatter.png
```

## 2. Codebase Structure

| Path | Responsibility |
|---|---|
| `src/config.py` | Central constants: `DATASET_NAME`, `TARGET_COLUMN` (`range_ratings_mean`), `SPLITS`, `RATING_MIN`/`MAX` (`1.0`/`10.0`), `ENCODERS` map, `RIDGE_ALPHAS` (`10^-3` to `10^5`), and `outputs/` paths. |
| `src/data.py` | `load_split(split)` loads the unmodified Hugging Face split and drops every column except `image` and `range_ratings_mean`. Edited image pairs remain within a single split. |
| `src/encoders.py` | `FrozenImageEncoder` loads a Hugging Face `AutoImageProcessor` + `AutoModel` in `.eval()` with `requires_grad_(False)`, runs on CUDA/MPS/CPU under `torch.no_grad()`, and extracts pooled image embeddings via `get_image_features` (falling back to `.pooler_output` when wrapped). |
| `src/evaluation.py` | Computes `regression_metrics` (n, MAE, RMSE, Pearson *r*, Spearman ρ) and renders predicted-vs-human scatter plots (`plot_predicted_vs_human`). |
| `scripts/extract_features.py` | Runs Track A feature extraction across `train`, `validation`, and `test` (batch size 32) and caches `X`, `y`, `index` to compressed `.npz` files (skips existing files unless `--overwrite`). |
| `scripts/train_decoder.py` | Fits `StandardScaler() -> Ridge(alpha)` on `train` for each `alpha` in `RIDGE_ALPHAS`, selects the `alpha` with lowest `validation` RMSE, refits on `train`, and saves the model, alpha-search CSV, and `validation`/`test` prediction CSVs. |
| `scripts/zero_shot_llm.py` | Runs Track B zero-shot rating via OpenAI, Anthropic, or Gemini APIs. Loads keys from `.env` (or shell env), supports `--reasoning-effort`, `--limit` (for pilots), `--workers` (thread-pool concurrency), automatic exponential-backoff retries, row-by-row resumable CSV appends, and token/reasoning-token logging. |
| `scripts/evaluate.py` | Scores the training-mean baseline (`4.673`) and every `outputs/predictions/*_test.csv` file, writing `outputs/metrics/test_metrics.csv` and per-method scatter plots. If any CSV covers only a subset of the 706 test images, it also scores the baseline on that exact subset. |
| `run_pipeline.sh` | End-to-end shell driver for Track A: runs `extract_features` + `train_decoder` for `siglip2` (and `clip` when invoked as `./run_pipeline.sh clip`), followed by `evaluate`. |

## 3. Experimental Protocols

### Track A: Frozen Vision-Language Encoders + Ridge Decoder
- **Models:** SigLIP 2 Base (`google/siglip2-base-patch16-224`, 768-d) and CLIP ViT-B/32 (`openai/clip-vit-base-patch32`, 512-d).
- **Preprocessing:** Each model's native `AutoImageProcessor` (RGB conversion, 224 × 224 resize, model-specific crop/normalization).
- **Training & Selection:** Encoder weights stay frozen. Only the linear readout (`StandardScaler` + `Ridge`) is fit on `train` (2,136 images). Regularization strength α is chosen from `{10^-3, 10^-2, ..., 10^5}` solely by lowest `validation` RMSE (both selected `α = 10,000`). The `test` split is untouched until final evaluation.

### Track B: Zero-Shot Frontier Multimodal Models
- **Preprocessing:** Images are converted to RGB, downscaled with `Image.thumbnail((1024, 1024))` (aspect ratio preserved), JPEG-encoded at quality 90, and sent as base64 data URLs.
- **Prompt (identical across all images and runs):**
  > You will see an image. Rate how funny a typical person would find this image on a scale from 1 to 10, where 1 means 'not funny at all' and 10 means 'extremely funny'. Decimal values are allowed. Respond with only the number and nothing else.
- **Parsing & Accounting:** First numeric token matching `\d+(?:\.\d+)?` within `[1.0, 10.0]` is recorded as `predicted_rating`; raw response and API token counts (`prompt_tokens`, `completion_tokens`, `reasoning_tokens`) are logged per row.
- **Pilot-then-Full Workflow:** Every API model is piloted with `--limit 20` first to check formatting, parse rate, reasoning token usage, and projected cost; rerunning without `--limit` resumes automatically from index 20 and sorts the final CSV by `index`.

### Evaluation & Post-Hoc Analysis
- **Primary automated metrics (`scripts/evaluate.py`):** MAE, RMSE, Pearson *r*, Spearman ρ on all 706 test images, compared against the constant training-mean baseline (`4.673`).
- **Additional analyses in `RESULTS.md`:** Computed directly from the saved `outputs/predictions/*_test.csv` files — Kendall τ, *R*², scale-invariant Z-scored RMSE, 10,000-resample paired bootstrap 95% confidence intervals (`np.random.default_rng(0)`), oracle 2-parameter linear calibration upper bounds, pairwise inter-model correlations, and error breakdowns by human-rating interval.

## 4. Tests Run (Chronological Log)

| Run | Date | Method | Command | Scope & Notes |
|---|---|---|---|---|
| 1 | 29 Nov 2026 | SigLIP 2 + ridge | `./run_pipeline.sh` | Extracted train/val/test features on Apple MPS; selected `α = 10,000`; evaluated on 706 test images. |
| 2 | 29 Nov 2026 | CLIP + ridge | `./run_pipeline.sh clip` | Reused cached SigLIP 2 features; extracted CLIP train/val/test features on MPS; selected `α = 10,000`; re-evaluated. |
| 3 | 4 Dec 2026 | GPT-6.1 Terra (`effort=none`) | `python -m scripts.zero_shot_llm --provider openai --model gpt-6.1-terra --reasoning-effort none --limit 20` then full run with `--workers 8` | Zero-shot on all 706 test images; 0 unparseable; 0 reasoning tokens; ~$0.37. |
| 4 | 5 Dec 2026 | GPT-6.1 Terra (`effort=medium`) | `python -m scripts.zero_shot_llm --provider openai --model gpt-6.1-terra --reasoning-effort medium --limit 20 --workers 8` then full run | Controlled reasoning ablation on same model; 706/706 parsed; 18,394 reasoning tokens (mean 26.1/img); ~$0.49. |
| 5 | 5 Dec 2026 | GPT-6.2 Sol (`effort=medium`) | `python -m scripts.zero_shot_llm --provider openai --model gpt-6.2-sol --reasoning-effort medium --limit 20 --workers 8` then full run | Stronger frontier model; 706/706 parsed; adaptive reasoning triggered on 7/706 images (183 tokens total); ~$0.75. |

After each zero-shot run, `python -m scripts.evaluate` was re-run to refresh `outputs/metrics/test_metrics.csv` and all scatter plots in `outputs/figures/`.

## 5. Reproducing or Extending

```bash
cd ps240-project
source .venv/bin/activate

# Track A: frozen encoders + ridge
./run_pipeline.sh clip

# Track B: add another frontier model (put API key in ps240-project/.env)
python -m scripts.zero_shot_llm --provider openai --model <model-id> --reasoning-effort <effort> --limit 20 --workers 8
python -m scripts.zero_shot_llm --provider openai --model <model-id> --reasoning-effort <effort> --workers 8

# Score every outputs/predictions/*_test.csv together
python -m scripts.evaluate
```

To add a new frozen encoder to Track A, add a key/checkpoint pair to `ENCODERS` in `src/config.py` and run `extract_features`, `train_decoder`, and `evaluate`.
