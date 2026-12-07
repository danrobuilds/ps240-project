# Follow-up tests and slides (Vincent's part)

Everything here builds on the main pipeline in the repo root (`src/`, `scripts/`). It covers the Claude run, the tests Artem suggested, and the pictures on the slides.

**Start here:** [FADE_IN.md](FADE_IN.md) explains the fade-in test step by step.

## What is in each folder

| Folder | What it holds |
|---|---|
| `artem-tests/` | Funny or not vs. how funny (`split_test.py`) and the fade-in test (`fade_in_test.py`) on SigLIP 2, with results and a plain-English README |
| `all-models/` | The same measures for every model: `run_clip.py` (CLIP rerun), `run_gpt_via_codex.py` (Sol and Terra rerun), `analyze.py` (scores everything, writes `results.json`), and each model's test ratings in `predictions/` |
| `claude-ratings/` | Claude Opus 5.5's rating for every test image, how it was run, and its scores |
| `pairs/` | The list of original/edited pairs in the test set |
| `results/` | The first matched-pair analysis, from Nov 28 |
| `slides/` | `make_bw_pictures.py` draws every picture on the slides; the PNGs are here too |

## Where the numbers come from

- **Main results table:** Dan's runs for CLIP, SigLIP 2, Terra and Sol. Claude's are in `claude-ratings/`.
- **Spread, funny or not, edited pairs, fade-in:** these need a rating for every test image.
  - CLIP was rerun with the repo's own pipeline. It matches Dan's numbers exactly (MAE 1.355, RMSE 1.659, r 0.507).
  - Sol and Terra were rerun with the same prompt through Codex. These are second runs, so they are close to Dan's but not identical: Sol r 0.631 (Dan 0.635), Terra with no reasoning 0.577 (0.601), Terra with medium reasoning 0.563 (0.578).
- `all-models/analyze.py` scores every model the same way. `all-models/results.json` has every number on slides 6 to 9.

## Running it

The scripts were written for this layout on Vincent's laptop, with a Python environment at `humor-interim/.venv` and these files, which are too big or not ours to put in the repo:

- `data/train.parquet`, `data/validation.parquet`, `pairs/sources/test.parquet`: the HumorDB splits from Hugging Face (`kreimanlab/HumorDB`)
- `daniel-repo/outputs/`: the SigLIP 2 features and test predictions made by the main pipeline
- `all-models/features/`: CLIP features, remade by `run_clip.py`

With those in place, from the folder above `humor-interim/`:

    humor-interim/.venv/bin/python humor-interim/all-models/analyze.py
    humor-interim/.venv/bin/python humor-interim/slides/make_bw_pictures.py
