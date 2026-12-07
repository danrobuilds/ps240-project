# Slides for the Dec 7 talk

The working deck is a private copy of Dan's deck:
https://docs.google.com/presentation/d/1CpFVg0MO7bH5fBT_gUAGWMo_CoW1oDbSwsfmwFMxRME/edit

Dan's original is untouched:
https://docs.google.com/presentation/d/1E9i_cl-NB3Zcq41ZT9wnXs_mR8RzwFlGojSzHd6e_GM/edit

## The deck (rebuilt Dec 7 after Vincent's slide-by-slide notes)

White slides, black text, one layout: a title, one block of text, one picture. No source lines. Charts use two plain colors: blue for the encoder + ridge models, orange for the frontier models. People are black and the paper's numbers are gray.

| Slide | What it shows | Picture |
|---|---|---|
| 1 Title | Dan's title slide, now black on white, with three test images | `img_title.png` |
| 2 The HumorDB paper | What the paper did, as a numbered list, with three of its pairs | `bw_example_pair.png` |
| 3 How we build on the paper | The three things we add, with one joke faded back in | `img_fade_strip.png` |
| 4 Two ways to predict a rating | Diagram of both methods | `bw_methods.png` |
| 5 Results | All six runs, plus the paper's own numbers | `bw_results_table.png` |
| 6 Spread of ratings | One scatterplot per model | `bw_spread.png` |
| 7 Funny or not vs. how funny | Every model, plus the paper's numbers | `bw_funny.png` |
| 8 Joke edited out | Every model | `bw_edited.png` |
| 9 Joke faded back in | The encoders on all pairs, the language models on one example | `bw_fade.png` |
| 10 What the results tell us | Four takeaways and the limits, with a row of test images | `img_closing_row.png` |
| 11 Terra (backup) | Dan's slide, now black on white | none |

Each slide's notes start with its time slot. Paragraphs that start with "If asked" are for questions.

## Where the numbers come from

- **Results table (slide 5):** Dan's reported numbers for CLIP, SigLIP 2, Terra and Sol. Claude's are ours.
- **Slides 6 to 9** need a rating for every image, and Dan's files for Sol, Terra and CLIP never reached this Mac. So:
  - CLIP was rerun with Dan's own pipeline (`all-models/run_clip.py`). It matches his numbers exactly (MAE 1.355, RMSE 1.659, r 0.507).
  - Sol and Terra were rerun with Dan's prompt through Vincent's Codex account (`all-models/run_gpt_via_codex.py`). These are second runs, so they are close to Dan's but not identical: Sol r 0.631 (Dan 0.635), Terra medium r 0.563 (Dan 0.578).
- `all-models/analyze.py` scores every model the same way and writes `all-models/results.json`.

## Redrawing the pictures

From the PS240 folder:

    humor-interim/.venv/bin/python humor-interim/all-models/analyze.py
    humor-interim/.venv/bin/python humor-interim/slides/make_bw_pictures.py

Each picture is a see-through PNG the exact size of a slide. To swap one in Google Slides: click the picture, choose **Replace image**, then **Upload from computer**. It keeps its place.
