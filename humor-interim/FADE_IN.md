# How the fade-in test works

**The question.** Artem's Nov 27 feedback: when the funny detail is faded back into an image, does a model's predicted rating rise smoothly, or switch on suddenly? A sudden switch is what a "categorical" response would look like, as in the cat/dog morph experiments in monkey prefrontal cortex (Freedman et al., 2001). The HumorDB paper did not run this test.

## 1. Making the faded images

- HumorDB comes with pairs: an original funny image and an edited copy with the joke removed. The test set has 301 pairs (`pairs/test_pairs.csv`).
- A faded image is a pixel-by-pixel mix of the two: `faded = (1 - t) * edited + t * original`. At t = 0 it is the edited image, at t = 1 the original.
- For the encoders (SigLIP 2 and CLIP), t goes from 0 to 1 in steps of 0.05, so 21 images per pair. The mixing is done after the encoder's own image processor has resized both images, so they are the same size.
- We do the same for the mirror image of each pair (flipped left to right). The mirror copy is a noise check, used in step 3.
- That is 301 pairs x 2 copies x 21 steps = 12,642 images per encoder.

## 2. Scoring every step

- Each faded image goes through the frozen encoder. The ridge readout turns its embedding into a predicted rating. It is the same readout as in the main results: StandardScaler + Ridge, alpha 10,000, fit on the 2,136 training images.
- This gives a curve of 21 ratings for each pair, and one for its mirror copy. They are saved as `scores[pair, copy, step]` in `artem-tests/fade_in_curves.npz` (SigLIP 2) and `all-models/fade_clip.npz` (CLIP).

## 3. Measuring how abrupt a curve is

1. Keep only the pairs where the rating clearly rises from the edited image to the original: at least 0.5 points, in both the plain and the mirror copy. That leaves 165 of the 301 pairs for SigLIP 2 and 134 for CLIP.
2. Rescale each curve so it starts at 0 (edited) and ends at 1 (original).
3. Slide a window one fifth of the fade wide (4 steps of 5%) along the curve and find where the rise inside the window is largest.
4. Report the share of the whole rise that happens inside that steepest fifth. A straight line gives 0.20. One sudden jump gives 1.00.
5. To avoid rewarding noise, the steepest window is found in one copy and the rise is measured at that same place in the other copy, and the other way round. The two are averaged. A jump that is only noise would not sit in the same place in the mirror image.

**Result.** In the median pair, 59% of the rise happens within one fifth of the fade for SigLIP 2, and 58% for CLIP. The steepest point lands within 10% of the same place in the mirror copy about 90% of the time.

## 4. The control: is the jump about the joke?

- Shuffle the training ratings, so each training image gets some other image's rating, and refit the ridge readout. This readout knows nothing about funniness.
- Run the same measurement on its curves. Repeat 200 times with different shuffles.

**Result.** The shuffled readouts jump just as much: 61% for SigLIP 2 and 59% for CLIP.

So the abrupt rise comes from the encoder's features changing quickly at the point where the object becomes visible. It is not evidence that the model has a category for "funny".

## 5. The language models

- Claude and the GPT models are too slow and costly for 12,642 images, so we picked 6 pairs and faded them in 10% steps (11 images each, mixed at full size).
- Each faded image was rated on its own with the usual prompt. Claude's ratings are in `claude-ratings/claude_fade_in.csv`. Sol's and Terra's (medium reasoning) are in `all-models/fade_openai_*.csv`.
- Six pairs is an illustration, not a result. The slide shows one pair, the dog under the sheet.

## Where the code is

| What | File |
|---|---|
| Faded images, SigLIP 2 ratings, the abruptness measure, the shuffled control | `artem-tests/fade_in_test.py` |
| The same for CLIP | `all-models/run_clip.py` (faded images and ratings), `all-models/analyze.py` (measure and control) |
| GPT ratings of faded images | `all-models/run_gpt_via_codex.py <model> <effort> fade` |
| The chart on slide 9 | `slides/make_bw_pictures.py` |
| The numbers | `artem-tests/results_fade_in.json`, and the "fade" part of `all-models/results.json` |

## If someone asks

- **"Did the model learn a category for funny?"** No. A readout trained on shuffled ratings jumps the same way.
- **"Why does the average curve look smooth?"** Each pair jumps at a different point, so averaging smears the jumps out.
- **"What would settle it?"** Having people rate the faded images, to see whether their ratings jump at the same point. We have not run that.
