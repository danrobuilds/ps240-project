# Results: predicting HumorDB funniness ratings from frozen image encoders

Daniel Rosario and Vincent Honrubia.

Question: can frozen pretrained image representations, read out by a ridge-regression decoder, predict the average human funniness rating of a HumorDB image?

Runs completed (29 November 2026):

| Run | Command | Encoders |
|---|---|---|
| 1 | `./run_pipeline.sh` | SigLIP 2 |
| 2 | `./run_pipeline.sh clip` | SigLIP 2 (saved features reused) and CLIP |

| Pipeline component | Status |
|---|---|
| Steps 1–5 with SigLIP 2 (primary) | Completed |
| Extension: CLIP comparison | Completed |
| Extension: zero-shot frontier multimodal model | Not run; no results |

## Summary of test-set results (706 images)

| Method | MAE | RMSE |
|---|---|---|
| Training-mean baseline | 1.553 | 1.898 |
| CLIP ViT-B/32 + ridge | 1.355 | 1.659 |
| SigLIP 2 Base + ridge | 1.331 | 1.633 |

## Step 1: Data

- Dataset: `kreimanlab/HumorDB` (Hugging Face Datasets).
- Fields used: `image` and `range_ratings_mean` (target, 1–10 scale). All other fields were dropped.
- Splits: the dataset's provided train, validation, and test splits, unmodified.

| Split | Images | Mean | Std. dev. | Median | Min | Max |
|---|---|---|---|---|---|---|
| Train | 2,136 | 4.673 | 1.925 | 4.900 | 1.00 | 9.40 |
| Validation | 703 | 4.660 | 1.840 | 4.800 | 1.00 | 9.29 |
| Test | 706 | 4.493 | 1.889 | 4.683 | 1.00 | 10.00 |

Count of images per rating interval (each interval includes its lower bound and excludes its upper bound; 10.0 is counted in [9, 10]):

| Split | [1,2) | [2,3) | [3,4) | [4,5) | [5,6) | [6,7) | [7,8) | [8,9) | [9,10] |
|---|---|---|---|---|---|---|---|---|---|
| Train | 249 | 193 | 252 | 377 | 455 | 370 | 185 | 51 | 4 |
| Validation | 67 | 67 | 95 | 150 | 132 | 114 | 61 | 16 | 1 |
| Test | 94 | 57 | 98 | 135 | 147 | 117 | 47 | 9 | 2 |

Images rated exactly 1.0: 141 train, 32 validation, 47 test. Images rated exactly 10.0: 1 (test).

## Step 2: Pretrained encoders (frozen)

| Encoder | Checkpoint | Role |
|---|---|---|
| SigLIP 2 Base | `google/siglip2-base-patch16-224` | Primary |
| CLIP ViT-B/32 | `openai/clip-vit-base-patch32` | Extension |

Each model and its matching image processor were loaded with `transformers`. All encoder parameters had `requires_grad` set to `False`, and the models ran in eval mode under `torch.no_grad()`.

## Step 3: Image to feature vector

Each image was converted to RGB, passed through the matching image processor, then through the encoder's `get_image_features` (pooled image embedding). Batch size 32. Device: Apple MPS.

| Setting | SigLIP 2 | CLIP |
|---|---|---|
| Processor | `SiglipImageProcessor` | `CLIPImageProcessor` |
| Resize | Directly to 224 × 224 (bilinear) | Shortest edge to 224 (bicubic) |
| Center crop | No | Yes, 224 × 224 |
| Pixel rescale | × 1/255 | × 1/255 |
| Normalization mean | (0.5, 0.5, 0.5) | (0.4815, 0.4578, 0.4082) |
| Normalization std. dev. | (0.5, 0.5, 0.5) | (0.2686, 0.2613, 0.2758) |
| Input tensor | 3 × 224 × 224 | 3 × 224 × 224 |
| Feature vector length | 768 | 512 |

Feature arrays saved:

| Split | SigLIP 2 | CLIP |
|---|---|---|
| Train | 2,136 × 768 | 2,136 × 512 |
| Validation | 703 × 768 | 703 × 512 |
| Test | 706 × 768 | 706 × 512 |

## Step 4: Ridge-regression decoder

- Model: scikit-learn pipeline `StandardScaler` → `Ridge`. The scaler is fit on the training split.
- Form: predicted rating = w₁x₁ + … + w_d x_d + b, where x is the standardized feature vector and d = 768 (SigLIP 2) or 512 (CLIP).
- Alpha grid: 0.001, 0.01, 0.1, 1, 10, 100, 1,000, 10,000, 100,000.
- Selection: for each alpha, fit on train and compute validation RMSE. The alpha with the lowest validation RMSE was refit on train and saved. The test split was not used for fitting or selection.

### Alpha search

| alpha | SigLIP 2 train RMSE | SigLIP 2 val. RMSE | CLIP train RMSE | CLIP val. RMSE |
|---|---|---|---|---|
| 0.001 | 1.2366 | 2.0182 | 1.3340 | 1.8635 |
| 0.01 | 1.2366 | 2.0176 | 1.3342 | 1.8628 |
| 0.1 | 1.2367 | 2.0125 | 1.3344 | 1.8621 |
| 1 | 1.2389 | 1.9829 | 1.3346 | 1.8586 |
| 10 | 1.2547 | 1.9162 | 1.3368 | 1.8364 |
| 100 | 1.2913 | 1.8043 | 1.3522 | 1.7504 |
| 1,000 | 1.3835 | 1.6439 | 1.4239 | 1.6300 |
| **10,000** | **1.5568** | **1.5904** | **1.6041** | **1.6204** |
| 100,000 | 1.8053 | 1.7428 | 1.8336 | 1.7661 |

Validation RMSE of the training-mean baseline, for reference: 1.8404.

### Selected decoders

| Property | SigLIP 2 | CLIP |
|---|---|---|
| Selected alpha | 10,000 | 10,000 |
| Number of weights | 768 | 512 |
| Bias (intercept) | 4.6726 | 4.6726 |
| L2 norm of weights | 0.2684 | 0.2664 |
| Largest absolute weight | 0.0464 | 0.0434 |
| Positive weights | 389 of 768 | 260 of 512 |

The intercept equals the training-set mean rating because the features are standardized on the training split.

## Step 5: Evaluation

Baseline: predict the training-set mean, 4.673, for every image.

MAE and RMSE are the planned metrics. Pearson r, Spearman ρ, Kendall τ, and R² (1 − SSE/SST, computed on the split being scored) are also reported. Correlations are undefined for the constant baseline.

### Fit on each split (selected decoders)

| Encoder | Split | n | MAE | RMSE | Pearson r | R² |
|---|---|---|---|---|---|---|
| SigLIP 2 | Train | 2,136 | 1.264 | 1.557 | 0.630 | 0.346 |
| SigLIP 2 | Validation | 703 | 1.298 | 1.590 | 0.516 | 0.253 |
| SigLIP 2 | Test | 706 | 1.331 | 1.633 | 0.527 | 0.253 |
| CLIP | Train | 2,136 | 1.308 | 1.604 | 0.608 | 0.306 |
| CLIP | Validation | 703 | 1.317 | 1.620 | 0.492 | 0.225 |
| CLIP | Test | 706 | 1.355 | 1.659 | 0.507 | 0.229 |

### Validation split (703 images)

| Method | MAE | RMSE | Pearson r | Spearman ρ | Kendall τ | R² |
|---|---|---|---|---|---|---|
| Training-mean baseline | 1.498 | 1.840 | — | — | — | −0.000 |
| CLIP + ridge | 1.317 | 1.620 | 0.492 | 0.463 | 0.324 | 0.225 |
| SigLIP 2 + ridge | 1.298 | 1.590 | 0.516 | 0.500 | 0.349 | 0.253 |

### Test split (706 images)

| Method | MAE | RMSE | Pearson r | Spearman ρ | Kendall τ | R² |
|---|---|---|---|---|---|---|
| Training-mean baseline | 1.553 | 1.898 | — | — | — | −0.009 |
| CLIP + ridge | 1.355 | 1.659 | 0.507 | 0.499 | 0.346 | 0.229 |
| SigLIP 2 + ridge | 1.331 | 1.633 | 0.527 | 0.516 | 0.360 | 0.253 |

Correlation p-values on test (two-sided): SigLIP 2 Pearson p = 8.4 × 10⁻⁵², Spearman p = 2.5 × 10⁻⁴⁹; CLIP Pearson p = 2.0 × 10⁻⁴⁷, Spearman p = 1.2 × 10⁻⁴⁵.

For reference, predicting the test split's own mean (4.493) for every test image gives RMSE 1.889.

Change relative to the training-mean baseline on test:

| Method | MAE change | RMSE change |
|---|---|---|
| CLIP + ridge | −0.198 (−12.8%) | −0.238 (−12.6%) |
| SigLIP 2 + ridge | −0.222 (−14.3%) | −0.265 (−13.9%) |

### Bootstrap intervals on test

Paired bootstrap over the 706 test images: 10,000 resamples with replacement, NumPy `default_rng(0)`. Each resample scores all three methods on the same images. Intervals are the 2.5th and 97.5th percentiles. This analysis was run on the saved prediction CSVs and is not part of `evaluate.py`.

| Quantity | Point estimate | 95% interval | Share of resamples > 0 |
|---|---|---|---|
| SigLIP 2 RMSE | 1.633 | [1.558, 1.708] | — |
| CLIP RMSE | 1.659 | [1.585, 1.733] | — |
| Baseline RMSE | 1.898 | [1.817, 1.980] | — |
| SigLIP 2 MAE | 1.331 | [1.262, 1.401] | — |
| CLIP MAE | 1.355 | [1.285, 1.425] | — |
| SigLIP 2 Pearson r | 0.527 | [0.476, 0.577] | — |
| CLIP Pearson r | 0.507 | [0.455, 0.558] | — |
| Baseline RMSE − SigLIP 2 RMSE | 0.265 | [0.217, 0.314] | 100.0% |
| Baseline RMSE − CLIP RMSE | 0.238 | [0.195, 0.282] | 100.0% |
| CLIP RMSE − SigLIP 2 RMSE | 0.026 | [−0.004, 0.058] | 95.2% |
| CLIP MAE − SigLIP 2 MAE | 0.024 | [−0.005, 0.053] | 94.8% |
| SigLIP 2 r − CLIP r | 0.020 | [−0.018, 0.060] | 84.7% |

### SigLIP 2 and CLIP predictions compared (test)

| Quantity | Value |
|---|---|
| Correlation between SigLIP 2 and CLIP predictions | 0.816 (validation: 0.824) |
| Mean absolute difference between their predictions | 0.325 |
| Maximum absolute difference between their predictions | 1.733 |
| Images where SigLIP 2 is closer to the human rating | 357 of 706 (50.6%) |
| Images where CLIP is closer to the human rating | 349 of 706 (49.4%) |
| Average of the two predictions: MAE / RMSE / Pearson r / R² | 1.332 / 1.633 / 0.543 / 0.253 |

### Distribution of predictions

| Method | Split | Mean | Std. dev. | Min | 5th pct. | Median | 95th pct. | Max |
|---|---|---|---|---|---|---|---|---|
| Human ratings | Test | 4.493 | 1.889 | 1.00 | 1.00 | 4.683 | 7.333 | 10.00 |
| SigLIP 2 | Test | 4.592 | 0.712 | 2.431 | 3.402 | 4.567 | 5.749 | 6.532 |
| CLIP | Test | 4.593 | 0.654 | 2.820 | 3.586 | 4.540 | 5.746 | 6.582 |
| Human ratings | Validation | 4.660 | 1.840 | 1.00 | 1.172 | 4.800 | 7.500 | 9.29 |
| SigLIP 2 | Validation | 4.700 | 0.745 | 2.338 | 3.457 | 4.701 | 5.957 | 7.430 |
| CLIP | Validation | 4.667 | 0.664 | 2.732 | 3.603 | 4.659 | 5.854 | 6.737 |

Linear fit of predicted rating on human rating (test): SigLIP 2 slope 0.199, intercept 3.699; CLIP slope 0.176, intercept 3.804.

### Errors (test)

Error = predicted − human.

| Quantity | SigLIP 2 | CLIP |
|---|---|---|
| Mean error | +0.100 | +0.100 |
| Std. dev. of error | 1.630 | 1.656 |
| Median absolute error | 1.144 | 1.188 |
| 90th percentile absolute error | 2.712 | 2.743 |
| Maximum absolute error | 4.982 | 4.540 |
| Share within 0.5 points | 22.2% | 23.7% |
| Share within 1 point | 45.3% | 43.3% |
| Share within 2 points | 75.6% | 73.8% |
| Share off by more than 3 points | 6.2% | 6.8% |

### Errors by human-rating interval (test)

Intervals include the lower bound and exclude the upper bound; the last row is [8, 10]. "Share over" is the fraction of images whose prediction is above the human rating.

| Human rating | n | Human mean | SigLIP 2 pred. mean | SigLIP 2 mean error | SigLIP 2 MAE | SigLIP 2 share over | CLIP pred. mean | CLIP mean error | CLIP MAE | CLIP share over |
|---|---|---|---|---|---|---|---|---|---|---|
| exactly 1.0 | 47 | 1.000 | 3.774 | +2.774 | 2.774 | 100.0% | 3.879 | +2.879 | 2.879 | 100.0% |
| [1, 2) | 94 | 1.254 | 3.902 | +2.648 | 2.648 | 100.0% | 3.987 | +2.733 | 2.733 | 100.0% |
| [2, 3) | 57 | 2.334 | 4.226 | +1.892 | 1.892 | 100.0% | 4.276 | +1.942 | 1.942 | 100.0% |
| [3, 4) | 98 | 3.466 | 4.405 | +0.939 | 0.970 | 95.9% | 4.456 | +0.991 | 1.002 | 98.0% |
| [4, 5) | 135 | 4.418 | 4.555 | +0.137 | 0.569 | 51.9% | 4.522 | +0.105 | 0.501 | 55.6% |
| [5, 6) | 147 | 5.441 | 4.814 | −0.628 | 0.718 | 17.7% | 4.791 | −0.650 | 0.745 | 16.3% |
| [6, 7) | 117 | 6.381 | 4.985 | −1.396 | 1.402 | 0.9% | 4.932 | −1.448 | 1.458 | 1.7% |
| [7, 8) | 47 | 7.328 | 5.157 | −2.172 | 2.172 | 0.0% | 5.100 | −2.229 | 2.229 | 0.0% |
| [8, 10] | 11 | 8.550 | 4.972 | −3.578 | 3.578 | 0.0% | 5.082 | −3.468 | 3.468 | 0.0% |

The "exactly 1.0" row is a subset of [1, 2).

### Errors by human-rating interval (validation)

| Human rating | n | Human mean | SigLIP 2 mean error | SigLIP 2 MAE | CLIP mean error | CLIP MAE |
|---|---|---|---|---|---|---|
| exactly 1.0 | 32 | 1.000 | +2.732 | 2.732 | +2.880 | 2.880 |
| [1, 2) | 67 | 1.292 | +2.665 | 2.665 | +2.732 | 2.732 |
| [2, 3) | 67 | 2.407 | +1.959 | 1.960 | +1.967 | 1.967 |
| [3, 4) | 95 | 3.462 | +0.903 | 0.981 | +0.917 | 0.952 |
| [4, 5) | 150 | 4.457 | +0.221 | 0.576 | +0.208 | 0.530 |
| [5, 6) | 132 | 5.419 | −0.583 | 0.726 | −0.627 | 0.715 |
| [6, 7) | 114 | 6.366 | −1.321 | 1.349 | −1.427 | 1.438 |
| [7, 8) | 61 | 7.331 | −2.046 | 2.046 | −2.138 | 2.138 |
| [8, 10] | 17 | 8.401 | −2.866 | 2.866 | −3.107 | 3.107 |

### Predicted-versus-human plots (test)

![SigLIP 2 + ridge, test](outputs/figures/siglip2_ridge_test_scatter.png)

![CLIP + ridge, test](outputs/figures/clip_ridge_test_scatter.png)

## Saved results

| Planned result | File(s) |
|---|---|
| Feature arrays | `outputs/features/{siglip2,clip}_{train,validation,test}.npz` (arrays `X`, `y`, `index`) |
| Trained decoder | `outputs/models/{siglip2,clip}_ridge.joblib` |
| Error comparison | `outputs/metrics/test_metrics.csv` |
| Alpha search | `outputs/metrics/{siglip2,clip}_ridge_alpha_search.csv` |
| Per-image predictions | `outputs/predictions/{siglip2,clip}_ridge_{validation,test}.csv` (columns `index`, `human_rating`, `predicted_rating`) |
| Predicted-versus-human plot | `outputs/figures/{siglip2,clip}_ridge_test_scatter.png` |

## Software

Python 3.13.7, PyTorch 2.15.0, transformers 5.24.1, datasets 5.2.0, scikit-learn 1.9.1, NumPy 2.5.5, SciPy 1.18.1, pandas 3.1.1, matplotlib 3.11.2. macOS 26.7.3, arm64.
