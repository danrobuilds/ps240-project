# PS240 matched-image analysis • November 28, 2026

Daniel's scripts extracted frozen SigLIP 2 image features and fit a ridge regression to mean human funniness on a 1–10 scale. Training used 2,136 images. The 703 validation images selected a ridge penalty of 10,000 by RMSE. All results below are on the 706 held-out images or matched subsets of those images.

## Overall predictions

The training-mean predictor had RMSE 1.898 and MAE 1.553. The fitted predictor had RMSE 1.633 and MAE 1.331. Pearson r was 0.528 and Spearman rho was 0.516 for the fitted predictor. HumorDB Table 3 reports full-test RMSE 1.70 ± 0.22 for fine-tuned LLaVA. The training procedures differ, so the published number serves as context.

## Same scene, before and after an edit

The authors’ image mapping yields 301 disjoint original/edited pairs within the test split. In paired_predictions.csv each row contains both filenames, human and predicted scores, and the two differences. Both differences use original minus edited. A negative value means the edit scored higher.

Across 301 pairs the average absolute rating change was 2.57 points for humans and 0.76 for the model. The rank correlation between the signed changes was 0.261 (95% percentile interval 0.158–0.362, resampling whole pairs). Among the 300 pairs with unequal human scores, the model agreed on which version was funnier 247 times (82.3%). Always choosing the original would agree 257 times (85.7%). The model agreed on 245 of 257 original wins and 2 of 43 edit wins.

The paper reports 300 pairs. Restricting the released mapping to the 300 pairs with opposite binary labels gives essentially the same result (rho 0.258). This binary-label subset and the 300 pairs with unequal human mean scores differ. Exact membership of the paper’s historical paired subset remains unverified.

O16.jpg and M516.jpg were chosen before viewing predictions. Mean human scores were 4.20 and 1.75. Model scores were 4.78 and 4.74. This illustrates one small model response alongside the systematic analysis of all pairs.

## Sources and local reproduction

[Daniel's code at the version used](https://github.com/danrobuilds/ps240-project/tree/1529992e7c726caaae9b5ff4ff01e20981f1f9d1/scripts) · [HumorDB dataset](https://huggingface.co/datasets/kreimanlab/HumorDB/tree/d08336cca09d37f95afe7a9ae2ee1f65fba45f2b) · [Original/edited map](https://github.com/kreimanlab/HumorDB/blob/d08268a0393e89b1bf82a3d15eb44e4fad75bfcb/mod2org.csv) · [Jain et al., Table 3](https://openaccess.thecvf.com/content/ICCV2025/papers/Jain_HumorDB_Can_AI_understand_graphical_humor_ICCV_2025_paper.pdf#page=8)

The local humor-interim directory contains the verified source, runner and data. From that directory, run ./run_all.sh followed by the local snapshot directory of google/siglip2-base-patch16-224 (revision 75de2d55ec2d0b4efc50b3e9ad70dba96a7b2fa2). To regenerate just the pair statistics from saved predictions, run .venv/bin/python paired_analysis.py daniel-repo/outputs/predictions/siglip2_ridge_test.csv. The archive includes the analysis outputs.
