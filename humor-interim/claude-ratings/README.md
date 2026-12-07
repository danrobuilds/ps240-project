# Claude as a humor rater

Run December 6, 2026, with Claude Opus 5.5 on Vincent's Claude plan (no extra cost).

**The short version:** Claude can tell *what's* funny about as well as a person. Like SigLIP 2, it's much weaker at *how* funny.

## What we did

- **Showed it examples first.** Dan asked GPT cold. We showed Claude 24 training images with people's real average ratings, then had it rate 40 new images without the answers.
- **Kept it blind.** We used 19 separate Claude sessions and renamed every image. No session saw two versions of the same scene, and the logs show none of them opened anything else.
- **Picked the method on practice images.** We chose Opus and the examples on 240 validation images, then ran the 706 test images once.

## Results on the 706 test images

| | Average miss (MAE) | RMSE | Correlation |
|---|---|---|---|
| SigLIP 2 | 1.33 | 1.63 | 0.53 |
| Sol (as Dan reported) | 1.26 | 1.60 | 0.64 |
| **Claude** | **1.21** | **1.53** | **0.67** (95% interval 0.63–0.71) |

| Artem's tests | SigLIP 2 | Claude | People |
|---|---|---|---|
| Funny or not | 71% right | **81%** right (78–84%) | about 82% (paper's Figure 6a) |
| How funny, among funny images | 7% better than guessing the average | 11% better | |
| Average drop when the joke is removed | 0.75 points | 2.95 points | 2.31 points |
| Tracks which edits hurt most (Spearman) | 0.26 | 0.47 | |

## Say this, not that

- **Say** Claude is "slightly ahead of" Sol. **Don't say** it "beat" Sol: the gap is within the margin of error, and Claude saw examples that Sol didn't.
- **Say** "about as good as people at funny or not." The 82% is read off a bar chart.
- **Say** "how funny is harder." Part of that is automatic, since funny images' ratings are closer together.
- **Don't compare** Claude's rescaled error (1.41) with Sol's raw error (1.60). Use 1.53 vs. 1.60.
- **Call the fade-in an example.** It's six hand-picked pairs with one rating per step. The dog in the wall is the clearest jump, and most of the others rise more gradually.

## Likely questions

- **You used Claude on this project. Did it grade itself?** No. The answer key is people's ratings, and the scoring is plain arithmetic. The raters were separate sessions that never saw the test answers.
- **Could Claude have seen these images in training?** Yes, we can't rule it out, because HumorDB is public. The same goes for GPT.
- **Is Claude better, or did the examples help?** On the practice images, the examples barely changed the correlation (0.61 to 0.63) but fixed how it used the scale (RMSE 1.84 to 1.63). A fair race would give Sol the same examples.

## Files

- `claude_test_ratings.csv`: Claude's rating and description of the joke for every test image
- `claude_fade_in.csv` and `fade_in_dog.png`: the fade-in test
- `anthropic_claude-opus-5-5_24-examples_test.csv`: the same ratings in the format Dan's code reads
- `score_claude.py`: recomputes every number above
