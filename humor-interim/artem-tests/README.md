# Artem's tests

Run December 6, 2026, on SigLIP 2 only. Sol, Terra and CLIP would need Dan's score for each image, so those numbers are used as Dan reported them.

**The short version:** SigLIP 2 can usually tell funny from not funny. It's weak at telling *how* funny.

## 1. Funny or not (Artem, Dec 4)

- **What we did:** trained a yes/no version of our model on the same SigLIP 2 features (logistic regression, the yes/no cousin of ridge).
- **What we found:** right on **71%** of the 706 test images (95% interval 68–74%). Guessing gets 50%. Across all 3,545 images it's 75%.
- **Next to the paper:** best image-only model about 70%, best image-and-language models about 78%, people about 82%. These are read off the bars in Figure 6a, so always say "about."

## 2. How funny, among funny images only (Artem, Dec 4)

- **What we did:** kept only images people called funny (352 in the test set), retrained on funny images, and predicted the 1–10 rating.
- **What we found:** **only 7% better than guessing the average every time** (error 1.29 vs. 1.39 points). The correlation with people is 0.36, vs. 0.53 across all images. Same answer across all the funny images.
- **Be fair to it:** some of that drop is automatic, because funny images' ratings are closer together.

## 3. Take the joke out (Artem, Nov 27)

- **What we did:** compared SigLIP 2's scores for 301 originals and their edited copies.
- **What we found:** the original scores higher in **95%** of pairs, but the score drops only 0.75 points on average. People's drops 2.31.
- **The catch:** most "not funny" images are edited copies (308 of 354 in the test set), so SigLIP 2 could be learning "edited = not funny."
- **The check:** we retrained on unedited images only. It still scores the original higher in **87%** of pairs (83–91%) without ever having seen an edit.
- **Don't say** it "gets the joke." Its score also drops if you just blur the original.
- **Don't say** it's "no better than chance" on unedited images. That's only true of 46 hard test images.

## 4. Fade the joke back in (Artem, Nov 27)

- **What we did:** blended each edited image into its original in 5% steps.
- **What we found:** in a typical pair, **about 60% of the rise happens in one fifth of the fade** (a steady rise would be 20%). So it's closer to a jump than a slide. Mirror-image copies jump at the same spot about 90% of the time, so it isn't noise.
- **Why the average looks smooth:** each pair jumps at a different point.
- **Don't say** it has a "categorical sense of funny." Random readouts of SigLIP 2 are just as jumpy, so it's probably noticing the object, not the joke.

## Neuroscience links

- **Our method is like reading out neurons.** We treat SigLIP 2's 768 features like 768 neurons and ask what a simple linear readout can get out of them (Chung & Abbott 2021, *Current Opinion in Neurobiology*, Prof. Chung's own review).
- **Test 3 borrows a neuroscience check:** train a decoder in one condition, then test it in another (Bernardi et al. 2020, *Cell*).
- **Test 4 is like cat-to-dog morphs shown to monkeys** (Freedman et al. 2001, *Science*).

## To rerun

From the PS240 folder:

    humor-interim/.venv/bin/python humor-interim/artem-tests/split_test.py
    humor-interim/.venv/bin/python humor-interim/artem-tests/fade_in_test.py
