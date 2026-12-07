"""Draw the pictures for the slides.

Every picture is a see-through PNG the exact shape of a slide (10 x 5.625 inches) with the
drawing already in place, so in Google Slides it goes at the top-left corner, 10 inches wide.
Charts use two plain colors: blue for the encoder + ridge models, orange for the frontier models.
People are black and the paper's numbers are gray. The charts list every model in
all-models/results.json. To add a model, put its test predictions in all-models/predictions/,
rerun all-models/analyze.py, then rerun this.

Run from the PS240 folder (about 20 seconds):
  humor-interim/.venv/bin/python humor-interim/slides/make_bw_pictures.py
"""
import io
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle
from PIL import Image

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
W, H = 10.0, 5.625                                   # slide size in inches
BLACK, MID, LIGHT = "#000000", "#8C8C8C", "#C9C9C9"
BLUE, ORANGE, GRAY = "#1f77b4", "#ff7f0e", "#9E9E9E"  # ridge models, frontier models, the paper's numbers
plt.rcParams["font.family"] = ["Arial", "Helvetica", "DejaVu Sans"]
BIG, TEXT, SMALL = 13, 11.5, 10.5                    # font sizes

results = json.loads((ROOT / "all-models/results.json").read_text())
MODELS = list(results["models"])                     # in the order of the results table
people = results["people"]
claude = pd.read_csv(ROOT / "claude-ratings/claude_test_ratings.csv")
row_of = dict(zip(claude.filename, range(len(claude))))
pairs = pd.read_csv(ROOT / "pairs/test_pairs.csv")
images = pq.read_table(ROOT / "pairs/sources/test.parquet", columns=["image"])["image"]

# Ratings for each test image, for every model that has them.
ratings = {"Claude Opus 5.5": claude.claude_rating.to_numpy(float)}
for key, name in [("clip_ridge", "CLIP + ridge"), ("siglip2_ridge", "SigLIP 2 + ridge"), ("terra_effort-none", "GPT-6.1 Terra (no reasoning)"),
                  ("terra_effort-medium", "GPT-6.1 Terra (medium reasoning)"), ("sol_effort-medium", "GPT-6.2 Sol")]:
    for f in [ROOT / "daniel-repo/outputs/predictions/siglip2_ridge_test.csv"] + sorted((ROOT / "all-models/predictions").glob("*.csv")):
        if key in f.name.lower() and name not in ratings:
            ratings[name] = pd.read_csv(f).sort_values("index").predicted_rating.to_numpy(float)
SHORT = {"GPT-6.1 Terra (no reasoning)": "Terra (no reasoning)", "GPT-6.1 Terra (medium reasoning)": "Terra (medium)"}
short = lambda name: SHORT.get(name, name)
color_of = lambda name: BLUE if "ridge" in name else ORANGE

EXAMPLE = ("F20.jpg", "FM110.jpg")                  # a dog under a bedsheet ghost costume, and the same sheet with the dog edited out


def photo(filename):
    return Image.open(io.BytesIO(images[row_of[filename]].as_py()["bytes"])).convert("RGB")


def slide():
    """A blank see-through slide. Positions are in inches from the top-left corner, like the ruler in Google Slides."""
    fig = plt.figure(figsize=(W, H), dpi=200)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, W); ax.set_ylim(H, 0); ax.axis("off")
    return fig, ax


def save(fig, name):
    fig.savefig(HERE / name, transparent=True)
    plt.close(fig)
    print("saved", name)


def place(ax, img, x, y, height, frame=True):
    """Put a picture with its top-left corner at (x, y). Returns its width in inches."""
    width = height * img.width / img.height
    ax.imshow(np.asarray(img), extent=(x, x + width, y + height, y), aspect="auto", interpolation="lanczos", zorder=2)
    if frame:
        ax.add_patch(Rectangle((x, y), width, height, fc="none", ec=MID, lw=0.6, zorder=3))
    return width


def tint(color, strength):
    """A lighter version of a color: 0 is white, 1 is the color itself."""
    rgb = np.array(matplotlib.colors.to_rgb(color))
    return tuple(1 - strength * (1 - rgb))


def bars(ax, x0, y0, width, rows, top, heading, fmt, step=0.36, thick=0.2, label_width=2.0):
    """Horizontal bars. rows = (label, value, color, interval or None)."""
    ax.text(x0, y0, heading, fontsize=BIG, fontweight="bold", color=BLACK, va="center")
    left = x0 + label_width
    scale = (width - label_width - 0.65) / top
    for k, (label, value, color, interval) in enumerate(rows):
        y = y0 + 0.42 + k * step
        ax.text(left - 0.12, y, label, fontsize=TEXT, color=BLACK, ha="right", va="center")
        ax.add_patch(Rectangle((left, y - thick / 2), value * scale, thick, fc=color, ec=color, lw=0.9, zorder=3))
        end = value
        if interval:
            ax.plot([left + interval[0] * scale, left + interval[1] * scale], [y, y], color=BLACK if color != BLACK else MID, lw=1.1, zorder=4)
            end = max(value, interval[1])
        ax.text(left + end * scale + 0.08, y, fmt(value, color), fontsize=TEXT, color=BLACK, va="center")
    ax.plot([left, left], [y0 + 0.42 - step / 2, y0 + 0.42 + (len(rows) - 0.5) * step], color=BLACK, lw=0.8, zorder=5)
    return left, scale, y0 + 0.42 + (len(rows) - 0.5) * step


def arrow(ax, x1, y1, x2, y2):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=11, lw=1.1, color=BLACK, zorder=4, shrinkA=0, shrinkB=0))


def box(ax, x, y, w, h, title, lines, edge=BLACK, size=TEXT, lw=1.1):
    ax.add_patch(FancyBboxPatch((x, y - h / 2), w, h, boxstyle="round,pad=0,rounding_size=0.05", fc="white", ec=edge, lw=lw, zorder=2))
    rows = ([title] if title else []) + list(lines)
    for k, line in enumerate(rows):
        ax.text(x + w / 2, y + (k - (len(rows) - 1) / 2) * 0.235, line, fontsize=size, fontweight="bold" if (title and k == 0) else "normal",
                color=BLACK, ha="center", va="center", zorder=3)


def row_of_photos(ax, names, x_left, x_right, y, gap=0.12, height=None):
    """A row of photos with the same height, filling the space from x_left to x_right."""
    shapes = [photo(n) for n in names]
    if height is None:
        height = (x_right - x_left - gap * (len(names) - 1)) / sum(im.width / im.height for im in shapes)
    x = x_left
    for im in shapes:
        x += place(ax, im, x, y, height) + gap
    return height


# ---------- Slide 1: three test images down the right side ----------
fig, ax = slide()
y, width = 0.5, 2.3
for name in ["O41.jpg", "O1746.jpg", "O1298.jpg"]:   # giraffe photobomb, chicks and their shadow, pug on the phone
    im = photo(name)
    height = width * im.height / im.width
    place(ax, im, 7.2, y, height)
    y += height + 0.15
save(fig, "img_title.png")

# ---------- Slide 2: three of the paper's pairs ----------
fig, ax = slide()
PAIRS = [("F20.jpg", "FM110.jpg"), ("O1229.jpg", "M379.jpg"), ("F963.jpg", "FM954.jpg")]   # dog ghost, goldfish with a shark fin, giraffe photobomb
inner, between, x_left, x_right, y = 0.07, 0.42, 0.6, 9.4, 2.95
ratio = sum(photo(a).width / photo(a).height + photo(b).width / photo(b).height for a, b in PAIRS)
height = (x_right - x_left - inner * len(PAIRS) - between * (len(PAIRS) - 1)) / ratio
x = x_left
for k, (a, b) in enumerate(PAIRS):
    for name, label in ((a, "Original"), (b, "Joke edited out")):
        w = place(ax, photo(name), x, y, height)
        if k == 0:
            ax.text(x + w / 2, y - 0.17, label, fontsize=SMALL, fontweight="bold", color=BLACK, ha="center", va="center")
        ax.text(x + w / 2, y + height + 0.2, f"{claude.human_rating[row_of[name]]:.1f}", fontsize=TEXT, color=BLACK, ha="center", va="center")
        x += w + inner
    x += between - inner
ax.text(x_left, y + height + 0.52, "Below each image: people's average rating, from 1 to 10.", fontsize=SMALL, color=BLACK, va="center")
save(fig, "bw_example_pair.png")

# ---------- Slide 3: one joke faded back in ----------
fig, ax = slide()
edited, original = np.asarray(photo("M379.jpg"), float), np.asarray(photo("O1229.jpg"), float)
size, y, steps, gap = 1.3, 3.55, (0, 25, 50, 75, 100), 0.28
x0 = (W - len(steps) * size - (len(steps) - 1) * gap) / 2
for k, p in enumerate(steps):
    blend = Image.fromarray(((1 - p / 100) * edited + p / 100 * original).astype(np.uint8))
    x = x0 + k * (size + gap)
    place(ax, blend, x, y, size * blend.height / blend.width)
    if k < len(steps) - 1:
        arrow(ax, x + size + 0.04, y + size * blend.height / blend.width / 2, x + size + gap - 0.04, y + size * blend.height / blend.width / 2)
below = y + size * original.shape[0] / original.shape[1] + 0.22
ax.text(x0 + size / 2, below, "joke edited out", fontsize=TEXT, color=BLACK, ha="center", va="center")
ax.text(x0 + 2 * (size + gap) + size / 2, below, "faded back in", fontsize=TEXT, color=BLACK, ha="center", va="center")
ax.text(x0 + 4 * (size + gap) + size / 2, below, "original", fontsize=TEXT, color=BLACK, ha="center", va="center")
save(fig, "img_fade_strip.png")

# ---------- Slide 4: the two ways to get a rating ----------
fig, ax = slide()
r1, r2 = 2.55, 4.35
side = 1.25
place(ax, photo(EXAMPLE[0]), 0.55, (r1 + r2) / 2 - side / 2, side)
ax.text(0.55 + side / 2, (r1 + r2) / 2 + side / 2 + 0.2, "an image", fontsize=SMALL, color=BLACK, ha="center", va="center")
for y in (r1, r2):                                    # the image feeds both rows
    ax.plot([0.55 + side + 0.1, 2.15, 2.15], [(r1 + r2) / 2, (r1 + r2) / 2, y], color=BLACK, lw=1.1, zorder=4)
    arrow(ax, 2.15, y, 2.5, y)
ax.text(2.55, r1 - 0.72, "1.  Frozen image encoder + ridge regression", fontsize=BIG, fontweight="bold", color=BLUE, va="center")
box(ax, 2.55, r1, 1.9, 0.8, "Image encoder", ["CLIP or SigLIP 2, frozen"], edge=BLUE, lw=1.6)
arrow(ax, 4.5, r1, 4.8, r1)
cells = 12
shade = np.random.default_rng(3).uniform(0.2, 0.9, cells)
for k in range(cells):
    ax.add_patch(Rectangle((4.85 + k * 0.1, r1 - 0.13), 0.1, 0.26, fc=tint(BLUE, float(shade[k])), ec="white", lw=0.5, zorder=3))
ax.text(4.85 + cells * 0.05, r1 + 0.33, "embedding", fontsize=SMALL, color=BLACK, ha="center", va="center")
ax.text(4.85 + cells * 0.05, r1 - 0.33, "512 or 768 numbers", fontsize=SMALL, color=BLACK, ha="center", va="center")
arrow(ax, 6.1, r1, 6.4, r1)
box(ax, 6.45, r1, 2.05, 0.8, "Ridge regression", ["fit on 2,136 rated images"], edge=BLUE, size=SMALL + 0.5, lw=1.6)
arrow(ax, 8.55, r1, 8.85, r1)
ax.text(8.9, r1, "rating\n1 to 10", fontsize=TEXT, fontweight="bold", color=BLACK, va="center", linespacing=1.2)
ax.text(2.55, r2 - 0.78, "2.  Ask a frontier model directly", fontsize=BIG, fontweight="bold", color=ORANGE, va="center")
box(ax, 2.55, r2, 2.75, 0.9, None, ["“Rate how funny a typical person would", "find this image on a scale from 1 to 10.”"], edge=MID, size=SMALL)
arrow(ax, 5.35, r2, 5.65, r2)
box(ax, 5.7, r2, 2.8, 0.9, "Frontier model, no training", ["GPT-6.1 Terra, GPT-6.2 Sol,", "Claude Opus 5.5"], edge=ORANGE, size=SMALL + 0.5, lw=1.6)
arrow(ax, 8.55, r2, 8.85, r2)
ax.text(8.9, r2, "rating\n1 to 10", fontsize=TEXT, fontweight="bold", color=BLACK, va="center", linespacing=1.2)
save(fig, "bw_methods.png")

# ---------- Slide 5: the results table, with the paper's numbers under it ----------
OURS = [("Always predict the training mean", "1.553", "1.898", "–", None), ("CLIP + ridge", "1.355", "1.659", "0.507", BLUE), ("SigLIP 2 + ridge", "1.331", "1.633", "0.527", BLUE),
        ("GPT-6.1 Terra, no reasoning", "1.379", "1.756", "0.601", ORANGE), ("GPT-6.1 Terra, medium reasoning", "1.434", "1.797", "0.578", ORANGE),
        ("GPT-6.2 Sol", "1.255", "1.597", "0.635", ORANGE), ("Claude Opus 5.5", "1.208", "1.534", "0.672", ORANGE)]
PAPER = [("LLaVA, fine-tuned on HumorDB (the paper's best)", "–", "1.68", "–"), ("ViT-G/14, trained on HumorDB", "–", "1.76", "–"),
         ("Gemini 1.5 Flash, zero-shot", "–", "2.06", "–"), ("GPT-4o, zero-shot", "–", "2.61", "–")]
fig, ax = slide()
x_name, cols, y, step = 1.2, [6.35, 7.6, 8.85], 2.05, 0.262
for x, head in zip(cols, ["MAE", "RMSE", "Pearson r"]):
    ax.text(x, y, head, fontsize=TEXT, fontweight="bold", color=BLACK, ha="right", va="center")
ax.text(x_name - 0.25, y, "Our runs, on the paper's 706 test images", fontsize=TEXT, fontweight="bold", color=BLACK, va="center")
ax.plot([x_name - 0.3, 9.0], [y + step * 0.55] * 2, color=BLACK, lw=1.0)
for k, row in enumerate(OURS):
    yy = y + (k + 1.1) * step
    best = row[0] == "Claude Opus 5.5"
    if row[4]:
        ax.add_patch(Rectangle((x_name - 0.24, yy - 0.065), 0.13, 0.13, fc=row[4], ec=row[4], zorder=3))
    ax.text(x_name, yy, row[0], fontsize=TEXT, color=BLACK, va="center", fontweight="bold" if best else "normal")
    for x, value in zip(cols, row[1:4]):
        ax.text(x, yy, value, fontsize=TEXT, color=BLACK, ha="right", va="center", fontweight="bold" if best else "normal")
y2 = y + (len(OURS) + 1.75) * step
ax.plot([x_name - 0.3, 9.0], [y2 - step * 0.62] * 2, color=MID, lw=0.7)
ax.text(x_name - 0.25, y2, "Reported in the paper, same test images", fontsize=TEXT, fontweight="bold", color=BLACK, va="center")
for k, row in enumerate(PAPER):
    yy = y2 + (k + 1.05) * step
    ax.add_patch(Rectangle((x_name - 0.24, yy - 0.065), 0.13, 0.13, fc=GRAY, ec=GRAY, zorder=3))
    ax.text(x_name, yy, row[0], fontsize=TEXT, color=BLACK, va="center")
    for x, value in zip(cols, row[1:]):
        ax.text(x, yy, value, fontsize=TEXT, color=BLACK if value != "–" else MID, ha="right", va="center")
save(fig, "bw_results_table.png")

# ---------- Slide 6: how much of the scale each model uses ----------
fig, ax = slide()
y_people = claude.human_rating.to_numpy()
names = [m for m in MODELS if m in ratings]
NARROW = {"GPT-6.1 Terra (no reasoning)": "Terra (none)", "GPT-6.1 Terra (medium reasoning)": "Terra (medium)"}
gap_x = 0.22
size = min(2.55, (8.55 - (len(names) - 1) * gap_x) / len(names))      # one row of square panels
x_first = (W - len(names) * size - (len(names) - 1) * gap_x) / 2 + 0.15
y_first = 2.55 if size < 2 else 2.3
to_axis = lambda v: (v - 0.5) / 10.0
small = size < 2
for k, name in enumerate(names):
    x0 = x_first + k * (size + gap_x)
    ax.add_patch(Rectangle((x0, y_first), size, size, fc="none", ec=BLACK, lw=0.8, zorder=3))
    ax.plot([x0, x0 + size], [y_first + size, y_first], color=MID, lw=0.8, ls=(0, (4, 3)), zorder=2)
    ax.scatter(x0 + to_axis(y_people) * size, y_first + size - to_axis(np.clip(ratings[name], 0.5, 10.5)) * size, s=2.4 if small else 5, color=color_of(name), alpha=0.45, lw=0, zorder=4)
    if small:
        ax.text(x0, y_first - 0.38, NARROW.get(name, name), fontsize=SMALL, fontweight="bold", color=BLACK, va="center")
        ax.text(x0, y_first - 0.15, f"SD {results['models'][name]['sd']:.2f}", fontsize=SMALL, color=BLACK, va="center")
    else:
        ax.text(x0, y_first - 0.16, short(name), fontsize=TEXT, fontweight="bold", color=BLACK, va="center")
        ax.text(x0 + size, y_first - 0.16, f"SD {results['models'][name]['sd']:.2f}", fontsize=TEXT, color=BLACK, va="center", ha="right")
    for t in (2, 6, 10) if small else (2, 4, 6, 8, 10):
        ax.text(x0 + to_axis(t) * size, y_first + size + 0.13, str(t), fontsize=SMALL - 1, color=BLACK, ha="center", va="center")
        if k == 0:
            ax.text(x0 - 0.1, y_first + size - to_axis(t) * size, str(t), fontsize=SMALL - 1, color=BLACK, ha="right", va="center")
ax.text(x_first + (len(names) * size + (len(names) - 1) * gap_x) / 2, y_first + size + 0.4, "People's average rating", fontsize=TEXT, color=BLACK, ha="center", va="center")
ax.text(x_first - 0.42, y_first + size / 2, "Model's rating", fontsize=TEXT, color=BLACK, ha="center", va="center", rotation=90)
save(fig, "bw_spread.png")

# ---------- Slide 7: funny or not, and how funny ----------
fig, ax = slide()
rows = [("People, in the paper", 82, BLACK, None), ("Paper's best vision-language model", 78, GRAY, None), ("Paper's best vision-only model", 70, GRAY, None)]
rows += [(short(m), results["models"][m]["funny_or_not_accuracy"], color_of(m), results["models"][m]["funny_or_not_interval"]) for m in MODELS]
rows.sort(key=lambda r: -r[1])
left, scale, bottom = bars(ax, 0.55, 2.0, 4.75, rows, 100, "Funny or not: accuracy", lambda v, color: (f"about {v:.0f}%" if color in (GRAY, BLACK) else f"{v:.0f}%"),
                           label_width=2.55, step=min(0.4, 2.95 / len(rows)), thick=min(0.2, 1.7 / len(rows)))
ax.plot([left + 50 * scale] * 2, [2.0 + 0.42 - 0.2, bottom], color=BLACK, lw=0.8, ls=(0, (3, 3)), zorder=6)
ax.text(left + 50 * scale, bottom + 0.14, "chance", fontsize=SMALL, color=BLACK, ha="center", va="center")
order = sorted(MODELS, key=lambda m: -results["models"][m]["r"])
x0, y0 = 5.75, 2.0
ax.text(x0, y0, "How funny: correlation with people's ratings", fontsize=BIG, fontweight="bold", color=BLACK, va="center")
left, scale = x0 + 1.55, (3.7 - 1.55 - 0.55) / 0.8
KEY = [("r", 0.4, "all 706 images"), ("r_among_funny", 1.0, "the 352 funny images only")]
for j, (key, strength, label) in enumerate(KEY):
    ax.add_patch(Rectangle((x0 + j * 1.55, y0 + 0.25), 0.16, 0.16, fc=tint("#555555", strength), ec="none", zorder=3))
    ax.text(x0 + j * 1.55 + 0.23, y0 + 0.33, label, fontsize=SMALL, color=BLACK, va="center")
gap = min(0.72, 2.6 / len(order))                    # room for each model's two bars
thick, apart = (0.2, 0.24) if gap > 0.6 else (0.15, 0.17)
for k, m in enumerate(order):
    y = y0 + 0.85 + k * gap
    ax.text(left - 0.12, y + apart / 2, short(m), fontsize=TEXT, color=BLACK, ha="right", va="center")
    for j, (key, strength, label) in enumerate(KEY):
        value = results["models"][m][key]
        ax.add_patch(Rectangle((left, y + j * apart - thick / 2), value * scale, thick, fc=tint(color_of(m), strength), ec="none", zorder=3))
        lo, hi = results["models"][m][key + "_interval"]
        ax.plot([left + lo * scale, left + hi * scale], [y + j * apart] * 2, color=BLACK, lw=1.1, zorder=4)
        ax.text(left + hi * scale + 0.08, y + j * apart, f"{value:.2f}", fontsize=TEXT if gap > 0.6 else SMALL, color=BLACK, va="center")
ax.plot([left, left], [y0 + 0.85 - 0.2, y0 + 0.85 + (len(order) - 1) * gap + apart + 0.2], color=BLACK, lw=0.8, zorder=5)
save(fig, "bw_funny.png")

# ---------- Slide 8: the joke edited out ----------
fig, ax = slide()
many = len([m for m in MODELS if m in ratings]) > 3
height, x_img, y_img = (1.2 if many else 1.5), [2.45, 3.95] if many else [2.25, 3.95], 2.15
for x, name, label in zip(x_img, EXAMPLE, ["Original", "Joke edited out"]):
    w = place(ax, photo(name), x, y_img, height)
    ax.text(x + w / 2, y_img - 0.17, label, fontsize=TEXT, fontweight="bold", color=BLACK, ha="center", va="center")
table = [("People", claude.human_rating.to_numpy())] + [(short(m), ratings[m]) for m in MODELS if m in ratings]
for k, (label, values) in enumerate(table):
    y = y_img + height + 0.3 + k * (0.26 if many else 0.29)
    ax.text(x_img[0] - 0.15, y, label, fontsize=TEXT, color=BLACK, ha="right", va="center")
    for x, name in zip(x_img, EXAMPLE):
        ax.text(x + w / 2, y, f"{values[row_of[name]]:.1f}", fontsize=TEXT, color=BLACK, ha="center", va="center")
rows = [("People", people["pair_drop"], BLACK, people["pair_drop_interval"])]
rows += sorted([(short(m), results["models"][m]["pair_drop"], color_of(m), results["models"][m]["pair_drop_interval"]) for m in MODELS], key=lambda r: -r[1])
bars(ax, 5.95, 2.0, 3.5, rows, 3.6, f"Average drop, {people['pairs']} pairs", lambda v, color: f"{v:.2f}", label_width=1.6, step=min(0.42, 3.0 / len(rows)))
save(fig, "bw_edited.png")

# ---------- Slide 9: the joke faded back in ----------
fig, ax = slide()
k_pair = int(np.where(pairs.original_filename.values == EXAMPLE[0])[0][0])
curves = {"SigLIP 2 + ridge": (np.linspace(0, 100, 21), np.load(ROOT / "artem-tests/fade_in_curves.npz")["scores"][k_pair, 0])}
if (ROOT / "all-models/fade_clip.npz").exists():
    curves["CLIP + ridge"] = (np.linspace(0, 100, 21), np.load(ROOT / "all-models/fade_clip.npz")["scores"][k_pair, 0])
cf = pd.read_csv(ROOT / "claude-ratings/claude_fade_in.csv")
cf = cf[cf.original == EXAMPLE[0]].sort_values("percent_faded_in")
curves["Claude Opus 5.5"] = (cf.percent_faded_in.to_numpy(float), cf.claude_rating.to_numpy(float))
for key, name in [("sol_effort-medium", "GPT-6.2 Sol"), ("terra_effort-medium", "GPT-6.1 Terra (medium reasoning)"), ("terra_effort-none", "GPT-6.1 Terra (no reasoning)")]:
    for f in sorted((ROOT / "all-models").glob("fade_openai_*.csv")):
        if key in f.name:
            g = pd.read_csv(f)
            g = g[g.original == EXAMPLE[0]].sort_values("percent_faded_in")
            curves[name] = (g.percent_faded_in.to_numpy(float), g.rating.to_numpy(float))
x_left, x_right, y_top, y_bottom = 1.05, 5.25, 3.3, 5.0
to_x = lambda p: x_left + p / 100 * (x_right - x_left)
to_y = lambda v: y_bottom - (v - 1) / 7 * (y_bottom - y_top)
edited, original = np.asarray(photo(EXAMPLE[1]), float), np.asarray(photo(EXAMPLE[0]), float)
thumb = 0.92
for p in (0, 25, 50, 75, 100):
    blend = Image.fromarray(((1 - p / 100) * edited + p / 100 * original).astype(np.uint8))
    place(ax, blend, to_x(p) - thumb / 2, 2.0, thumb)
for v in (2, 4, 6, 8):
    ax.plot([x_left, x_right], [to_y(v)] * 2, color=LIGHT, lw=0.6, zorder=1)
    ax.text(x_left - 0.1, to_y(v), str(v), fontsize=SMALL, color=BLACK, ha="right", va="center")
for p in (0, 25, 50, 75, 100):
    ax.text(to_x(p), y_bottom + 0.15, f"{p}%", fontsize=SMALL, color=BLACK, ha="center", va="center")
ax.plot([x_left, x_right], [y_bottom] * 2, color=BLACK, lw=0.8)
ax.text((x_left + x_right) / 2, y_bottom + 0.4, "How much of the original is blended in", fontsize=TEXT, color=BLACK, ha="center", va="center")
ax.text(x_left - 0.42, (y_top + y_bottom) / 2, "Rating", fontsize=TEXT, color=BLACK, ha="center", va="center", rotation=90)
STYLE = {"SigLIP 2 + ridge": dict(color=BLUE, lw=2.0), "CLIP + ridge": dict(color=BLUE, lw=1.6, ls=(0, (4, 2))),
         "Claude Opus 5.5": dict(color=ORANGE, lw=2.0, marker="o", ms=4),
         "GPT-6.2 Sol": dict(color=ORANGE, lw=1.4, ls=(0, (4, 2)), marker="s", ms=3.5),
         "GPT-6.1 Terra (medium reasoning)": dict(color=ORANGE, lw=1.2, ls=(0, (1, 1.5)), marker="^", ms=3.5),
         "GPT-6.1 Terra (no reasoning)": dict(color=ORANGE, lw=1.2, ls=(0, (1, 1.5)), marker="v", ms=3.5)}
ends = sorted(curves, key=lambda n: -curves[n][1][-1])
label_y = [to_y(curves[n][1][-1]) for n in ends]
for k in range(1, len(label_y)):                     # keep the labels from touching
    label_y[k] = max(label_y[k], label_y[k - 1] + 0.19)
for name, yy in zip(ends, label_y):
    px, py = curves[name]
    ax.plot(to_x(px), to_y(py), zorder=4, solid_capstyle="round", **STYLE[name])
    ax.plot([x_right + 0.08, x_right + 0.19, x_right + 0.3], [yy, yy, yy], markevery=[1], **STYLE[name])   # a short sample of the line, as a key
    ax.text(x_right + 0.36, yy, short(name), fontsize=SMALL, color=BLACK, va="center")
rows = []
for name, f in results["fade"].items():
    rows.append((name, f["median_share_of_rise_in_steepest_fifth"] * 100, BLUE, None))
    rows.append(("shuffled ratings", f["shuffled_ratings_readouts"] * 100, GRAY, None))
left, scale, bottom = bars(ax, 6.95, 2.3, 2.6, rows, 80, "", lambda v, color: f"{v:.0f}%", label_width=1.3, step=0.36, thick=0.18)
ax.text(6.95, 2.0, "Share of the rise that comes", fontsize=TEXT, fontweight="bold", color=BLACK, va="center")
ax.text(6.95, 2.21, "within one fifth of the fade", fontsize=TEXT, fontweight="bold", color=BLACK, va="center")
ax.plot([left + 20 * scale] * 2, [2.3 + 0.42 - 0.18, bottom], color=BLACK, lw=0.8, ls=(0, (3, 3)), zorder=6)
ax.text(left + 20 * scale, bottom + 0.14, "steady rise: 20%", fontsize=SMALL, color=BLACK, ha="center", va="center")
ax.text(6.95, bottom + 0.5, f"All pairs with a clear rise:\n{results['fade']['SigLIP 2 + ridge']['pairs_with_a_clear_rise']} for SigLIP 2" +
        (f", {results['fade']['CLIP + ridge']['pairs_with_a_clear_rise']} for CLIP" if "CLIP + ridge" in results["fade"] else ""), fontsize=SMALL, color=BLACK, va="center", linespacing=1.3)
save(fig, "bw_fade.png")

# ---------- Slide 10: a row of test images under the takeaways ----------
fig, ax = slide()
row_of_photos(ax, ["F327.jpg", "F314.jpg", "F881.jpg", "O1456.jpg", "O746.jpg", "O1398.jpg"], 0.6, 9.4, 3.85)   # cat in a window, cat with yogurt, dog in a couch, husky, dog with a martini, orangutan
save(fig, "img_closing_row.png")
