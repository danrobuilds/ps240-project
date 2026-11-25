"""Extension: ask a frontier multimodal model to rate each image's funniness zero-shot.

No task-specific training: each image is sent with the same prompt and the numeric
answer is parsed. Results are appended row-by-row, so an interrupted run resumes
where it stopped. Output goes to outputs/predictions/<provider>_<model>_zeroshot_<split>.csv,
which scripts/evaluate.py picks up automatically for the test split.

API keys are read from OPENAI_API_KEY, ANTHROPIC_API_KEY, or GEMINI_API_KEY.

Usage:
    python -m scripts.zero_shot_llm --provider openai --model <model-name> --limit 20   # pilot
    python -m scripts.zero_shot_llm --provider openai --model <model-name>              # full test set
"""

import argparse
import base64
import io
import re
import time

import pandas as pd
from PIL import Image
from tqdm import tqdm

from src.config import PREDICTIONS_DIR, RATING_MAX, RATING_MIN, SPLITS, TARGET_COLUMN
from src.data import load_split

PROMPT = (
    "You will see an image. Rate how funny a typical person would find this image "
    f"on a scale from {RATING_MIN:g} to {RATING_MAX:g}, where {RATING_MIN:g} means "
    f"'not funny at all' and {RATING_MAX:g} means 'extremely funny'. "
    "Decimal values are allowed. Respond with only the number and nothing else."
)


def to_jpeg_bytes(image: Image.Image, max_side: int = 1024) -> bytes:
    image = image.convert("RGB")
    image.thumbnail((max_side, max_side))
    buf = io.BytesIO()
    image.save(buf, format="JPEG", quality=90)
    return buf.getvalue()


def make_client(provider: str, model: str):
    """Return a function that maps JPEG bytes to the model's raw text answer."""
    if provider == "openai":
        from openai import OpenAI

        client = OpenAI()

        def ask(jpeg: bytes) -> str:
            url = "data:image/jpeg;base64," + base64.b64encode(jpeg).decode()
            resp = client.chat.completions.create(
                model=model,
                messages=[
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": PROMPT},
                            {"type": "image_url", "image_url": {"url": url}},
                        ],
                    }
                ],
            )
            return resp.choices[0].message.content

    elif provider == "anthropic":
        import anthropic

        client = anthropic.Anthropic()

        def ask(jpeg: bytes) -> str:
            resp = client.messages.create(
                model=model,
                max_tokens=64,
                messages=[
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "image",
                                "source": {
                                    "type": "base64",
                                    "media_type": "image/jpeg",
                                    "data": base64.b64encode(jpeg).decode(),
                                },
                            },
                            {"type": "text", "text": PROMPT},
                        ],
                    }
                ],
            )
            return resp.content[0].text

    elif provider == "gemini":
        from google import genai
        from google.genai import types

        client = genai.Client()

        def ask(jpeg: bytes) -> str:
            resp = client.models.generate_content(
                model=model,
                contents=[types.Part.from_bytes(data=jpeg, mime_type="image/jpeg"), PROMPT],
            )
            return resp.text

    else:
        raise ValueError(f"Unknown provider {provider!r}")
    return ask


def parse_rating(text: str) -> float | None:
    match = re.search(r"\d+(?:\.\d+)?", text or "")
    if not match:
        return None
    value = float(match.group())
    return value if RATING_MIN <= value <= RATING_MAX else None


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--provider", choices=["openai", "anthropic", "gemini"], required=True)
    parser.add_argument("--model", required=True, help="Provider's model name")
    parser.add_argument("--split", choices=SPLITS, default="test")
    parser.add_argument("--limit", type=int, help="Only rate the first N images (for pilots)")
    parser.add_argument("--retries", type=int, default=3)
    args = parser.parse_args()

    safe_model = re.sub(r"[^A-Za-z0-9.-]+", "-", args.model)
    out_path = PREDICTIONS_DIR / f"{args.provider}_{safe_model}_zeroshot_{args.split}.csv"
    done = set(pd.read_csv(out_path)["index"]) if out_path.exists() else set()

    ds = load_split(args.split)
    n = min(args.limit, len(ds)) if args.limit else len(ds)
    todo = [i for i in range(n) if i not in done]
    print(f"{len(done)} already rated, {len(todo)} to go -> {out_path}")

    ask = make_client(args.provider, args.model)
    for i in tqdm(todo):
        example = ds[i]
        jpeg = to_jpeg_bytes(example["image"])
        for attempt in range(args.retries):
            try:
                raw = ask(jpeg)
                break
            except Exception as e:  # network / rate-limit errors: back off and retry
                print(f"[{i}] attempt {attempt + 1} failed: {e}")
                time.sleep(2**attempt * 5)
        else:
            continue  # leave unrated; a rerun will retry it

        row = pd.DataFrame(
            [
                {
                    "index": i,
                    "human_rating": example[TARGET_COLUMN],
                    "predicted_rating": parse_rating(raw),
                    "raw_response": raw,
                }
            ]
        )
        row.to_csv(out_path, mode="a", header=not out_path.exists(), index=False)

    df = pd.read_csv(out_path)
    print(f"Done: {len(df)} rows, {df['predicted_rating'].isna().sum()} unparseable answers")


if __name__ == "__main__":
    main()
