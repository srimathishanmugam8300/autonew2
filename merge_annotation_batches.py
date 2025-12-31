import os
import json

FIRST = "data/final/llm_annotations/annotated_batch.json"
SECOND = "data/final/llm_annotations/annotated_second_pass.json"

OUT = "data/final/llm_annotations/annotated_merged.json"


def load_json(path):
    with open(path, "r") as f:
        return json.load(f)


if __name__ == "__main__":

    print("🔹 Loading annotation batches...")

    first = load_json(FIRST)
    second = load_json(SECOND)

    merged = first + second

    os.makedirs(os.path.dirname(OUT), exist_ok=True)

    with open(OUT, "w") as f:
        json.dump(merged, f, indent=2)

    print(f"\n✅ Merged samples: {len(merged)}")
    print(f"Saved to: {OUT}")
