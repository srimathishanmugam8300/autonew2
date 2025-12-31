import os
from dotenv import load_dotenv
load_dotenv()

import json
import time
from typing import List

from tqdm import tqdm
from openai import OpenAI


# =========================
#  CONFIG
# =========================

BATCH_INPUT = "data/intermediate/sampling/second_pass_llm_batch.json"
OUT_PATH = "data/final/llm_annotations/annotated_second_pass.json"

MODEL_NAME = "gpt-4o-mini"   # good balance of cost + reliability
TEMP = 0.2                    # stable + deterministic for annotation


# =========================
#  INIT OPENAI CLIENT
# =========================

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")


# =========================
#  LLM CALL
# =========================

def call_llm(prompt: str) -> str:
    """
    Sends prompt to OpenAI and returns raw model text response.
    """

    response = client.chat.completions.create(
        model=MODEL_NAME,
        temperature=TEMP,
        messages=[
            {
                "role": "system",
                "content": (
                    "You are a careful and conservative dataset labeling "
                    "supervisor. You MUST return ONLY valid JSON. "
                    "Prefer abstaining (label='unknown') over guessing."
                )
            },
            {"role": "user", "content": prompt}
        ]
    )

    return response.choices[0].message.content


# =========================
#  PROMPT BUILDER
# =========================

def build_sample_prompt(sample):
    return f"""
You are given structured evidence about an unlabeled image sample.

IMAGE ID: {sample['image']}
CLUSTER: {sample['cluster']}
REGION: {sample['region']}
DISTANCE TO CENTER: {sample['distance_to_center']}

PROTOTYPE SIMILARITY SCORES (0–9):
{json.dumps(sample['similarity'], indent=2)}

Decision rules:

- Core samples with strong similarity → high confidence
- Mid samples with moderate similarity → medium confidence
- Boundary samples / mixed similarity → low confidence
- If similarity to all classes is weak → label = "unknown" (do not guess)

Confidence scale guideline:
- high confidence: 0.85–1.00
- medium confidence: 0.60–0.85
- low confidence: 0.30–0.60
- abstain / unknown: ≤ 0.25

You MUST return ONLY valid JSON in this exact format:

{{
  "image": "{sample['image']}",
  "cluster": {sample['cluster']},
  "region": "{sample['region']}",
  "predicted_label": "<0-9 or unknown>",
  "confidence": 0.0,
  "decision_basis": {{
    "top_similar_class": "<digit or none>",
    "similarity_score": 0.0,
    "distance_to_center": {sample['distance_to_center']},
    "cluster_consistency": "high|medium|low"
  }},
  "explanation": "<short one-line reasoning>"
}}
""".strip()


# =========================
#  JSON VALIDATOR
# =========================

def parse_json_response(raw_text):
    try:
        start = raw_text.index("{")
        end = raw_text.rindex("}") + 1
        return json.loads(raw_text[start:end])
    except Exception:
        return None


# =========================
#  BATCH RUNNER
# =========================

def run_annotation_batch(samples: List[dict]):

    outputs = []

    for sample in tqdm(samples, desc="Annotating samples"):

        prompt = build_sample_prompt(sample)

        for attempt in range(3):

            raw = call_llm(prompt)
            result = parse_json_response(raw)

            if result is not None:
                outputs.append(result)
                break

            print("\n⚠️ Invalid JSON — retrying...")
            time.sleep(0.5)

        # if still invalid after retries, skip sample safely
        else:
            print(f"\n❌ Skipped sample due to repeated JSON failure: {sample['image']}")

        time.sleep(0.25)

    return outputs


# =========================
#  MAIN
# =========================

if __name__ == "__main__":

    print("🔹 Loading batch samples...")

    with open(BATCH_INPUT, "r") as f:
        samples = json.load(f)

    os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)

    print("🧠 Running LLM annotation on representative samples...")

    outputs = run_annotation_batch(samples)

    with open(OUT_PATH, "w") as f:
        json.dump(outputs, f, indent=2)

    print(f"\n✅ Saved {len(outputs)} annotated results to:")
    print(OUT_PATH)
