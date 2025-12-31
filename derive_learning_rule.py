import os
import json
import numpy as np


ANNOT_PATH = "data/final/llm_annotations/annotated_merged.json"

OUT_RULE = "data/final/learning/learning_equation.json"
OUT_SUMMARY = "data/final/learning/labeling_policy_summary.txt"


def load_annotations():
    with open(ANNOT_PATH, "r") as f:
        return json.load(f)


def extract_core_samples(records):
    core = []

    for r in records:
        if r["region"] != "core":
            continue
        if r["predicted_label"] == "unknown":
            continue

        sims = r["decision_basis"].get("similarity_score", None)
        dist = r["decision_basis"]["distance_to_center"]

        core.append({
            "label": r["predicted_label"],
            "similarity": sims,
            "distance": dist,
            "confidence": r["confidence"]
        })

    return core


def compute_thresholds(core):

    sims = np.array([c["similarity"] for c in core if c["similarity"] is not None])
    dists = np.array([c["distance"] for c in core])

    confs = np.array([c["confidence"] for c in core])

    thresholds = {
        "similarity_mean": float(sims.mean()) if len(sims) else None,
        "similarity_min_safe": float(np.percentile(sims, 10)) if len(sims) else None,
        "similarity_max": float(sims.max()) if len(sims) else None,

        "distance_mean": float(dists.mean()),
        "distance_max_safe": float(np.percentile(dists, 90)),
        "distance_max": float(dists.max()),

        "confidence_mean": float(confs.mean()),
        "confidence_min_safe": float(np.percentile(confs, 10)),
        "confidence_max": float(confs.max()),
    }

    return thresholds


def build_decision_rule(thr):

    rule = {
        "policy": "core-only conservative auto-labeling",

        "label_condition": {
            "region": "core",
            "similarity >= ": thr["similarity_min_safe"],
            "distance <= ": thr["distance_max_safe"],
            "confidence >= ": thr["confidence_min_safe"]
        },

        "decision": {
            "IF_pass": "assign label",
            "ELSE": "abstain"
        }
    }

    return rule


def write_summary(thr, n_core):

    text = []
    text.append("AUTO-LABEL LEARNING POLICY (Derived from LLM behavior)\n")
    text.append("----------------------------------------------------\n")
    text.append(f"Total core samples used: {n_core}\n\n")

    text.append("Similarity thresholds\n")
    text.append(f" • mean similarity     = {thr['similarity_mean']}\n")
    text.append(f" • min safe similarity = {thr['similarity_min_safe']}\n")
    text.append(f" • max similarity      = {thr['similarity_max']}\n\n")

    text.append("Distance thresholds\n")
    text.append(f" • mean distance       = {thr['distance_mean']}\n")
    text.append(f" • 90% safe distance   = {thr['distance_max_safe']}\n")
    text.append(f" • max distance        = {thr['distance_max']}\n\n")

    text.append("Confidence thresholds\n")
    text.append(f" • mean confidence     = {thr['confidence_mean']}\n")
    text.append(f" • min safe confidence = {thr['confidence_min_safe']}\n")
    text.append(f" • max confidence      = {thr['confidence_max']}\n\n")

    text.append("FINAL DECISION RULE\n")
    text.append("--------------------------------\n")
    text.append(
        "IF region == core\n"
        " AND similarity >= min_safe_similarity\n"
        " AND distance <= max_safe_distance\n"
        " AND confidence >= min_safe_confidence\n"
        " → AUTO-LABEL\n\n"
        "ELSE → ABSTAIN\n"
    )

    return "\n".join(text)


if __name__ == "__main__":

    print("🔹 Loading merged annotations...")
    records = load_annotations()

    print("🔹 Extracting core-region labeled samples...")
    core = extract_core_samples(records)

    print(f"   Core usable samples: {len(core)}")

    if len(core) == 0:
        raise RuntimeError("No valid core samples found — cannot derive rule.")

    print("🔹 Computing thresholds...")
    thr = compute_thresholds(core)

    rule = build_decision_rule(thr)

    os.makedirs(os.path.dirname(OUT_RULE), exist_ok=True)

    with open(OUT_RULE, "w") as f:
        json.dump(rule, f, indent=2)

    summary = write_summary(thr, len(core))

    with open(OUT_SUMMARY, "w", encoding="utf-8") as f:
        f.write(summary)


    print("\n✅ Learning rule created")
    print("📄 learning_equation.json")
    print("📄 labeling_policy_summary.txt")
