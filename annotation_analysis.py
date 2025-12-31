import os
import json
import numpy as np
from collections import defaultdict, Counter


ANNOTATIONS_PATH = "data/final/llm_annotations/annotated_batch.json"
OUT_SUMMARY = "data/final/llm_annotations/learning_signals_summary.json"


def load_annotations():
    with open(ANNOTATIONS_PATH, "r") as f:
        return json.load(f)


def extract_similarity(record):
    """
    Extracts similarity score for the class the LLM predicted
    (or best similarity when unknown)
    """

    sims = record.get("similarity", None)

    # Some prompts may not echo similarity; skip gracefully
    if sims is None:
        return None

    # If unknown → pick highest similarity anyway
    if record["predicted_label"] == "unknown":
        return float(max(sims.values()))

    # Otherwise take similarity for predicted class
    lbl = str(record["predicted_label"])
    return float(sims.get(lbl, max(sims.values())))


def analyze_by_region(records):

    stats = defaultdict(list)

    for r in records:
        region = r["region"]
        stats[region].append(r["confidence"])

    region_summary = {}

    for region, values in stats.items():
        arr = np.array(values)

        region_summary[region] = {
            "count": len(values),
            "mean_confidence": float(arr.mean()),
            "min_confidence": float(arr.min()),
            "max_confidence": float(arr.max()),
        }

    return region_summary


def analyze_unknown_rate(records):

    counts = Counter([r["predicted_label"] for r in records])

    total = len(records)
    unknown = counts.get("unknown", 0)

    return {
        "total_samples": total,
        "unknown_count": unknown,
        "unknown_rate": round(unknown / total, 4)
    }


def analyze_similarity_correlation(records):

    sims = []
    conf = []

    for r in records:
        s = extract_similarity(r)
        c = r["confidence"]

        if s is None:
            continue

        sims.append(s)
        conf.append(c)

    sims = np.array(sims)
    conf = np.array(conf)

    if len(sims) == 0:
            return None

    corr = float(np.corrcoef(sims, conf)[0, 1])

    return {
        "num_samples": len(sims),
        "similarity_mean": float(sims.mean()),
        "confidence_mean": float(conf.mean()),
        "similarity_confidence_correlation": corr
    }


def analyze_cluster_behavior(records):

    clusters = defaultdict(list)

    for r in records:
        clusters[r["cluster"]].append(r)

    cluster_summary = {}

    for cid, rows in clusters.items():
        confs = np.array([r["confidence"] for r in rows])

        unknowns = sum(1 for r in rows if r["predicted_label"] == "unknown")

        cluster_summary[cid] = {
            "samples": len(rows),
            "mean_confidence": float(confs.mean()),
            "min_confidence": float(confs.min()),
            "max_confidence": float(confs.max()),
            "unknown_rate": round(unknowns / len(rows), 4)
        }

    return cluster_summary


if __name__ == "__main__":

    print("🔹 Loading annotated results...")
    records = load_annotations()

    print("🔹 Analyzing region confidence...")
    region_stats = analyze_by_region(records)

    print("🔹 Computing unknown / abstain rates...")
    abstain_stats = analyze_unknown_rate(records)

    print("🔹 Evaluating similarity–confidence relationship...")
    sim_corr = analyze_similarity_correlation(records)

    print("🔹 Assessing cluster-level reliability...")
    cluster_stats = analyze_cluster_behavior(records)

    summary = {
        "region_confidence_stats": region_stats,
        "unknown_label_stats": abstain_stats,
        "similarity_confidence_analysis": sim_corr,
        "cluster_reliability_stats": cluster_stats
    }

    os.makedirs(os.path.dirname(OUT_SUMMARY), exist_ok=True)

    with open(OUT_SUMMARY, "w") as f:
        json.dump(summary, f, indent=2)

    print(f"\n✅ Saved learning-signal summary to:")
    print(OUT_SUMMARY)
