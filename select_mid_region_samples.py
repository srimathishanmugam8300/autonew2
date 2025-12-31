import os
import json
import numpy as np
from collections import defaultdict


ASSIGN_PATH = "data/intermediate/clusters/cluster_assignments.json"
ANNOT_PATH = "data/final/llm_annotations/annotated_batch.json"

OUT_PATH = "data/intermediate/sampling/second_pass_candidates.json"


# how many mid-samples per cluster to request
MID_SAMPLES_PER_CLUSTER = 2


def load_json(path):
    with open(path, "r") as f:
        return json.load(f)


def find_reliable_clusters(annotations):
    """
    A cluster is considered reliable if:
    - it has at least one labeled core sample
    - mean confidence of core > ~0.5
    """

    clusters = defaultdict(list)

    for r in annotations:
        clusters[r["cluster"]].append(r)

    reliable = []

    for cid, rows in clusters.items():

        core = [r for r in rows if r["region"] == "core"]
        if not core:
            continue

        core_conf = np.array([r["confidence"] for r in core])

        mean_conf = float(core_conf.mean())

        # require moderately confident core samples
        if mean_conf >= 0.5:
            reliable.append(int(cid))

    return reliable


def load_mid_region(assignments):
    """
    Group mid-region samples by cluster
    """

    mids = defaultdict(list)

    for r in assignments:
        if r["region"] == "mid":
            mids[r["cluster"]].append(r)

    # sort by distance ascending
    for cid in mids:
        mids[cid] = sorted(
            mids[cid],
            key=lambda x: x["distance_to_center"]
        )

    return mids


def select_mid_samples(mid_groups, reliable_clusters):

    selected = []

    for cid in reliable_clusters:

        if cid not in mid_groups:
            continue

        rows = mid_groups[cid]

        picks = rows[:MID_SAMPLES_PER_CLUSTER]

        for r in picks:
            selected.append({
                "image": r["image"],
                "cluster": cid,
                "region": "mid",
                "distance_to_center": r["distance_to_center"]
            })

    return selected


if __name__ == "__main__":

    print("🔹 Loading inputs...")

    assignments = load_json(ASSIGN_PATH)
    annotations = load_json(ANNOT_PATH)

    print("🔹 Finding reliable clusters based on core confidence...")
    reliable = find_reliable_clusters(annotations)

    print(f"   ✅ Reliable clusters selected: {reliable}")

    print("🔹 Collecting mid-region candidates...")
    mid_groups = load_mid_region(assignments)

    print("🔹 Selecting samples...")
    selected = select_mid_samples(mid_groups, reliable)

    os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)

    with open(OUT_PATH, "w") as f:
        json.dump(selected, f, indent=2)

    print(f"\n✅ Saved {len(selected)} second-pass samples to:")
    print(OUT_PATH)
