import os
import json
from collections import defaultdict


ASSIGN_PATH = "data/intermediate/clusters/cluster_assignments.json"
OUT_PATH = "data/intermediate/sampling/representative_samples.json"


# how many samples to pick per region per cluster
CORE_SAMPLES = 2
MID_SAMPLES = 2
BOUNDARY_SAMPLES = 2


def load_assignments():
    with open(ASSIGN_PATH, "r") as f:
        return json.load(f)


def group_by_cluster(assignments):
    clusters = defaultdict(list)

    for row in assignments:
        clusters[row["cluster"]].append(row)

    return clusters


def select_top_by_distance(rows, region, k):
    """Sort by distance differently based on region meaning"""

    if region == "core":
        # choose closest to centroid
        rows = sorted(rows, key=lambda r: r["distance_to_center"])
    elif region == "boundary":
        # choose farthest from centroid
        rows = sorted(rows, key=lambda r: r["distance_to_center"], reverse=True)
    else:
        # mid — choose middle range
        rows = sorted(rows, key=lambda r: r["distance_to_center"])

    return rows[:k]


def build_representative_table(clusters):
    selected = []

    for c, rows in clusters.items():
        core = [r for r in rows if r["region"] == "core"]
        mid = [r for r in rows if r["region"] == "mid"]
        boundary = [r for r in rows if r["region"] == "boundary"]

        reps = []

        reps.extend(select_top_by_distance(core, "core", CORE_SAMPLES))
        reps.extend(select_top_by_distance(mid, "mid", MID_SAMPLES))
        reps.extend(select_top_by_distance(boundary, "boundary", BOUNDARY_SAMPLES))

        for r in reps:
            selected.append({
                "image": r["image"],
                "cluster": c,
                "region": r["region"],
                "distance_to_center": r["distance_to_center"]
            })

    return selected


if __name__ == "__main__":

    print("🔹 Loading cluster assignments...")
    assignments = load_assignments()

    print("🔹 Grouping samples by cluster...")
    clusters = group_by_cluster(assignments)

    print("🔹 Selecting representative samples...")
    reps = build_representative_table(clusters)

    os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)

    with open(OUT_PATH, "w") as f:
        json.dump(reps, f, indent=2)

    print(f"\n✅ Saved {len(reps)} representative samples to:")
    print(OUT_PATH)
