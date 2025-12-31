import os
import json
import numpy as np
from tqdm import tqdm


EMB_PATH = r"D:\my_projects\autonew\data\intermediate\embeddings\unlabeled_embeddings.npy"
INDEX_PATH = r"D:\my_projects\autonew\data\intermediate\embeddings\unlabeled_index.json"

LABELS_PATH = r"D:\my_projects\autonew\data\intermediate\clusters\kmeans_labels.npy"
CENTROIDS_PATH = r"D:\my_projects\autonew\data\intermediate\clusters\kmeans_centroids.npy"

OUT_PATH = "data/intermediate/clusters/cluster_assignments.json"


def load_data():
    embeddings = np.load(EMB_PATH)
    labels = np.load(LABELS_PATH)
    centroids = np.load(CENTROIDS_PATH)

    with open(INDEX_PATH, "r") as f:
        index = json.load(f)

    return embeddings, labels, centroids, index


def compute_distances(embeddings, labels, centroids):
    distances = np.zeros(len(embeddings))

    for i in range(len(embeddings)):
            c = labels[i]
            distances[i] = np.linalg.norm(
                embeddings[i] - centroids[c]
            )

    return distances


def assign_regions(distances, labels):
    """
    Region assignment per cluster using percentiles:

      core      → below 40th percentile
      mid       → 40–80 percentile
      boundary  → above 80th percentile
    """

    regions = ["mid"] * len(distances)

    for c in np.unique(labels):
        cluster_idxs = np.where(labels == c)[0]
        cluster_dists = distances[cluster_idxs]

        p40 = np.percentile(cluster_dists, 40)
        p80 = np.percentile(cluster_dists, 80)

        for idx in cluster_idxs:
            d = distances[idx]

            if d <= p40:
                regions[idx] = "core"
            elif d >= p80:
                regions[idx] = "boundary"
            else:
                regions[idx] = "mid"

    return regions


def build_assignment_table(index_map, labels, distances, regions):
    """
    Convert row index → filename mapping back to readable format
    """

    reverse_map = {v: k for k, v in index_map.items()}

    table = []

    for i in range(len(labels)):
        table.append({
            "image": reverse_map[i],
            "cluster": int(labels[i]),
            "distance_to_center": float(distances[i]),
            "region": regions[i]
        })

    return table


if __name__ == "__main__":

    print("🔹 Loading data...")
    embeddings, labels, centroids, index_map = load_data()

    print("🔹 Computing distances to cluster centroids...")
    distances = compute_distances(embeddings, labels, centroids)

    print("🔹 Assigning region categories (core / mid / boundary)...")
    regions = assign_regions(distances, labels)

    print("🔹 Building assignment table...")
    table = build_assignment_table(index_map, labels, distances, regions)

    os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)

    with open(OUT_PATH, "w") as f:
        json.dump(table, f, indent=2)

    print(f"\n✅ Saved {len(table)} assignments to:")
    print(OUT_PATH)
