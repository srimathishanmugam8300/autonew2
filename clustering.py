import os
import json
import numpy as np
from sklearn.cluster import KMeans
from tqdm import tqdm


UNLABELED_EMB_PATH = "data/intermediate/embeddings/unlabeled_embeddings.npy"
UNLABELED_INDEX_PATH = "data/intermediate/embeddings/unlabeled_index.json"
OUT_DIR = "data/intermediate/clusters"

def load_unlabeled_embeddings():
    print("🔹 Loading unlabeled embeddings...")
    embeddings = np.load(UNLABELED_EMB_PATH)
    
    with open(UNLABELED_INDEX_PATH, "r") as f:
        index = json.load(f)

    print(f"Loaded embeddings: {embeddings.shape}")
    print(f"Loaded index entries: {len(index)}")

    return embeddings, index


def run_kmeans(embeddings, k=10):
    """
    Returns:
      labels  -> cluster id per sample
      centers -> centroid vectors
    """

    print(f"🔹 Running KMeans clustering (k = {k})...")

    kmeans = KMeans(
        n_clusters=k,
        random_state=42,
        n_init=10
    )

    labels = kmeans.fit_predict(embeddings)
    centers = kmeans.cluster_centers_

    print("✅ KMeans complete")
    return labels, centers


def compute_cluster_stats(labels, centers, embeddings):
    stats = {}

    for c in range(len(centers)):
        cluster_points = embeddings[labels == c]

        stats[str(c)] = {
            "count": len(cluster_points),
            "mean_distance_to_center": float(
                np.mean(np.linalg.norm(cluster_points - centers[c], axis=1))
            ),
            "max_distance_to_center": float(
                np.max(np.linalg.norm(cluster_points - centers[c], axis=1))
            )
        }

    return stats


def save_outputs(labels, centers, stats):
    os.makedirs(OUT_DIR, exist_ok=True)

    np.save(os.path.join(OUT_DIR, "kmeans_labels.npy"), labels)
    np.save(os.path.join(OUT_DIR, "kmeans_centroids.npy"), centers)

    with open(os.path.join(OUT_DIR, "cluster_stats.json"), "w") as f:
        json.dump(stats, f, indent=2)

    print("💾 Saved:")
    print(" - kmeans_labels.npy")
    print(" - kmeans_centroids.npy")
    print(" - cluster_stats.json")


if __name__ == "__main__":
    embeddings, index = load_unlabeled_embeddings()

    labels, centers = run_kmeans(embeddings, k=10)

    stats = compute_cluster_stats(
        labels=labels,
        centers=centers,
        embeddings=embeddings
    )

    save_outputs(labels, centers, stats)

    print("\n🎯 Clustering step completed")
