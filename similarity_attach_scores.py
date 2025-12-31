import os
import json
import numpy as np
from numpy.linalg import norm


EMB_PATH = "data/intermediate/embeddings/unlabeled_embeddings.npy"
INDEX_PATH = "data/intermediate/embeddings/unlabeled_index.json"

PROTO_PATH = "data/intermediate/prototypes/class_prototypes.npy"
PROTO_LABELS = "data/intermediate/prototypes/prototype_labels.json"

REPS_PATH = "data/intermediate/sampling/representative_samples.json"

OUT_PATH = "data/intermediate/sampling/llm_annotation_batch.json"


def cosine_sim(a, b):
    return float(np.dot(a, b) / (norm(a) * norm(b)))


def load_data():
    embeddings = np.load(EMB_PATH)

    with open(INDEX_PATH, "r") as f:
        index_map = json.load(f)

    prototypes = np.load(PROTO_PATH)

    with open(PROTO_LABELS, "r") as f:
        proto_labels = json.load(f)

    with open(REPS_PATH, "r") as f:
        reps = json.load(f)

    return embeddings, index_map, prototypes, proto_labels, reps


def attach_similarities(embeddings, index_map, prototypes, proto_labels, reps):

    enriched = []

    for r in reps:
        row_idx = index_map[r["image"]]
        emb = embeddings[row_idx]

        sims = {}

        for i, proto in enumerate(prototypes):
            sims[proto_labels[i]] = cosine_sim(emb, proto)

        r["similarity"] = sims
        enriched.append(r)

    return enriched


if __name__ == "__main__":

    print("🔹 Loading data...")
    emb, index_map, protos, proto_labels, reps = load_data()

    print("🔹 Computing prototype similarities...")
    enriched = attach_similarities(emb, index_map, protos, proto_labels, reps)

    os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)

    with open(OUT_PATH, "w") as f:
        json.dump(enriched, f, indent=2)

    print("\n✅ Saved enriched LLM batch to:")
    print(OUT_PATH)
    print(f"Total samples: {len(enriched)}")
