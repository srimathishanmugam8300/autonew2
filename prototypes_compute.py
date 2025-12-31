import os
import json
import numpy as np


SEED_EMB_PATH = "data/intermediate/embeddings/seed_embeddings.npy"
SEED_INDEX_PATH = "data/intermediate/embeddings/seed_index.json"

OUT_PROTOS = "data/intermediate/prototypes/class_prototypes.npy"
OUT_LABELS = "data/intermediate/prototypes/prototype_labels.json"


def load_seed_data():
    embeddings = np.load(SEED_EMB_PATH)

    with open(SEED_INDEX_PATH, "r") as f:
        index_map = json.load(f)

    return embeddings, index_map


def group_by_label(index_map):
    groups = {}

    for key, idx in index_map.items():
        label = key.split("/")[0]   # folder name = class label

        if label not in groups:
            groups[label] = []

        groups[label].append(idx)

    return groups


def compute_prototypes(embeddings, groups):
    protos = []
    labels = []

    for label, idxs in sorted(groups.items(), key=lambda x: int(x[0])):
        class_vecs = embeddings[idxs]
        proto = class_vecs.mean(axis=0)

        protos.append(proto)
        labels.append(label)

        print(f"Prototype computed for class {label} ({len(idxs)} samples)")

    return np.vstack(protos), labels


if __name__ == "__main__":

    print("🔹 Loading seed embeddings...")
    emb, index_map = load_seed_data()

    print("🔹 Grouping seed embeddings by label...")
    groups = group_by_label(index_map)

    print("🔹 Computing class prototypes...")
    protos, labels = compute_prototypes(emb, groups)

    os.makedirs(os.path.dirname(OUT_PROTOS), exist_ok=True)

    np.save(OUT_PROTOS, protos)

    with open(OUT_LABELS, "w") as f:
        json.dump(labels, f, indent=2)

    print("\n✅ Saved:")
    print(" -", OUT_PROTOS)
    print(" -", OUT_LABELS)
