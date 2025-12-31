import os
import json
import numpy as np


ASSIGN_PATH = "data/intermediate/clusters/cluster_assignments.json"
EMB_PATH = "data/intermediate/embeddings/unlabeled_embeddings.npy"
INDEX_PATH = "data/intermediate/embeddings/unlabeled_index.json"

PROTO_PATH = "data/intermediate/prototypes/class_prototypes.npy"
PROTO_LABELS = "data/intermediate/prototypes/prototype_labels.json"

RULE_PATH = "data/final/learning/learning_equation.json"

OUT_AUTO = "data/final/auto_labels/auto_labeled.json"
OUT_ABSTAIN = "data/final/auto_labels/abstain_pool.json"


def cosine_sim(a, b):
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))


def load_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def load_data():
    embeddings = np.load(EMB_PATH)

    index_map = load_json(INDEX_PATH)
    assignments = load_json(ASSIGN_PATH)

    prototypes = np.load(PROTO_PATH)
    proto_labels = load_json(PROTO_LABELS)

    rule = load_json(RULE_PATH)

    return embeddings, index_map, assignments, prototypes, proto_labels, rule


def apply_rule_to_sample(sample, emb, prototypes, proto_labels, rule):

    region = sample["region"]
    dist = sample["distance_to_center"]

    # compute similarity to all class prototypes
    sims = {}
    for i, proto in enumerate(prototypes):
        sims[str(proto_labels[i])] = cosine_sim(emb, proto)

    top_class = max(sims, key=sims.get)
    top_sim = sims[top_class]

    cond = rule["label_condition"]

    # Support both symbolic & semantic key names
    similarity_thr = (
        cond.get("similarity >= ")
        or cond.get("similarity_min_safe")
    )

    distance_thr = (
        cond.get("distance <= ")
        or cond.get("distance_max_safe")
    )

    confidence_thr = (
        cond.get("confidence >= ")
        or cond.get("confidence_min_safe")
    )

    # conservative core-only policy
    if (
        region == cond.get("region", "core")
        and (similarity_thr is None or top_sim >= similarity_thr)
        and (distance_thr is None or dist <= distance_thr)
    ):
        decision = "label"
    else:
        decision = "abstain"


    return {
        "image": sample["image"],
        "cluster": sample["cluster"],
        "region": region,
        "distance_to_center": dist,
        "similarity_scores": sims,
        "top_class": top_class,
        "top_similarity": top_sim,
        "decision": decision
    }


if __name__ == "__main__":

    print("🔹 Loading data...")
    emb, index_map, assigns, protos, proto_labels, rule = load_data()

    auto_labels = []
    abstain = []

    print("🔹 Applying learning rule to all unlabeled samples...")

    for row in assigns:

        img = row["image"]
        row_idx = index_map[img]
        e = emb[row_idx]

        result = apply_rule_to_sample(
            row, e, protos, proto_labels, rule
        )

        if result["decision"] == "label":
            auto_labels.append(result)
        else:
            abstain.append(result)

    os.makedirs(os.path.dirname(OUT_AUTO), exist_ok=True)

    with open(OUT_AUTO, "w", encoding="utf-8") as f:
        json.dump(auto_labels, f, indent=2, ensure_ascii=False)

    with open(OUT_ABSTAIN, "w", encoding="utf-8") as f:
        json.dump(abstain, f, indent=2, ensure_ascii=False)

    print("\n✅ Auto-labeling complete")
    print(f"✔ Confident labels : {len(auto_labels)}")
    print(f"⚠ Abstain samples  : {len(abstain)}")
    print(f"\nSaved:\n - {OUT_AUTO}\n - {OUT_ABSTAIN}")
