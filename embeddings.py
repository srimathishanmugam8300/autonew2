import os
import json
import torch
import numpy as np
from PIL import Image
from tqdm import tqdm
import clip

# ---------------- CONFIG ---------------- #

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
MODEL_NAME = "ViT-B/32"

# --------------------------------------- #

def load_clip_model():
    model, preprocess = clip.load(MODEL_NAME, device=DEVICE)
    model.eval()
    return model, preprocess


def extract_embedding(image_path, model, preprocess):
    image = Image.open(image_path).convert("RGB")
    image = preprocess(image).unsqueeze(0).to(DEVICE)

    with torch.no_grad():
        embedding = model.encode_image(image)
        embedding = embedding / embedding.norm(dim=-1, keepdim=True)

    return embedding.cpu().numpy().squeeze()


def embed_seed_images(seed_root):
    model, preprocess = load_clip_model()

    embeddings = []
    index_map = {}
    label_map = {}

    idx = 0

    for label in sorted(os.listdir(seed_root)):
        label_path = os.path.join(seed_root, label)

        if not os.path.isdir(label_path):
            continue

        for img_name in tqdm(os.listdir(label_path), desc=f"Seed label {label}"):
            img_path = os.path.join(label_path, img_name)

            if not img_name.lower().endswith((".jpg", ".png", ".jpeg")):
                continue

            emb = extract_embedding(img_path, model, preprocess)
            embeddings.append(emb)

            key = f"{label}/{img_name}"
            index_map[key] = idx
            label_map[key] = label
            idx += 1

    return np.vstack(embeddings), index_map, label_map


def embed_unlabeled_images(unlabeled_root):
    model, preprocess = load_clip_model()

    embeddings = []
    index_map = {}

    for idx, img_name in enumerate(tqdm(os.listdir(unlabeled_root), desc="Unlabeled")):
        img_path = os.path.join(unlabeled_root, img_name)

        if not img_name.lower().endswith((".jpg", ".png", ".jpeg")):
            continue

        emb = extract_embedding(img_path, model, preprocess)
        embeddings.append(emb)
        index_map[img_name] = idx

    return np.vstack(embeddings), index_map


def save_outputs(out_dir, **objects):
    os.makedirs(out_dir, exist_ok=True)

    for name, obj in objects.items():
        path = os.path.join(out_dir, name)

        if name.endswith(".npy"):
            np.save(path, obj)
        else:
            with open(path, "w") as f:
                json.dump(obj, f, indent=2)


# ---------------- ENTRY POINT ---------------- #

if __name__ == "__main__":
    seed_root = r"D:\my_projects\autonew\data\raw\labeled"
    unlabeled_root = r"D:\my_projects\autonew\data\raw\unlabeled"
    out_dir = r"D:\my_projects\autonew\data\intermediate\embeddings"

    print("🔹 Embedding seed images...")
    seed_emb, seed_index, seed_labels = embed_seed_images(seed_root)

    print("🔹 Embedding unlabeled images...")
    unlabeled_emb, unlabeled_index = embed_unlabeled_images(unlabeled_root)

    save_outputs(
        out_dir,
        seed_embeddings="seed_embeddings.npy",
        unlabeled_embeddings="unlabeled_embeddings.npy",
        seed_index="seed_index.json",
        unlabeled_index="unlabeled_index.json",
        seed_labels="seed_labels.json"
    )

    np.save(os.path.join(out_dir, "seed_embeddings.npy"), seed_emb)
    np.save(os.path.join(out_dir, "unlabeled_embeddings.npy"), unlabeled_emb)

    print("✅ Embedding extraction completed")
