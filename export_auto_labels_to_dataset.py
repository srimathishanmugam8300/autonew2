import os
import json
import shutil

AUTO_LABEL_FILE = "data/final/auto_labels/auto_labeled.json"

UNLABELED_IMG_DIR = r"D:\my_projects\autonew\data\raw\unlabeled"   # <-- change if needed

OUT_DATASET_DIR = "data/final/train_ready"


def load_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def ensure_dir(path):
    os.makedirs(path, exist_ok=True)


if __name__ == "__main__":

    print("🔹 Loading auto labels...")
    auto_labels = load_json(AUTO_LABEL_FILE)

    print(f"✔ Found {len(auto_labels)} confident labeled samples")

    ensure_dir(OUT_DATASET_DIR)

    exported = 0
    missing = 0

    for row in auto_labels:

        image_name = row["image"]
        label = str(row["top_class"])   # class name (0–9)

        src_path = os.path.join(UNLABELED_IMG_DIR, image_name)

        if not os.path.exists(src_path):
            missing += 1
            continue

        label_dir = os.path.join(OUT_DATASET_DIR, label)
        ensure_dir(label_dir)

        dst_path = os.path.join(label_dir, image_name)

        shutil.copy2(src_path, dst_path)
        exported += 1

    print("\n🎯 Export complete")
    print(f"✔ Images copied to dataset : {exported}")
    print(f"⚠ Missing files (skipped)  : {missing}")

    print(f"\nDataset created at:\n{OUT_DATASET_DIR}")
