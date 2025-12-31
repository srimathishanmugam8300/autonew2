import os
import shutil
import random

SRC_DIR = "data/final/train_ready"
OUT_TRAIN = "data/final/train_set"
OUT_VAL = "data/final/val_set"

VAL_RATIO = 0.15   # 15% for validation


def ensure_dir(path):
    os.makedirs(path, exist_ok=True)


if __name__ == "__main__":

    random.seed(42)

    ensure_dir(OUT_TRAIN)
    ensure_dir(OUT_VAL)

    for label in os.listdir(SRC_DIR):
        class_dir = os.path.join(SRC_DIR, label)

        if not os.path.isdir(class_dir):
            continue

        imgs = os.listdir(class_dir)
        random.shuffle(imgs)

        split_idx = int(len(imgs) * (1 - VAL_RATIO))

        train_imgs = imgs[:split_idx]
        val_imgs = imgs[split_idx:]

        print(f"\nLabel {label}: train={len(train_imgs)} | val={len(val_imgs)}")

        train_out = os.path.join(OUT_TRAIN, label)
        val_out = os.path.join(OUT_VAL, label)

        ensure_dir(train_out)
        ensure_dir(val_out)

        for img in train_imgs:
            shutil.copy2(os.path.join(class_dir, img),
                         os.path.join(train_out, img))

        for img in val_imgs:
            shutil.copy2(os.path.join(class_dir, img),
                         os.path.join(val_out, img))

    print("\n✅ Train/Val split complete")
