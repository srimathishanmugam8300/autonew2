import os
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms, models


TRAIN_DIR = "data/final/train_set"
VAL_DIR = "data/final/val_set"
MODEL_OUT =r"D:\my_projects\autonew\models\sign_classifier.pth"



BATCH_SIZE = 32
EPOCHS = 10
LR = 1e-4
NUM_CLASSES = 10


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


train_tfms = transforms.Compose([
    transforms.Resize((224,224)),
    transforms.RandomRotation(10),
    transforms.RandomHorizontalFlip(),
    transforms.ToTensor(),
])

val_tfms = transforms.Compose([
    transforms.Resize((224,224)),
    transforms.ToTensor(),
])


train_ds = datasets.ImageFolder(TRAIN_DIR, transform=train_tfms)
val_ds = datasets.ImageFolder(VAL_DIR, transform=val_tfms)

train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True)
val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False)


model = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
model.fc = nn.Linear(model.fc.in_features, NUM_CLASSES)
model = model.to(device)


criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=LR)


def evaluate():
    model.eval()
    correct = 0
    total = 0

    with torch.no_grad():
        for x,y in val_loader:
            x,y = x.to(device), y.to(device)
            logits = model(x)
            preds = logits.argmax(1)
            correct += (preds == y).sum().item()
            total += y.size(0)

    return correct / total if total > 0 else 0


for epoch in range(EPOCHS):
    model.train()

    for x,y in train_loader:
        x,y = x.to(device), y.to(device)

        logits = model(x)
        loss = criterion(logits, y)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

    acc = evaluate()
    print(f"Epoch {epoch+1}/{EPOCHS}  |  val acc = {acc:.4f}")

os.makedirs(os.path.dirname(MODEL_OUT), exist_ok=True)

torch.save(model.state_dict(), MODEL_OUT)
print(f"\n✅ Model saved to {MODEL_OUT}")
