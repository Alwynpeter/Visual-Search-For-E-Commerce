import os
import csv
import json
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader, Subset
from torchvision import models, transforms
from PIL import Image
from sklearn.metrics import confusion_matrix, classification_report, accuracy_score
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
from collections import Counter

# Configs
CSV_PATH = r"archive (1)\fashion-dataset\styles.csv"
DATA_DIR = r"New Dataset Resized 256"
MODEL_SAVE_PATH = "teacher_resnet50_myntra.pth"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
BATCH_SIZE = 32

class MyntraLabeledDataset(Dataset):
    def __init__(self, csv_file, img_dir, transform=None):
        self.img_dir = img_dir
        self.transform = transform
        self.mapping = {}
        self.data = []

        with open(csv_file, 'r', encoding='utf-8', errors='replace') as f:
            reader = csv.DictReader(f)
            for row in reader:
                try:
                    article = row['articleType']
                    img_id = row['id']
                    if article not in self.mapping:
                        self.mapping[article] = len(self.mapping)
                    img_path = os.path.join(img_dir, img_id + ".jpg")
                    if os.path.exists(img_path):
                        self.data.append((img_path, self.mapping[article], article))
                except Exception:
                    pass
        self.num_classes = len(self.mapping)
        self.reverse_mapping = {v: k for k, v in self.mapping.items()}

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        img_path, label, _ = self.data[idx]
        image = Image.open(img_path).convert('RGB')
        if self.transform:
            image = self.transform(image)
        return image, label

print("Initializing Clean Top-10 Evaluation...")
transform = transforms.Compose([
    transforms.Resize((256, 256)),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

dataset = MyntraLabeledDataset(CSV_PATH, DATA_DIR, transform=transform)

# 1. Find the top 10 most common categories
all_labels_in_dataset = [label for _, label, _ in dataset.data]
top_10_classes = [label for label, count in Counter(all_labels_in_dataset).most_common(10)]
top_10_names = [dataset.reverse_mapping[idx] for idx in top_10_classes]
print(f"Filtering dataset to Top 10 Categories: {', '.join(top_10_names)}")

# 2. Filter dataset subset to only include those top 10 categories
top_10_indices = [i for i, (_, label, _) in enumerate(dataset.data) if label in top_10_classes]

# We will test on 1500 items from the top 10 categories for speed
subset_size = min(1500, len(top_10_indices))
eval_dataset = Subset(dataset, top_10_indices[:subset_size])
dataloader = DataLoader(eval_dataset, batch_size=BATCH_SIZE, shuffle=False)

model = models.resnet50(weights=None)
num_ftrs = model.fc.in_features
model.fc = nn.Linear(num_ftrs, dataset.num_classes)

if os.path.exists(MODEL_SAVE_PATH):
    print(f"Loading weights from {MODEL_SAVE_PATH}...")
    model.load_state_dict(torch.load(MODEL_SAVE_PATH, map_location=DEVICE))
else:
    print("Model weights not found. You need to train Phase 1 first!")
    exit()

model = model.to(DEVICE)
model.eval()

all_preds = []
all_labels = []

print("Running inference...")
with torch.no_grad():
    for i, (images, labels) in enumerate(dataloader):
        images, labels = images.to(DEVICE), labels.to(DEVICE)
        outputs = model(images)
        _, predicted = torch.max(outputs, 1)
        all_preds.extend(predicted.cpu().numpy())
        all_labels.extend(labels.cpu().numpy())
        if (i+1) % 10 == 0:
            print(f"Processed {(i+1)*BATCH_SIZE}/{subset_size} images...")

print("Generating Clean Top 10 Confusion Matrix...")
# This automatically creates a 10x10 matrix and drops predictions that fell outside the top 10
cm = confusion_matrix(all_labels, all_preds, labels=top_10_classes)

plt.figure(figsize=(12, 10))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', cbar=True, xticklabels=top_10_names, yticklabels=top_10_names)
plt.xlabel('Predicted Product Category', fontsize=12)
plt.ylabel('True Product Category', fontsize=12)
plt.title('Top 10 Clothing Categories - Evaluation Matrix', fontsize=16)
plt.xticks(rotation=45, ha='right', fontsize=10)
plt.yticks(rotation=0, fontsize=10)
plt.tight_layout()
plt.savefig('confusion_matrix_top10.png', dpi=300)
plt.close()
print("Saved clean matrix to confusion_matrix_top10.png!")

print("\n--- Detailed Classification Metrics ---")
subset_acc = accuracy_score(all_labels, all_preds)
print(f"Overall Accuracy: {subset_acc*100:.2f}%\n")

report = classification_report(all_labels, all_preds, labels=top_10_classes, target_names=top_10_names, zero_division=0)
print(report)

with open('classification_metrics.txt', 'w') as f:
    f.write(f"Overall Accuracy (Top 10 Classes Subset): {subset_acc*100:.2f}%\n\n")
    f.write(report)
print("Saved summary to classification_metrics.txt!")
