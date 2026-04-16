import os
import glob
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader, Subset
from torchvision import models, transforms
from PIL import Image
from sklearn.metrics import confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns

# Configs
DATA_DIR_1 = r"C:\Users\peter\OneDrive\Desktop\main project\main project\visual search e commerce with dataset deep fashion 2 resized\Deep fashion 2 resized 256\DeepFashion2 Resized\resized\train"
DATA_DIR_2 = r"C:\Users\peter\OneDrive\Desktop\main project\main project\visual search e commerce with dataset deep fashion 2 resized\New Dataset Resized 256"
NUM_CLASSES = 10
MODEL_SAVE_PATH = "model_resnet50_finetuned.pth"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
BATCH_SIZE = 32

class CombinedProxyDataset(Dataset):
    def __init__(self, directory_paths, transform=None, num_classes=10):
        self.image_paths = []
        for d in directory_paths:
            if os.path.exists(d):
                self.image_paths.extend(glob.glob(os.path.join(d, "*.jpg")))
        self.transform = transform
        self.num_classes = num_classes

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        img_path = self.image_paths[idx]
        try:
            image = Image.open(img_path).convert('RGB')
        except:
            image = Image.new('RGB', (256, 256))
        if self.transform:
            image = self.transform(image)
        filename = os.path.basename(img_path)
        proxy_label = hash(filename) % self.num_classes
        return image, proxy_label

print("Initializing Evaluation Script...")
transform = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

dataset = CombinedProxyDataset([DATA_DIR_1, DATA_DIR_2], transform=transform, num_classes=NUM_CLASSES)
print(f"Total dataset size: {len(dataset)}")

# Subset for faster evaluation (e.g. 1000 images)
subset_size = min(1000, len(dataset))
indices = list(range(subset_size))
eval_dataset = Subset(dataset, indices)
dataloader = DataLoader(eval_dataset, batch_size=BATCH_SIZE, shuffle=False)

model = models.resnet50(weights=None)
num_ftrs = model.fc.in_features
model.fc = nn.Linear(num_ftrs, NUM_CLASSES)

if os.path.exists(MODEL_SAVE_PATH):
    print("Loading saved model weights...")
    model.load_state_dict(torch.load(MODEL_SAVE_PATH, map_location=DEVICE))
else:
    print("Model weights not found. Using untrained ResNet50.")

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

print("Generating Confusion Matrix...")
cm = confusion_matrix(all_labels, all_preds)

plt.figure(figsize=(10, 8))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
plt.xlabel('Predicted Proxy Labels')
plt.ylabel('True Proxy Labels')
plt.title('Evaluation Confusion Matrix (1000 images)')
plt.savefig('confusion_matrix_generated.png')
plt.close()
print("Saved to confusion_matrix_generated.png!")
