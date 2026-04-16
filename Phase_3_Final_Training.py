import os
import csv
import json
import time
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms, models
from PIL import Image

# --------------------------
# Configuration & Setup
# --------------------------
MYNTRA_CSV = r"archive (1)\fashion-dataset\styles.csv"
MYNTRA_DIR = r"New Dataset Resized 256"

DEEPFASHION_DIRS = [
    r"Deep fashion 2 resized 256\DeepFashion2 Resized\resized\train",
    r"Deep fashion 2 resized 256\DeepFashion2 Resized\resized\validation",
    r"Deep fashion 2 resized 256\DeepFashion2 Resized\resized\test"
]
PSEUDO_CSV = "deepfashion2_pseudo_labels.csv"
MAPPING_FILE = "articleType_mapping.json"

FINAL_MODEL_SAVE_PATH = "final_resnet50_visual_search.pth"

BATCH_SIZE = 32
NUM_EPOCHS = 30
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

if not os.path.exists(MAPPING_FILE):
    print("--- [ERROR] Mapping Dictionary Not Found ---")
    print("Please run Phase 1 Teacher Training first to generate the Master Categories.")
    exit(1)

# Ensure Pseudo CSV is generated
if not os.path.exists(PSEUDO_CSV):
    print("--- [WARNING] Pseudo Labels Not Found! ---")
    print(f"You must run Phase 2 Inference first to generate {PSEUDO_CSV}")
    print("Exiting...")
    exit(1)

# Load Official Category Dictionary (from Phase 1)
with open(MAPPING_FILE, 'r') as f:
    mapping = json.load(f)
NUM_CLASSES = len(mapping)

class UnifiedFashionDataset(Dataset):
    def __init__(self, myntra_csv, myntra_dir, df2_dirs, pseudo_csv, transform=None):
        self.transform = transform
        self.data = []

        print("--- Initiating Unified Massive Data Load ---")
        
        # 1. Load the perfectly labeled Myntra Images (44k)
        labeled_count = 0
        with open(myntra_csv, 'r', encoding='utf-8', errors='replace') as f:
            reader = csv.DictReader(f)
            for row in reader:
                try:
                    article = row['articleType']
                    img_path = os.path.join(myntra_dir, str(row['id']) + ".jpg")
                    if os.path.exists(img_path) and article in mapping:
                        self.data.append((img_path, mapping[article]))
                        labeled_count += 1
                except Exception:
                    pass
        print(f"Loaded {labeled_count} Genuine Myntra E-Commerce Labels.")

        # 2. Load the incredible AI Pseudo-Labels (191k)
        pseudo_dict = {}
        with open(pseudo_csv, 'r', encoding='utf-8') as f:
            reader = csv.DictReader(f)
            for row in reader:
                # Store pseudo-label and confidence limit (Optional feature)
                if float(row['confidence']) > 0.40: # Only trust >40% confident predictions
                    pseudo_dict[row['id']] = mapping[row['articleType_pseudo']]
        
        # Cross reference dict with the DeepFashion2 directories to grab the absolute paths
        pseudo_count = 0
        for d in df2_dirs:
            if os.path.exists(d):
                for fname in os.listdir(d):
                    if fname.lower().endswith('.jpg') or fname.lower().endswith('.png'):
                        basename = os.path.splitext(fname)[0]
                        if basename in pseudo_dict:
                            full_path = os.path.join(d, fname)
                            self.data.append((full_path, pseudo_dict[basename]))
                            pseudo_count += 1
                            
        print(f"Loaded {pseudo_count} High-Confidence AI Pseudo-Labels.")
        print(f"--> MASSIVE TOTAL DATASET COUNT: {len(self.data)} Images Ready for Training!")

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        img_path, label = self.data[idx]
        image = Image.open(img_path).convert('RGB')
        if self.transform:
            image = self.transform(image)
        return image, label

def main():
    print(f"--- Ultimate Visual Search Framework (Phase 3) ---")
    print(f"Powered by: {DEVICE}")

    # Standard ResNet50 input normalization
    transform = transforms.Compose([
        transforms.Resize((256, 256)),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225])
    ])

    dataset = UnifiedFashionDataset(MYNTRA_CSV, MYNTRA_DIR, DEEPFASHION_DIRS, PSEUDO_CSV, transform=transform)
    dataloader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True, pin_memory=True, num_workers=0)

    # Initialize a FRESH ResNet50 block. We don't use Teacher weights, we train on the COMBINED dataset
    print(f"Loading Fresh Core ResNet50 Intelligence...")
    model = models.resnet50(weights=models.ResNet50_Weights.DEFAULT)

    # Output to the exact 143 categories
    model.fc = nn.Linear(model.fc.in_features, NUM_CLASSES)
    model = model.to(DEVICE)

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001)

    print("\n--- Initiating Massive Combined Training Phase ---")
    
    for epoch in range(NUM_EPOCHS):
        model.train()
        running_loss = 0.0
        correct = 0
        total = 0
        start_time = time.time()
        
        for i, (images, labels) in enumerate(dataloader):
            images, labels = images.to(DEVICE), labels.to(DEVICE)

            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            running_loss += loss.item()
            
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()

            if (i + 1) % 50 == 0:
                print(f"  Final Epoch [{epoch+1}/{NUM_EPOCHS}], Batch [{i+1}/{len(dataloader)}], Combined Loss: {loss.item():.4f}")

        # Metrics Math
        epoch_loss = running_loss / len(dataloader)
        epoch_acc = 100 * correct / total
        epoch_time = time.time() - start_time
        
        print(f"\n=======================================================")
        print(f"-> EPOCH [{epoch+1}/{NUM_EPOCHS}] SECURED in {epoch_time:.2f}s!")
        print(f"-> AVERAGE LOSS: {epoch_loss:.4f} | ABSOLUTE ACCURACY: {epoch_acc:.2f}%")
        print(f"=======================================================\n")

    print(f"Grand Training Complete! The Visual Search Engine has Mastered {len(dataset)} Clothes.")
    torch.save(model.state_dict(), FINAL_MODEL_SAVE_PATH)
    print(f"Production Output saved to {FINAL_MODEL_SAVE_PATH}")

if __name__ == "__main__":
    main()
