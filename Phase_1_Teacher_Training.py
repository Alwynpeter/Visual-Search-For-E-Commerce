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
CSV_PATH = r"archive (1)\fashion-dataset\styles.csv"
DATA_DIR = r"New Dataset Resized 256"
MODEL_SAVE_PATH = "teacher_resnet50_myntra.pth"
MAPPING_SAVE_PATH = "articleType_mapping.json"
BATCH_SIZE = 32
NUM_EPOCHS = 5  # 5 epochs is usually enough for a strong Teacher Model
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# --------------------------
# Custom Dataset Loader
# --------------------------
class MyntraLabeledDataset(Dataset):
    def __init__(self, csv_file, img_dir, transform=None):
        self.img_dir = img_dir
        self.transform = transform
        self.mapping = {}
        self.data = []

        print("Parsing styles.csv and validating local images...")
        with open(csv_file, 'r', encoding='utf-8', errors='replace') as f:
            reader = csv.DictReader(f)
            for row in reader:
                try:
                    # Every row has an explicit articleType (e.g. 'Shirts', 'Backpacks')
                    article = row['articleType']
                    img_id = row['id']
                    
                    if article not in self.mapping:
                        self.mapping[article] = len(self.mapping)
                        
                    img_path = os.path.join(img_dir, img_id + ".jpg")
                    
                    # Only add if the image physically exists in the user's folder
                    if os.path.exists(img_path):
                        self.data.append((img_path, self.mapping[article]))
                        
                except Exception:
                    pass # Ignore any broken rows from Kaggle's CSV format

        self.num_classes = len(self.mapping)
        print(f"Found {len(self.data)} perfectly labeled images!")
        print(f"Discovered {self.num_classes} unique clothing categories.")
        
        # Save the dictionary mapping for Phase 2 (Label Inference)
        with open(MAPPING_SAVE_PATH, 'w') as f:
            json.dump(self.mapping, f)
        print(f"Category dictionary mapped and saved to {MAPPING_SAVE_PATH}")

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        img_path, label = self.data[idx]
        image = Image.open(img_path).convert('RGB')
        if self.transform:
            image = self.transform(image)
        return image, label

# --------------------------
# Training Setup
# --------------------------
if __name__ == "__main__":
    print("--- Phase 1: Teacher Model Training Initialization ---")
    print(f"Using Device: {DEVICE}")

    # Standard ResNet50 input normalization
    transform = transforms.Compose([
        transforms.Resize((256, 256)),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225])
    ])

    dataset = MyntraLabeledDataset(CSV_PATH, DATA_DIR, transform=transform)
    dataloader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True, pin_memory=True, num_workers=0)

    # Load ResNet50
    print("Loading Pre-trained ResNet50 Network...")
    model = models.resnet50(weights=models.ResNet50_Weights.DEFAULT)

    # Modify the Final Layer exactly for our 140+ unique labels
    num_ftrs = model.fc.in_features
    model.fc = nn.Linear(num_ftrs, dataset.num_classes)
    model = model.to(DEVICE)

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001)

    print("\n--- Starting Deep Learning Process (Phase 1) ---")
    
    for epoch in range(NUM_EPOCHS):
        model.train()
        running_loss = 0.0
        correct = 0
        total = 0
        
        start_time = time.time()
        
        for i, (images, labels) in enumerate(dataloader):
            images, labels = images.to(DEVICE), labels.to(DEVICE)

            # PyTorch Gradient Forward & Backward Propagation
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            running_loss += loss.item()
            
            # Absolute Real Classification Accuracy
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()

            if (i + 1) % 10 == 0:
                print(f"  Epoch [{epoch+1}/{NUM_EPOCHS}], Batch [{i+1}/{len(dataloader)}], Loss: {loss.item():.4f}")

        # End of Epoch Math
        epoch_loss = running_loss / len(dataloader)
        epoch_acc = 100 * correct / total
        epoch_time = time.time() - start_time
        
        print(f"-> Epoch [{epoch+1}/{NUM_EPOCHS}] Completed in {epoch_time:.2f}s | Average Loss: {epoch_loss:.4f} | Accuracy: {epoch_acc:.2f}%")

    print("\nTraining Complete! Saving Teacher Model weights...")
    torch.save(model.state_dict(), MODEL_SAVE_PATH)
    print(f"Teacher Model successfully saved to {MODEL_SAVE_PATH}")
