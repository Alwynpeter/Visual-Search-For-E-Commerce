import os
import csv
import json
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms, models
from PIL import Image

# --------------------------
# Configuration & Setup
# --------------------------
# Pointing to the unlabeled DeepFashion2 Resized Directories
DEEPFASHION2_DIRS = [
    r"Deep fashion 2 resized 256\DeepFashion2 Resized\resized\train",
    r"Deep fashion 2 resized 256\DeepFashion2 Resized\resized\validation",
    r"Deep fashion 2 resized 256\DeepFashion2 Resized\resized\test"
]

MODEL_WEIGHTS = "teacher_resnet50_myntra.pth"
MAPPING_FILE = "articleType_mapping.json"
OUTPUT_CSV = "deepfashion2_pseudo_labels.csv"

BATCH_SIZE = 128  # Much higher batch size because Gradient Backprop is completely disabled!
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

if not os.path.exists(MODEL_WEIGHTS) or not os.path.exists(MAPPING_FILE):
    print("--- [ERROR] Phase 1 Dependency Check Failed ---")
    print(f"Could not find {MODEL_WEIGHTS} or {MAPPING_FILE}.")
    print("Please ensure Phase_1_Teacher_Training.py successfully finishes before executing Phase 2!")
    exit(1)

# Load the Exact Dictionary Mapping from Phase 1
with open(MAPPING_FILE, 'r') as f:
    mapping = json.load(f)

# Reverse mapping: PyTorch integer ID -> 'Shirts' category string
idx_to_category = {v: k for k, v in mapping.items()}
NUM_CLASSES = len(mapping)

class UnlabeledImageDataset(Dataset):
    def __init__(self, directories, transform=None):
        self.transform = transform
        self.image_paths = []
        
        for d in directories:
            if os.path.exists(d):
                for fname in os.listdir(d):
                    # Gather every single image recursively
                    if fname.lower().endswith('.jpg') or fname.lower().endswith('.png'):
                        self.image_paths.append(os.path.join(d, fname))
                        
        print(f"Found {len(self.image_paths)} Unlabeled DeepFashion2 images for AI Inference Analysis.")

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        img_path = self.image_paths[idx]
        image = Image.open(img_path).convert('RGB')
        if self.transform:
            image = self.transform(image)
        return image, img_path

def main():
    print(f"--- Phase 2: Massive AI Pseudo-Labeling Engine Started ---")
    print(f"Device Active: {DEVICE}")

    # Transformation must match exactly how Phase 1 Teacher Model was trained
    transform = transforms.Compose([
        transforms.Resize((256, 256)),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225])
    ])

    dataset = UnlabeledImageDataset(DEEPFASHION2_DIRS, transform=transform)
    dataloader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)

    print("Retrieving Phase 1 Teacher Brain (ResNet50 Finetuned)...")
    model = models.resnet50()
    model.fc = nn.Linear(model.fc.in_features, NUM_CLASSES)
    model.load_state_dict(torch.load(MODEL_WEIGHTS, map_location=DEVICE))
    model = model.to(DEVICE)
    model.eval()  # CRITICAL: Lock weights and Disable Dropout/Batchnorm behavior

    print(f"Commencing Massive AI Inference on {len(dataset)} images... Generating artificial labels.")
    
    # Establish CSV Engine
    with open(OUTPUT_CSV, 'w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow(["id", "articleType_pseudo", "confidence"])   # Professional CSV Columns

        # MASSIVE SPEEDUP: Disable Graident tracking to save GPU VRAM across all 191k inferences
        with torch.no_grad():
            for i, (images, img_paths) in enumerate(dataloader):
                images = images.to(DEVICE)
                outputs = model(images)
                
                # Apply Softmax curve to grab prediction Probabilities
                probabilities = torch.nn.functional.softmax(outputs, dim=1)
                
                # Capture the Top 1 Highest Confidence classification
                confidences, predictions = torch.max(probabilities, 1)

                # Bulk write array to disk
                for path, pred, conf in zip(img_paths, predictions, confidences):
                    basename = os.path.basename(path)
                    img_id = os.path.splitext(basename)[0]
                    predicted_category = idx_to_category[pred.item()]
                    writer.writerow([img_id, predicted_category, round(conf.item(), 4)])

                # Logging visual updates to user console
                if (i + 1) % 50 == 0:
                    print(f"  Processed {i+1} / {len(dataloader)} Batches...")

    print(f"\n✅ AI INFERENCE COMPLETE! Successfully Generated {len(dataset)} amazing Pseudo-Labels locally here -> {OUTPUT_CSV}")
    print("You are now fully ready for Phase 3!")

if __name__ == "__main__":
    main()
