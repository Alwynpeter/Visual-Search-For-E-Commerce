import os
import glob
import time
import json
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import faiss
from PIL import Image
from torchvision import models, transforms

# Configuration
EMBEDDING_DIM = 2048
BATCH_SIZE = 32  # Can tweak based on available RAM
FAISS_INDEX_FILE = "product_embeddings.faiss"
METADATA_FILE = "product_metadata.json"

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATASET_DIRS = [
    os.path.join(BASE_DIR, "Deep fashion 2 resized 256", "DeepFashion2 Resized", "resized", "train"),
    os.path.join(BASE_DIR, "Deep fashion 2 resized 256", "DeepFashion2 Resized", "resized", "validation"),
    os.path.join(BASE_DIR, "Deep fashion 2 resized 256", "DeepFashion2 Resized", "resized", "test"),
    os.path.join(BASE_DIR, "New Dataset Resized 256")
]

# Model Definition
class ImageEncoder(nn.Module):
    def __init__(self, output_embedding_dim=EMBEDDING_DIM):
        super(ImageEncoder, self).__init__()
        # Load architecture matched to Phase 3
        self.resnet = models.resnet50()
        self.resnet.fc = nn.Linear(self.resnet.fc.in_features, 143)
        
        # Inject Custom Intelligence Weights
        model_path = os.path.join(BASE_DIR, "final_resnet50_visual_search.pth")
        if os.path.exists(model_path):
            print(f"Loading custom weights: {model_path}")
            self.resnet.load_state_dict(torch.load(model_path, map_location='cpu'))
        else:
            print("WARNING: Custom weights not found. Falling back to untrained ResNet.")
            
        # Amputate the classifier for Metric Learning (Output: 2048 pure features)
        self.resnet.fc = nn.Identity()

    def forward(self, x):
        embedding = self.resnet(x)
        return F.normalize(embedding, p=2, dim=1)

preprocess_image = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])

def main():
    print("--- Starting FAISS Index Builder ---")
    
    # Discover Images
    image_paths = []
    for d in DATASET_DIRS:
        if os.path.exists(d):
            image_paths.extend(glob.glob(os.path.join(d, "*.jpg")))
            
    image_paths.sort()
    total_images = len(image_paths)
    
    if total_images == 0:
        print("No images found. Exiting.")
        return

    print(f"Found {total_images} images to process. Batch size: {BATCH_SIZE}")

    # Initialize Model & Index
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    model = ImageEncoder()
    model.to(device)
    model.eval()

    index = faiss.IndexFlatL2(EMBEDDING_DIM)
    product_metadata = {}
    
    start_time = time.time()
    
    # Process in Batches
    with torch.no_grad():
        for i in range(0, total_images, BATCH_SIZE):
            batch_paths = image_paths[i:i + BATCH_SIZE]
            batch_tensors = []
            valid_paths = []
            
            for path in batch_paths:
                try:
                    img = Image.open(path).convert("RGB")
                    tensor = preprocess_image(img)
                    batch_tensors.append(tensor)
                    valid_paths.append(path)
                except Exception as e:
                    print(f"Skipping unreadable image {path}: {e}")

            if not batch_tensors:
                continue
                
            input_batch = torch.stack(batch_tensors).to(device)
            embeddings = model(input_batch).cpu().numpy().astype('float32')
            
            # Map Metadata and update FAISS
            index.add(embeddings)
            
            for j, eval_path in enumerate(valid_paths):
                filename = os.path.basename(eval_path)
                prod_id = f"real_{filename.split('.')[0]}"
                
                # IMPORTANT: Record order mapping in FAISS id 
                # (FAISS flat index order corresponds to the count sequentially 0, 1, 2...)
                current_faiss_idx = i + j
                
                product_metadata[current_faiss_idx] = {
                    "product_id": prod_id,
                    "name": f"DeepFashion2 Item {filename}",
                    "price": round(float(np.random.uniform(10.0, 500.0)), 2),
                    "category": "Fashion",
                    "image_url": eval_path
                }
            
            # Progress reporting
            if i % 1000 < BATCH_SIZE:
                elapsed = time.time() - start_time
                avg_time_per_img = elapsed / (i + BATCH_SIZE)
                remaining = total_images - (i + BATCH_SIZE)
                eta = remaining * avg_time_per_img
                print(f"[{i + BATCH_SIZE}/{total_images}] Processed. ETA: {eta/60:.2f} mins")

    # Final Save
    print(f"\nProcessing complete! Saving {index.ntotal} embeddings...")
    faiss.write_index(index, FAISS_INDEX_FILE)
    print(f"Metrics saved to {FAISS_INDEX_FILE}")
    
    with open(METADATA_FILE, 'w') as f:
        json.dump(product_metadata, f, indent=4)
    print(f"Metadata saved to {METADATA_FILE}")
    
if __name__ == "__main__":
    main()
