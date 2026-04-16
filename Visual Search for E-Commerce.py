from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import HTMLResponse
from pydantic import BaseModel
import uvicorn
import os
import json
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
import io
import requests
import base64
import faiss
from torchvision import models, transforms
from dotenv import load_dotenv

# Load Environment Variables for API Keys
load_dotenv()
SERPAPI_KEY = os.getenv("SERPAPI_KEY")
IMGBB_API_KEY = os.getenv("IMGBB_API_KEY")

if not SERPAPI_KEY or not IMGBB_API_KEY:
    print("WARNING: SERPAPI_KEY or IMGBB_API_KEY is missing from the .env file. The live internet search will crash.")

# Configure Paths
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# PyTorch Model Setup
EMBEDDING_DIM = 2048

class ImageEncoder(nn.Module):
    def __init__(self, output_embedding_dim=EMBEDDING_DIM):
        super(ImageEncoder, self).__init__()
        self.resnet = models.resnet50()
        self.resnet.fc = nn.Linear(self.resnet.fc.in_features, 143)
        
        model_path = os.path.join(BASE_DIR, "final_resnet50_visual_search.pth")
        if os.path.exists(model_path):
            self.resnet.load_state_dict(torch.load(model_path, map_location='cpu'))
            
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

app = FastAPI(title="Hybrid Dual-Engine Visual Search API", version="2.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*", "null", "http://localhost:8000", "http://127.0.0.1:8000"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Serve the root directory as static so images can be safely accessed
app.mount("/static", StaticFiles(directory=BASE_DIR), name="static")

@app.get("/", response_class=HTMLResponse)
async def serve_gui():
    index_path = os.path.join(BASE_DIR, "index.html")
    if os.path.exists(index_path):
        with open(index_path, "r", encoding="utf-8") as f:
            return f.read()
    return "<h1>GUI File Not Found</h1>"

# Global Variables for AI Models
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = None
faiss_index = None
product_data = {}

class ProductResult(BaseModel):
    product_id: str
    distance: float
    details: dict

class SearchResponse(BaseModel):
    query_image_embedding_shape: list
    results: list[ProductResult]

@app.on_event("startup")
async def load_ai_models():
    global model, faiss_index, product_data
    print(f"--- Booting Deep Learning Architecture on {device} ---")
    
    # Load the ResNet50 Neural Network
    print("Loading ResNet50...")
    model = ImageEncoder()
    model.to(device)
    model.eval()
    
    # Load FAISS Database
    faiss_path = os.path.join(BASE_DIR, "product_embeddings.faiss")
    if os.path.exists(faiss_path):
        print("Loading FAISS DB Map...")
        try:
            faiss_index = faiss.read_index(faiss_path)
            print("FAISS Index successfully loaded into memory.")
        except Exception as e:
            print(f"WARNING: Failed to read FAISS index: {e}")
    else:
        print("WARNING: FAISS Index not found! Engine 1 Local AI Search will be disabled.")
        
    # Load Metadata JSON
    meta_path = os.path.join(BASE_DIR, "product_metadata.json")
    if os.path.exists(meta_path):
        print("Loading Product Metadata JSON...")
        try:
            with open(meta_path, 'r', encoding='utf-8') as f:
                product_data = json.load(f)
            print("Metadata successfully loaded.")
        except Exception as e:
            print(f"WARNING: Failed to read Metadata: {e}")
        
    print("--- Hybrid Deep Learning API Gateway is Ready! ---")

@app.post("/search/image/", response_model=SearchResponse)
async def search_image(file: UploadFile = File(...)):
    if model is None:
        raise HTTPException(status_code=500, detail="The AI models are still loading.")
    
    if not SERPAPI_KEY or not IMGBB_API_KEY:
        raise HTTPException(status_code=500, detail="API Keys missing. Cannot execute live web search.")

    try:
        # Load Image into memory
        image_bytes = await file.read()
        
        # -----------------------------------------------------------------
        # ENGINE 1: Local PyTorch Deep Learning Execution
        # -----------------------------------------------------------------
        pil_image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
        tensor = preprocess_image(pil_image)
        input_batch = tensor.unsqueeze(0).to(device)
        
        # Extact 2048-dimension vector from ResNet50 Native PyTorch execution
        with torch.no_grad():
            embedding = model(input_batch).cpu().numpy().astype('float32')
            
        print(f"PyTorch Execution Successful. Tensor Shape: {embedding.shape}")
        
        local_results = []
        if faiss_index is not None and product_data:
            print("Querying Local FAISS AI Database (Engine 1)...")
            # Return top 5 local items
            distances, indices = faiss_index.search(embedding, 5) 
            for dist, idx in zip(distances[0], indices[0]):
                str_idx = str(idx) # JSON uses string keys occasionally
                if str_idx in product_data:
                    item_meta = product_data[str_idx]
                    
                    # Convert absolute path safely to the newly minted /static route
                    raw_path = item_meta.get("image_url", "#").replace("\\", "/")
                    base_dir_fwd = BASE_DIR.replace("\\", "/")
                    if raw_path.startswith(base_dir_fwd):
                        rel_path = raw_path[len(base_dir_fwd):].lstrip("/")
                        frontend_url = f"/static/{rel_path}"
                    else:
                        frontend_url = raw_path
                        
                    local_results.append({
                        "product_id": item_meta.get("product_id", str_idx),
                        "distance": float(dist),
                        "details": {
                            "name": f"[LOCAL] {item_meta.get('name', 'Unknown Fashion Match')}",
                            "price": item_meta.get("price", "N/A"),
                            "category": item_meta.get("category", "Local Custom AI"),
                            "image_url": frontend_url,
                            "store_link": "#"
                        }
                    })

        # -----------------------------------------------------------------
        # ENGINE 2: Live Internet Search Pipeline (ImgBB -> SerpApi Lens)
        # -----------------------------------------------------------------
        print("Uploading to ImgBB to bypass external firewalls...")
        encoded_img = base64.b64encode(image_bytes).decode('utf-8')
        
        imgbb_response = requests.post(
            f"https://api.imgbb.com/1/upload?key={IMGBB_API_KEY}",
            data={"image": encoded_img}
        )
        imgbb_data = imgbb_response.json()
        
        if not imgbb_data.get("success"):
            raise Exception("Failed to upload image to ImgBB securely.")
            
        public_image_url = imgbb_data["data"]["url"]
        print(f"Image hoisted securely: {public_image_url}")
        
        print("Querying Global Internet via Google Lens SerpApi...")
        params = {
            "engine": "google_lens",
            "url": public_image_url,
            "api_key": SERPAPI_KEY
        }
        
        lens_response = requests.get("https://serpapi.com/search", params=params)
        lens_data = lens_response.json()
        
        # Extract visual matches
        visual_matches = lens_data.get("visual_matches", [])
        
        if not visual_matches:
            print("WARNING: Google Lens returned 0 results.")
            
        # Parse the live HTTP results back into the original schema
        formatted_results = []
        for i, match in enumerate(visual_matches[:5]): # Take top 5
            
            # SerpApi provides price sometimes inside a price dictionary
            price_val = "Check Site"
            if "price" in match and isinstance(match["price"], dict) and "extracted_value" in match["price"]:
                price_val = match["price"]["extracted_value"]
            elif "price" in match and isinstance(match["price"], dict) and "value" in match["price"]:
                 price_val = match["price"]["value"]
                
            formatted_results.append({
                "product_id": f"web_{i}",
                "distance": float(0.0), # No physical distance metric in HTTP scrape
                "details": {
                    "name": f"[WEB] {match.get('title', 'Unknown Web Item')}",
                    "price": price_val, 
                    "category": match.get("source", "Web Store"), # Using source as category
                    "image_url": match.get("thumbnail", "#"),
                    "store_link": match.get("link", "#") # Adding the direct shopping link
                }
            })
        
        # Merge Engine 1 (Local Deep Learning Database) and Engine 2 (Live Web Scrape)
        hybrid_combined_results = local_results + formatted_results
        
        return SearchResponse(
            query_image_embedding_shape=list(embedding.shape),
            results=hybrid_combined_results
        )
        
    except Exception as e:
        import traceback
        print(f"Error executing dual-engine inferences: {e}")
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=str(e))

if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=8000)
