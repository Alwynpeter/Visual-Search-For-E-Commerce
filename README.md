# Visual Search for E-Commerce

Visual Search for E-Commerce is a deep-learning-powered visual search engine. It consists of a FastAPI backend and a sleek, modern UI. The system aims to build an AI pipeline for searching visually similar fashion items. It integrates both local deep learning embedding generation (via ResNet50) and a live internet search pipeline (using Google Lens via SerpApi and ImgBB).

## Project Structure

- `Visual Search for E-Commerce.py`: The main FastAPI backend script. It handles image uploads, runs them through a PyTorch ResNet50 model to extract feature embeddings, and uses ImgBB + SerpApi (Google Lens) to fetch real-world e-commerce visual matches.
- `build_index.py`: A local dataset processing script. It scans through a local DeepFashion2 dataset, generates ResNet50 embeddings for all images, and builds a FAISS index (`product_embeddings.faiss`) and metadata JSON (`product_metadata.json`) for fast, local similarity search capabilities.
- `index.html`: A dark-themed, glassmorphic frontend UI. Users can drag and drop outfit photos, which are sent to the FastAPI backend. It renders the matching results with prices and visual thumbnails.
- `run_api.bat`: A quick-start batch script (presumably for Windows to run the uvicorn server).
- `.env`: Contains API keys (requires `SERPAPI_KEY` and `IMGBB_API_KEY`).

## Features

- **Hybrid AI Architecture**:
  - **Engine 1 (Local DL)**: Uses a pretrained ResNet50 model built with PyTorch to extract 512-dimensional embeddings from uploaded images.
  - **Engine 2 (Live Web)**: Interacts with the SerpApi Google Lens engine to fetch identical or highly similar products from the real internet in real-time.
- **Modern UI/UX**: The frontend interface features drag-and-drop functionality, smooth loaders, and responsive glassmorphism product cards displaying matches and prices.
- **FAISS Integration (Offline Indexing)**: Capability to ingest tens of thousands of local fashion images, generating a performant FAISS vector database.

## Prerequisites

- Python 3.8+
- PyTorch
- FastAPI, Uvicorn
- FAISS (`faiss-cpu` or `faiss-gpu`)
- Pillow, Requests, python-dotenv, torchvision

## Setup & Installation

**1. Install Dependencies**
```bash
pip install fastapi uvicorn torch torchvision pillow requests python-dotenv faiss-cpu pydantic
```

**2. Configure Environment Variables**
Ensure you have a `.env` file in the root directory and add the following keys. These are required for the live internet search pipeline to function:
```env
SERPAPI_KEY=your_serpapi_key_here
IMGBB_API_KEY=your_imgbb_key_here
```

**3. (Optional) Build the Local Item Database**
If you have the DeepFashion2 dataset inside the `Deep fashion 2 resized 256/DeepFashion2 Resized/resized/train` directory, you can build the local vector database:
```bash
python build_index.py
```
This generates `product_embeddings.faiss` and `product_metadata.json`.

**4. Start the Application Server**
Launch the FastAPI backend module:
```bash
python "Visual Search for E-Commerce.py"
```
Or you can use the built-in startup script:
```bash
run_api.bat
```
The server will boot up the neural network models and listen on http://127.0.0.1:8000.

**5. Launch Frontend UI**
Open `index.html` in any modern web browser to interact with the visual search API. Drag and drop any fashion image onto the uploader to see intelligent visual search in action.

## API Documentation

### `POST /search/image/`
Accepts a multipart `file` upload (image). 
**Execution Flow:**
1. Validates presence of engine API keys.
2. Ingests image into the PyTorch memory frame and runs forward-pass through ResNet50 to yield shape logic.
3. Uploads the image to ImgBB for firewall bypassing/public URL hoisting.
4. Concurrently fetches the top visual matches off Google Lens APIs.
5. Serializes and standardizes the live web results to a JSON schema.

**Response Schema:**
```json
{
  "query_image_embedding_shape": [1, 512],
  "results": [
    {
      "product_id": "web_0",
      "distance": 0.0,
      "details": {
        "name": "Product Name",
        "price": "$50.00",
        "category": "Web Store",
        "image_url": "https://thumbnail.url",
        "store_link": "https://store.link"
      }
    }
  ]
}
```
