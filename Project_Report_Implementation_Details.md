## 4.1.1 Implementation Code

The core of the system is the `ImageEncoder`, a PyTorch module utilizing a pre-trained ResNet50 network. The custom implementation strips the final classification layer and replaces it with an embedding layer that projects features into a normalized 512-dimensional vector space.

The implementation is broken down into the following key points:

### 1. Model Initialization
- **Pre-trained Architecture Binding**: The class `ImageEncoder` fundamentally inherits from `torch.nn.Module`. During its initialization `__init__`, the model imports the standard `models.resnet50(pretrained=True)` from torchvision. 
- **Transfer Learning**: By explicitly setting `pretrained=True`, the network loads weights pre-trained on the enormous ImageNet database. This ensures the foundational convolutional layers immediately know how to detect fundamental image patterns, borders, textures, and shading without any manual training data, significantly improving processing speeds and accuracy.

### 2. Output Head Modification
- **Stripping the Classifier**: In a standard configuration, ResNet50 outputs predictions across 1,000 different classes via a Fully Connected (`fc`) layer. Because this system is intended for **Metric Learning** and similarity searching (not traditional classification), the classification functionality is amputated.
- **Identity Mapping**: The native fully connected layer (`self.resnet.fc`) is explicitly overridden with `nn.Identity()`. This bypasses the classification engine entirely. Consequently, rather than yielding a class prediction, the ResNet network instead outputs the raw spatial hierarchy features mapped out by the preceding Deep Convolutional layers (which evaluate to a massive 2048-dimensional vector tensor).

### 3. Dimensionality Reduction Layer
- **Dense Vector Projection**: The 2048-dimensional raw feature vector is robust but computationally heavy. To solve this, a completely standard deep layer (`nn.Linear`) is bolted onto the network.
- **Parametric Condensation**: Designed as `self.embedding_layer`, this custom Linear layer mathematically projects the bulky 2048-variable input space down to a much denser and optimized 512-variable output vector (`output_embedding_dim`). 
- **Benefit**: This drastic reduction compresses the visual information while stripping out noise, preparing the data for lightning-fast computational retrieval in the FAISS database without sacrificing core object details.

### 4. Forward Propagation Geometry (The Execution Path)
- **Feature Extraction**: When a fashion image tensors flows through the `forward(self, x)` function, it initially cascades through the full ResNet50 convolutional depth yielding the intermediate 2048-length array (`features = self.resnet(x)`).
- **Embedding Encoding**: The raw feature array is then passed exclusively through the custom Linear layer, officially converting the fashion image into its finalized 512-dimensional numerical representation (`embedding = self.embedding_layer(features)`).

### 5. Final Sub-Space Normalization (L2 Norm)
- **Cosine Similarity Structuring**: The absolute final operation inside the neural network is `F.normalize(embedding, p=2, dim=1)`. 
- **Mathematical Requirement**: This function enforces an "L2 Normalization" onto the outgoing 512-dimensional vector. Substantively, this scales down the vector magnitude (length) so that it precisely equals 1.0. This step is practically mandatory because FAISS utilizes cosine similarity (angle comparisons) to execute image retrieval. By locking all image vector lengths to exactly 1.0, the distance computation effectively reduces to a pure inner-product equation, creating perfect geometric conditions for identifying visual similarity.
