 # VisionFind – Multimodal AI Fashion Product Discovery

VisionFind is an end-to-end multimodal AI application that enables users to discover fashion products through natural language descriptions, reference images and combined image-text queries. The system integrates CLIP embeddings, FAISS vector similarity search and Gemini-powered Retrieval-Augmented Generation (RAG) within an interactive Streamlit application.

## Live Demo

[Launch VisionFind](https://visionfind-ai.streamlit.app/)

Deployed on Streamlit Community Cloud. Access may be restricted pending dataset redistribution verification.

## Project Overview

Traditional product search systems rely primarily on keywords and predefined categories, limiting their ability to understand visual preferences and natural language descriptions.

VisionFind addresses this limitation by combining computer vision, semantic search and generative AI to provide a multimodal product discovery experience.

The system operates on a curated catalogue of 1,000 fashion products and supports three retrieval modes:

- Text Search
- Image Search
- Combined Image-Text Search

Retrieved products can be refined using catalogue metadata, while Gemini generates context-aware recommendations based on the search results.

## Key Features

- Natural language product discovery using CLIP text embeddings.
- Visual similarity search using uploaded reference images.
- Combined multimodal retrieval with adjustable image and text embedding weights.
- Efficient vector similarity search using FAISS.
- Metadata filtering by category, gender, colour and product type.
- Configurable number of search results.
- Product cards displaying images, names, similarity scores and product IDs.
- Gemini-powered catalogue-grounded recommendations.
- Interactive performance evaluation dashboard.
- Graceful handling of empty results, missing API keys and recommendation generation failures.

## Dataset

The project uses the Fashion Product Images (Small) dataset by Param Aggarwal, available on Kaggle.

A curated subset of 1,000 products was selected for development, evaluation and deployment.

| Category | Number of Products |
|---|---:|
| Apparel | 400 |
| Accessories | 300 |
| Footwear | 300 |
| **Total** | **1,000** |

Dataset preprocessing includes:

- Missing value analysis and data cleaning.
- Category-based sampling.
- Product description generation.
- Image and metadata alignment.
- Duplicate ID validation.
- Image availability verification.

**Dataset source:** [Fashion Product Images (Small)](https://www.kaggle.com/datasets/paramaggarwal/fashion-product-images-small)

Refer to [DATA_LICENSE.md](DATA_LICENSE.md) for attribution and redistribution considerations.

## System Architecture

```mermaid
flowchart TD
    A[User Interface - Streamlit] --> B{Search Mode}

    B --> C[Text Query]
    B --> D[Reference Image]
    B --> E[Image and Text Query]

    C --> F[CLIP Text Encoder]
    D --> G[CLIP Image Encoder]
    E --> H[CLIP Image and Text Encoders]

    H --> I[Weighted Embedding Fusion]

    F --> J[Normalized 512-D Embedding]
    G --> J
    I --> J

    J --> K[FAISS Image Index]
    L[Product Catalogue] --> M[Metadata Filtering]
    K --> M

    M --> N[Top-K Retrieved Products]
    N --> O[Product Results]
    N --> P[Product Context Construction]

    P --> Q[Gemini RAG]
    Q --> R[AI Product Recommendations]
```

## Technical Implementation

### 1. Multimodal Embedding Generation

The system uses the pretrained `sentence-transformers/clip-ViT-B-32` model to generate 512-dimensional embeddings for product images and textual descriptions.

Image and text embeddings are represented within a shared semantic vector space, enabling cross-modal similarity comparison.

All embeddings are normalized before indexing and retrieval.

### 2. Vector Similarity Search

FAISS `IndexFlatIP` is used to perform exact inner-product similarity search.

Since embeddings are normalized, inner-product similarity corresponds to cosine similarity.

Both image and text indexes are stored as project artifacts. The implemented search modes query the image index to retrieve visually relevant products.

### 3. Multimodal Search

VisionFind supports three search modes.

| Search Mode | Description |
|---|---|
| Text Search | Retrieves product images using natural language descriptions. |
| Image Search | Retrieves visually similar products using a reference image. |
| Combined Search | Combines image and text embeddings to retrieve products matching both inputs. |

Combined retrieval uses weighted embedding fusion:

```
Combined Embedding = α × Image Embedding
                   + (1 − α) × Text Embedding
```

The combined embedding is normalized before similarity search.

The parameter α controls the relative importance of visual and textual information.

### 4. Metadata Filtering

Retrieved products can be refined using structured catalogue attributes:

- Product category
- Gender
- Base colour
- Product type

Filtering is applied before selecting the final top-K results, allowing users to enforce explicit product requirements.

### 5. Retrieval-Augmented Generation

Retrieved product information is converted into structured textual context and passed to Gemini.

The recommendation prompt instructs the language model to:

- Recommend products from the retrieved catalogue.
- Reference actual product names and IDs.
- Explain recommendations using available product attributes.
- Avoid inventing prices, ratings or availability information.
- Acknowledge missing information.

CLIP handles visual understanding and retrieval, while Gemini generates recommendations from textual product context.

Product search remains functional independently of the Gemini API.

## Technology Stack

| Technology | Purpose |
|---|---|
| Python | Application development |
| PyTorch | Pretrained model execution |
| CLIP ViT-B/32 | Multimodal embedding generation |
| Sentence Transformers | CLIP model integration |
| FAISS | Vector similarity search |
| Google Gemini API | AI-generated recommendations |
| Pandas | Data preprocessing and metadata filtering |
| NumPy | Embedding operations |
| Pillow | Image processing |
| Streamlit | Interactive web application |
| Google Colab | Development and experimentation |
| GitHub | Version control and project documentation |
| Streamlit Community Cloud | Application deployment |

The recommendation module uses `gemini-3.5-flash-lite` through the Google Gen AI SDK.

## Performance Evaluation

The retrieval system was evaluated using the following metrics:

- Precision@5
- Recall@5
- Mean Reciprocal Rank (MRR@5)
- Retrieval latency
- RAG product ID groundedness

### Retrieval Results

| Search Method | Precision@5 | Recall@5 | MRR@5 |
|---|---:|---:|---:|
| Baseline Text Search | 52.86% | 31.73% | 0.7167 |
| Filtered Text Search | **94.29%** | **56.19%** | **1.0000** |
| Image Search | 60.00% | 12.36% | 0.8133 |
| Baseline Combined Search | 28.00% | 17.47% | 0.5500 |
| Filtered Combined Search | **88.00%** | **60.67%** | **1.0000** |

### Retrieval Performance Comparison

![Retrieval Performance Comparison](evaluation/retrieval_comparison.png)

Metadata filtering improved Precision@5 by:

- **41.43 percentage points** for text search.
- **60 percentage points** for combined search.

These improvements demonstrate the effectiveness of combining semantic retrieval with structured catalogue constraints.

### Evaluation Methodology

- Text retrieval was evaluated using 14 queries with relevant catalogue products.
- Image retrieval was evaluated using 15 reference images, excluding the reference product itself.
- Combined retrieval was evaluated using five image-text queries.
- Image relevance was determined using product article type.
- Text and combined relevance were determined using catalogue attributes.

Metadata filtering enforces the same attributes used to define relevance and does not improve the underlying CLIP model. Combined evaluation measures attribute matching rather than independently assessed style preservation.

Precision@5 uses a fixed denominator of five, including cases where fewer than five relevant products exist.

### RAG Evaluation

| Metric | Result |
|---|---:|
| Evaluation Queries | 5 |
| Valid Product References | 15 |
| Invalid Product References | 0 |
| Product ID Groundedness | 100% |
| Average Generation Latency | 0.97 seconds |

The groundedness metric measures whether generated product IDs belong to the retrieved catalogue context. It does not represent overall factual accuracy.

Latency was measured during Colab evaluation and may differ in the deployed environment.

Detailed evaluation reports are available in the `evaluation/` directory.

## Application Interface

The Streamlit application consists of two primary sections.

### Discover

- Natural language product search.
- Reference image upload.
- Combined multimodal search.
- Adjustable image-text preference.
- Product metadata filters.
- Ranked product results.
- Optional AI-generated recommendations.

### About & Performance

- Project overview.
- System architecture.
- Technology stack.
- Retrieval evaluation results.
- Performance comparison charts.
- System limitations.

## Repository Structure

```
VisionFind/
│
├── .streamlit/
│   └── config.toml
│
├── app/
│   ├── __init__.py
│   └── backend.py
│
├── artifacts/
│   ├── image_embeddings.npy
│   ├── text_embeddings.npy
│   ├── image_index.faiss
│   ├── text_index.faiss
│   └── product_ids.npy
│
├── data/
│   └── processed/
│       ├── images/
│       └── products.csv
│
├── evaluation/
│   ├── text_baseline.csv
│   ├── text_filtered.csv
│   ├── retrieval_comparison.csv
│   ├── image_evaluation.csv
│   ├── combined_evaluation.csv
│   ├── rag_evaluation.csv
│   └── retrieval_comparison.png
│
├── notebooks/
│   └── VisionFind.ipynb
│
├── streamlit_app.py
├── requirements.txt
├── DATA_LICENSE.md
├── .gitignore
└── README.md
```

## Installation and Local Execution

### 1. Clone the Repository

```bash
git clone https://github.com/SivaranjaniGanapathy/VisionFind.git
cd VisionFind
```

### 2. Install Dependencies

Python 3.13 is recommended to match the tested dependency resolution environment.

```bash
python -m pip install -r requirements.txt
```

CPU dependency resolution was validated on Linux in Google Colab. Package compatibility may vary across operating systems.

Ensure that the processed catalogue, product images and FAISS artifacts are available before running the application.

### 3. Configure the Gemini API Key

Obtain an API key from [Google AI Studio](https://aistudio.google.com/app/apikey).

Create a file named `.streamlit/secrets.toml`:

```toml
GEMINI_API_KEY = "your-api-key"
```

Alternatively, configure an environment variable named `GEMINI_API_KEY`.

The API key is optional for product retrieval but required for AI-generated recommendations.

Do not commit API keys or secrets to GitHub.

### 4. Run the Application

```bash
python -m streamlit run streamlit_app.py
```

The first search may require downloading the pretrained CLIP model. Internet access and sufficient memory are required.

## Deployment

VisionFind is deployed on Streamlit Community Cloud using CPU-compatible dependencies.

Development and deployment validation included:

- Backend functionality testing.
- Embedding and FAISS index validation.
- Dependency resolution checks.
- Streamlit runtime testing.
- Cloud deployment.
- Browser-based functional testing.
- User interface rendering corrections.

The deployed application supports all three search modes, metadata filtering and Gemini-powered recommendations.

**Application:** [visionfind-ai.streamlit.app](https://visionfind-ai.streamlit.app/)

Public redistribution of dataset images remains subject to verification of the applicable permissions.

## Reproducibility

The complete development workflow is available in:

[`notebooks/VisionFind.ipynb`](notebooks/VisionFind.ipynb)

The notebook covers:

1. Dataset collection and exploration.
2. Data cleaning and preprocessing.
3. CLIP embedding generation.
4. FAISS index construction.
5. Text and image retrieval.
6. Combined multimodal retrieval.
7. Gemini RAG integration.
8. System performance evaluation.
9. Application development and deployment preparation.

The notebook was developed in Google Colab and uses Google Drive paths and Colab secrets. Review and adapt these settings before execution.

## Limitations

- The current catalogue contains only 1,000 sampled products.
- Source images are low resolution.
- Metadata filters require manual user selection.
- Product prices, ratings and real-time availability are not provided.
- Retrieval performance depends on pretrained CLIP representations and catalogue coverage.
- Evaluation is based on a limited set of selected queries.
- AI recommendations depend on Gemini API availability.
- Initial model loading may introduce additional latency.
- Production-scale concurrency and memory consumption have not been benchmarked.

## Future Enhancements

- Expand the product catalogue.
- Introduce automatic attribute extraction from natural language queries.
- Incorporate hybrid semantic and metadata-based ranking.
- Improve retrieval through domain-specific model adaptation.
- Add personalized recommendations.
- Introduce product comparison and saved favourites.
- Conduct larger-scale retrieval and user experience evaluations.
- Optimize model loading and inference latency.

## Author

**Sivaranjani G**

B.Tech – Computer Science and Business Systems

[GitHub](https://github.com/SivaranjaniGanapathy) | [LinkedIn](https://www.linkedin.com/in/sivaranjani-ganapathy-95b5a6300)
