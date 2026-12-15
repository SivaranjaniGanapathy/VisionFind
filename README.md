# VisionFind – Multimodal AI Fashion Product Discovery

VisionFind is an end-to-end multimodal AI application that enables users to discover fashion products through natural language descriptions, reference images and combined image-text queries.

The system integrates CLIP embeddings, FAISS vector similarity search and Gemini-powered Retrieval-Augmented Generation (RAG) to deliver semantic product retrieval and context-aware recommendations through an interactive Streamlit interface.

## Live Demo

[Explore VisionFind](https://visionfind-ai.streamlit.app/)

Deployed on Streamlit Community Cloud.

## Key Features

- Natural language search for fashion products.
- Image-based visual similarity search.
- Combined image-text retrieval with adjustable embedding weights.
- Metadata filtering by category, gender, colour and product type.
- Ranked product results with cosine similarity scores.
- Gemini-powered catalogue-grounded recommendations.
- Interactive retrieval performance dashboard.
- Independent product retrieval without requiring a Gemini API key.

## Dataset

The project uses a processed subset of 1,000 products from the Fashion Product Images (Small) dataset.

| Category | Products |
|---|---:|
| Apparel | 400 |
| Accessories | 300 |
| Footwear | 300 |
| **Total** | **1,000** |

Preprocessing includes data cleaning, category-based sampling, product description generation, duplicate validation and image-metadata alignment.

**Source:** [Fashion Product Images (Small) – Kaggle](https://www.kaggle.com/datasets/paramaggarwal/fashion-product-images-small)

## System Architecture

```mermaid
flowchart TD
    A[User Interface - Streamlit] --> B{Search Mode}
    B --> C[Text Query]
    B --> D[Reference Image]
    B --> E[Combined Image and Text]

    C --> F[CLIP Text Encoder]
    D --> G[CLIP Image Encoder]
    E --> H[CLIP Encoders and Weighted Fusion]

    F --> I[Normalized 512-D Embedding]
    G --> I
    H --> I

    I --> J[FAISS Similarity Search]
    J --> K[Metadata Filtering]
    K --> L[Top-K Products]

    L --> M[Ranked Product Results]
    L --> N[Retrieved Product Context]
    N --> O[Gemini RAG]
    O --> P[AI Recommendations]
```

## How It Works

1. **Multimodal Embeddings:** Pretrained CLIP ViT-B/32 generates normalized 512-dimensional image and text embeddings within a shared semantic space.

2. **Vector Retrieval:** FAISS IndexFlatIP performs exact similarity search over product image embeddings. Inner-product similarity corresponds to cosine similarity for normalized vectors.

3. **Combined Search:** Image and text embeddings are combined using adjustable weighted fusion and normalized before retrieval.

   ```
   Combined Embedding = α × Image Embedding
                      + (1 − α) × Text Embedding
   ```

4. **Metadata Filtering:** Retrieved products are filtered using structured catalogue attributes before selecting the final top-K results.

5. **RAG Recommendations:** Retrieved product descriptions and IDs are supplied to Gemini to generate catalogue-grounded recommendations without inventing unavailable product information.

Both image and text indexes are stored, while the implemented retrieval modes query the image index. Gemini receives textual product context rather than uploaded images.

## Technology Stack

| Technology | Purpose |
|---|---|
| Python | Application development |
| PyTorch, Sentence Transformers | Pretrained model execution |
| CLIP ViT-B/32 | Multimodal embeddings |
| FAISS | Vector similarity search |
| Gemini API | Retrieval-augmented generation |
| Pandas, NumPy | Data processing and vector operations |
| Pillow | Image processing |
| Streamlit | Web application |
| Google Colab | Development and evaluation |
| Streamlit Community Cloud | Deployment |

**Models:**
- Embedding model: `sentence-transformers/clip-ViT-B-32`
- Generative model: `gemini-3.5-flash-lite`

## Performance Evaluation

### Retrieval Results

| Search Method | Precision@5 | Recall@5 | MRR@5 |
|---|---:|---:|---:|
| Baseline Text | 52.86% | 31.73% | 0.7167 |
| Filtered Text | **94.29%** | **56.19%** | **1.0000** |
| Image Search | 60.00% | 12.36% | 0.8133 |
| Baseline Combined | 28.00% | 17.47% | 0.5500 |
| Filtered Combined | **88.00%** | **60.67%** | **1.0000** |

![Retrieval Performance Comparison](evaluation/retrieval_comparison.png)

### Key Findings

- Text retrieval Precision@5 increased by 41.43 percentage points with metadata filtering.
- Combined retrieval Precision@5 increased by 60 percentage points with metadata filtering.
- Five RAG evaluation queries returned 15 valid product IDs with zero invalid references.
- Achieved 100% product ID groundedness and an average generation latency of 0.97 seconds during Colab evaluation.

Evaluation was conducted using 14 text queries with relevant products, 15 reference images and five combined queries.

Relevance was defined using catalogue attributes and article types. Metadata filtering enforces these attributes rather than improving the underlying CLIP model. Combined retrieval evaluation measures attribute matching, not independently assessed style preservation. Product ID groundedness does not guarantee overall factual accuracy.

Detailed results are available in the [evaluation](evaluation/) directory.

## Repository Structure

```text
VisionFind/
├── .streamlit/          # Application configuration
├── app/                 # Reusable retrieval and RAG backend
├── artifacts/           # Embeddings, FAISS indexes and product IDs
├── data/processed/      # Product catalogue and images
├── evaluation/          # Evaluation reports and charts
├── notebooks/           # Complete development workflow
├── streamlit_app.py     # Application entry point
├── requirements.txt     # Project dependencies
├── DATA_LICENSE.md      # Dataset licence and attribution
├── .gitignore
└── README.md
```

## Installation and Usage

### 1. Clone the repository

```bash
git clone https://github.com/SivaranjaniGanapathy/VisionFind.git
cd VisionFind
```

### 2. Install dependencies

Python 3.13 is recommended to match the tested dependency resolution environment.

```bash
python -m pip install -r requirements.txt
```

Ensure the processed catalogue, product images and FAISS artifacts are available. CPU dependency resolution was validated on Linux; compatibility may vary across operating systems.

### 3. Configure the Gemini API key

Obtain an API key from [Google AI Studio](https://aistudio.google.com/app/apikey) and create `.streamlit/secrets.toml`:

```toml
GEMINI_API_KEY = "your-api-key"
```

Alternatively, set the `GEMINI_API_KEY` environment variable.

The API key is optional for product retrieval and required only for AI recommendations. Never commit API keys to GitHub.

### 4. Run the application

```bash
python -m streamlit run streamlit_app.py
```

The first search may require downloading the pretrained CLIP model.

## Reproducibility

The complete development workflow, including preprocessing, embedding generation, FAISS indexing, multimodal retrieval, RAG integration and evaluation, is available in the [notebooks](notebooks/) directory.

The notebook was developed in Google Colab. Google Drive paths and secret configurations may require adaptation before execution.

## Limitations and Future Scope

- Limited catalogue size and low-resolution source images.
- Manual metadata filtering.
- No real-time pricing, ratings or product availability.
- Preliminary evaluation on a limited set of queries.
- Production-scale memory usage and concurrency remain unbenchmarked.

Future enhancements include catalogue expansion, automatic attribute extraction, personalized recommendations, domain-specific retrieval optimization and larger-scale evaluation.

## Dataset Licence

The source dataset is listed under the MIT licence on Kaggle. Applicable original copyright and licence notices must be retained.

Original product images, brand names and trademarks remain subject to their respective rights. Separate third-party image rights have not been independently verified.

See [DATA_LICENSE.md](DATA_LICENSE.md) for dataset attribution and licence details.

## Author

**Sivaranjani G**

B.Tech – Computer Science and Business Systems

[GitHub](https://github.com/SivaranjaniGanapathy) | [LinkedIn](https://www.linkedin.com/in/sivaranjani-ganapathy-95b5a6300)
