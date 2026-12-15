# VisionFind

Multimodal AI fashion product discovery using CLIP, FAISS and Gemini-powered retrieval-augmented generation (RAG).

## Overview

VisionFind enables users to discover fashion products using natural language, reference images or a combination of both. A sampled catalogue of 1,000 products includes 400 apparel items, 300 accessories and 300 footwear items. The Streamlit interface provides product cards, similarity scores, optional AI recommendations and an evaluation dashboard.

## Features

- Text-to-image and image-to-image semantic retrieval.
- Combined search with adjustable image/text embedding weights.
- Manual category, gender, colour and product type filters.
- Optional catalogue-grounded recommendations using Gemini.
- Search remains available when the Gemini API key is missing or generation fails.

## Architecture

```mermaid
flowchart TD
    A[Text or reference image] --> B[CLIP ViT-B/32]
    B --> C[Normalized 512-dimensional query embedding]
    C --> D[FAISS image index - inner product]
    D --> E[Metadata filters and top-k selection]
    E --> F[Product cards]
    E --> G[Catalogue context]
    G --> H[Gemini recommendations]
```

Combined search uses a normalized weighted sum of image and text embeddings. Both image and text indexes are stored, but the implemented search modes query the image index. Gemini receives textual catalogue context, not the uploaded image.

## Technology stack

Python, Streamlit, Sentence Transformers (CLIP ViT-B/32), FAISS IndexFlatIP, NumPy, Pandas, Pillow and Google Gen AI SDK (`gemini-3.5-flash-lite`).

## Evaluation

| Search method | Precision@5 | Recall@5 | MRR@5 |
|---|---:|---:|---:|
| Baseline text | 52.86% | 31.73% | 0.7167 |
| Filtered text | 94.29% | 56.19% | 1.0000 |
| Image search | 60.00% | 12.36% | 0.8133 |
| Baseline combined | 28.00% | 17.47% | 0.5500 |
| Filtered combined | 88.00% | 60.67% | 1.0000 |

Text evaluation used 14 queries with relevant products, image evaluation used 15 reference images, and combined evaluation used five queries. Image relevance was based on article type; combined relevance used catalogue attributes, not independently judged style preservation. Filtering enforces the same attributes used to define relevance and does not improve CLIP itself. Precision@5 uses a fixed denominator of five even when fewer relevant items exist.

Five RAG tests returned 15 valid product references and no invalid IDs (100% ID groundedness); average response time was 0.97 seconds in Colab. This is not a guarantee of factual accuracy or production latency. Full reports are in `evaluation/`.

![Retrieval comparison](evaluation/retrieval_comparison.png)

## Run locally

Use Python 3.13 on a compatible platform (CPU dependency resolution was checked on Linux in Colab).

```bash
python -m pip install -r requirements.txt
python -m streamlit run streamlit_app.py
```

The first search downloads the pretrained CLIP model and requires sufficient RAM and internet access. For optional AI recommendations, create `.streamlit/secrets.toml` locally:

```toml
GEMINI_API_KEY = "your-key-here"
```

Never commit this file. An environment variable of the same name is also supported.

## Repository structure

```text
app/                 Reusable Python backend
artifacts/           Embeddings, FAISS indexes and product IDs
data/processed/      Catalogue and images (local deployment bundle)
evaluation/          Evaluation reports and chart
notebooks/           Complete Colab development notebook
.streamlit/          Streamlit theme configuration
streamlit_app.py     Application entry point
requirements.txt     CPU deployment dependencies
```

## Dataset and reproducibility

Source: [Fashion Product Images (Small), Param Aggarwal](https://www.kaggle.com/datasets/paramaggarwal/fashion-product-images-small). See [DATA_LICENSE.md](DATA_LICENSE.md) before redistribution. The notebook contains the original download, sampling, preprocessing, indexing and evaluation workflow; it uses Google Drive paths and Colab secrets. Outputs have been cleared for publication. Review the notebook before running it, especially its deployment cells.

## Deployment status and limitations

Backend tests and initial Streamlit runtime tests passed in Colab. Public cloud deployment and browser-based upload tests are pending. The catalogue is small, images are low resolution, filters are manual, and prices, ratings and availability are not supplied. Evaluation is preliminary. Cloud memory requirements remain unverified.

## Author

Sivaranjani G — B.Tech Computer Science and Business Systems.
