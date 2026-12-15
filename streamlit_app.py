
import os
import time

import streamlit as st
import pandas as pd

from PIL import Image, ImageOps
from html import escape

from app import backend


# ==================================================
# 1. PAGE CONFIGURATION
# ==================================================

st.set_page_config(
    page_title="VisionFind | AI Fashion Discovery",
    page_icon="VF",
    layout="wide",
    initial_sidebar_state="collapsed"
)


# ==================================================
# 2. CUSTOM CSS
# ==================================================

st.markdown("""
<style>

.stApp {
    background-color: #F7F7F2;
}

.block-container {
    max-width: 1250px;
    padding-top: 2rem;
    padding-bottom: 3rem;
}

h1, h2, h3 {
    color: #183C30 !important;
}

.hero {
    text-align: center;
    padding: 45px 20px;
    background: linear-gradient(
        135deg, #E5EDE5, #F7F7F2
    );
    border-radius: 20px;
    margin-bottom: 25px;
}

.hero-label {
    color: #547361;
    font-size: 12px;
    font-weight: 600;
    letter-spacing: 3px;
}

.hero-title {
    font-size: clamp(30px, 5vw, 48px);
    font-weight: 750;
    color: #183C30;
    margin: 15px 0;
    letter-spacing: -1.5px;
}

.hero-description {
    color: #65746A;
    font-size: 17px;
}

.brand {
    font-size: 30px;
    font-weight: 800;
    color: #183C30;
    letter-spacing: -1px;
}

.brand-caption {
    color: #65746A;
    font-size: 12px;
    letter-spacing: 1.5px;
}

.product-name {
    font-size: 15px;
    font-weight: 650;
    color: #183C30;
    min-height: 65px;
    line-height: 1.5;
}

.product-meta {
    font-size: 12px;
    color: #65746A;
    margin-bottom: 8px;
}

.score {
    display: inline-block;
    background-color: #DCE8DF;
    color: #183C30;
    border-radius: 20px;
    padding: 5px 12px;
    font-size: 12px;
    font-weight: 600;
}

.ai-heading {
    background-color: #DCE8DF;
    padding: 18px;
    border-radius: 12px;
    color: #183C30;
    font-size: 20px;
    font-weight: 650;
    margin-top: 20px;
    margin-bottom: 15px;
}

div.stButton > button {
    background-color: #183C30;
    color: white;
    border: none;
    border-radius: 10px;
    min-height: 45px;
    font-weight: 600;
}

div.stButton > button:hover {
    background-color: #285C49;
    color: white;
}

div[data-testid="stMetric"] {
    background-color: white;
    padding: 18px;
    border: 1px solid #E0E7DF;
    border-radius: 12px;
}

div[data-testid="stVerticalBlockBorderWrapper"] {
    background-color: white;
    border-radius: 15px;
}

.footer {
    text-align: center;
    color: #65746A;
    font-size: 12px;
    padding: 30px 0 10px;
}

</style>
""", unsafe_allow_html=True)


# ==================================================
# 3. LOAD CATALOGUE AND API KEY
# ==================================================

@st.cache_data
def load_catalogue():
    return backend.get_catalogue()


catalogue = load_catalogue()


def get_api_key():

    try:
        return st.secrets.get(
            "GEMINI_API_KEY"
        ) or os.getenv("GEMINI_API_KEY")

    except Exception:
        return os.getenv("GEMINI_API_KEY")


api_key = get_api_key()


# ==================================================
# 4. SESSION STATE
# ==================================================

if "search_results" not in st.session_state:
    st.session_state.search_results = None

if "search_mode" not in st.session_state:
    st.session_state.search_mode = None

if "search_query" not in st.session_state:
    st.session_state.search_query = None

if "search_time" not in st.session_state:
    st.session_state.search_time = None

if "ai_answer" not in st.session_state:
    st.session_state.ai_answer = None


# ==================================================
# 5. HELPER FUNCTIONS
# ==================================================

def get_options(data, column):

    return ["All"] + sorted(
        data[column]
        .dropna()
        .astype(str)
        .unique()
        .tolist()
    )


def selected_filter(value):

    return None if value == "All" else value


def prepare_product_image(filename):

    image_path = backend.get_image_path(filename)

    with Image.open(image_path) as source:

        image = source.convert("RGB")

        image.thumbnail((240, 240))

        canvas = Image.new(
            "RGB",
            (260, 280),
            "white"
        )

        x = (260 - image.width) // 2
        y = (280 - image.height) // 2

        canvas.paste(image, (x, y))

    return canvas


def show_product_cards(results):

    columns = st.columns(3)

    for i, (_, row) in enumerate(
        results.iterrows()
    ):

        with columns[i % 3]:

            with st.container(border=True):

                try:

                    product_image = (
                        prepare_product_image(
                            row["image_filename"]
                        )
                    )

                    st.image(
                        product_image,
                        width="stretch"
                    )

                except Exception:

                    st.caption(
                        "Product image unavailable"
                    )

                name = escape(
                    str(row["productDisplayName"])
                )

                colour = escape(
                    str(row["baseColour"])
                )

                gender = escape(
                    str(row["gender"])
                )

                article = escape(
                    str(row["articleType"])
                )

                st.markdown(
                    f"""
                    <div class="product-name">
                        {name}
                    </div>

                    <div class="product-meta">
                        {gender} · {colour} · {article}
                    </div>

                    <span class="score">
                        Similarity:
                        {row['similarity_score']:.4f}
                    </span>
                    """,
                    unsafe_allow_html=True
                )

                st.caption(
                    f"Product ID: {row['id']}"
                )


# ==================================================
# 6. HEADER AND NAVIGATION
# ==================================================

left, right = st.columns([3, 2])

with left:

    st.markdown("""
    <div class="brand">VisionFind.</div>
    <div class="brand-caption">
        AI FASHION DISCOVERY
    </div>
    """, unsafe_allow_html=True)

with right:

    page = st.radio(
        "Navigation",
        ["Discover", "About & Performance"],
        horizontal=True,
        label_visibility="collapsed"
    )

st.divider()


# ==================================================
# 7. DISCOVER PAGE
# ==================================================

if page == "Discover":

    st.markdown("""
    <div class="hero">

        <div class="hero-label">
            INTELLIGENT FASHION DISCOVERY
        </div>

        <div class="hero-title">
            Find what you imagine.
        </div>

        <div class="hero-description">
            One image. A few words.
            A world of possibilities.
        </div>

    </div>
    """, unsafe_allow_html=True)

    m1, m2, m3 = st.columns(3)

    m1.metric("Catalogue Products", "1,000")
    m2.metric("Search Modes", "3")
    m3.metric("Embedding Dimensions", "512")

    st.markdown("### Discover products")

    mode = st.radio(
        "Choose your search mode",
        [
            "Text Search",
            "Image Search",
            "Combined Search"
        ],
        horizontal=True
    )

    query = None
    uploaded_image = None
    alpha = 0.5

    # ----------------------------------------------
    # SEARCH INPUTS
    # ----------------------------------------------

    if mode in [
        "Text Search",
        "Combined Search"
    ]:

        query = st.text_input(
            "Describe the product",
            placeholder=(
                "e.g. Women's brown handbag "
                "or men's black formal shoes"
            )
        )

    if mode in [
        "Image Search",
        "Combined Search"
    ]:

        uploaded_file = st.file_uploader(
            "Upload a reference image",
            type=["jpg", "jpeg", "png", "webp"]
        )

        if uploaded_file is not None:

            try:

                with Image.open(uploaded_file) as source:

                    uploaded_image = (
                        ImageOps.exif_transpose(source)
                        .convert("RGB")
                    )

                    uploaded_image.thumbnail(
                        (1024, 1024)
                    )

                st.image(
                    uploaded_image,
                    caption="Your reference image",
                    width=220
                )

            except Exception:

                st.error(
                    "Unable to open this image."
                )

    if mode == "Combined Search":

        alpha = st.slider(
            "Image preference",
            min_value=0.0,
            max_value=1.0,
            value=0.5,
            step=0.1,
            help=(
                "0 = text only, "
                "1 = image only"
            )
        )

        st.caption(
            f"{alpha * 100:.0f}% image preference · "
            f"{(1 - alpha) * 100:.0f}% text preference"
        )

    # ----------------------------------------------
    # METADATA FILTERS
    # ----------------------------------------------

    with st.expander(
        "Refine your search",
        expanded=True
    ):

        f1, f2, f3, f4 = st.columns(4)

        with f1:

            category = st.selectbox(
                "Category",
                get_options(
                    catalogue,
                    "masterCategory"
                )
            )

        available_products = catalogue.copy()

        if category != "All":

            available_products = available_products[
                available_products["masterCategory"]
                == category
            ]

        with f2:

            gender = st.selectbox(
                "Gender",
                get_options(
                    available_products,
                    "gender"
                )
            )

        if gender != "All":

            available_products = available_products[
                available_products["gender"]
                == gender
            ]

        with f3:

            colour = st.selectbox(
                "Colour",
                get_options(
                    available_products,
                    "baseColour"
                )
            )

        if colour != "All":

            available_products = available_products[
                available_products["baseColour"]
                == colour
            ]

        with f4:

            article_type = st.selectbox(
                "Product type",
                get_options(
                    available_products,
                    "articleType"
                )
            )

        top_k = st.slider(
            "Number of results",
            min_value=3,
            max_value=12,
            value=6
        )

    # ----------------------------------------------
    # EXECUTE SEARCH
    # ----------------------------------------------

    search_clicked = st.button(
        "Discover Products",
        width="stretch"
    )

    if search_clicked:

        st.session_state.search_results = None
        st.session_state.ai_answer = None

        valid_input = True

        if mode in [
            "Text Search",
            "Combined Search"
        ] and not (query and query.strip()):

            st.warning(
                "Please enter a product description."
            )

            valid_input = False

        if mode in [
            "Image Search",
            "Combined Search"
        ] and uploaded_image is None:

            st.warning(
                "Please upload a reference image."
            )

            valid_input = False

        if valid_input:

            try:

                with st.spinner(
                    "Finding your best matches..."
                ):

                    start = time.perf_counter()

                    results, search_mode = (
                        backend.retrieve_products(
                            query=query,
                            image=uploaded_image,
                            alpha=alpha,
                            category=selected_filter(
                                category
                            ),
                            gender=selected_filter(
                                gender
                            ),
                            colour=selected_filter(
                                colour
                            ),
                            article_type=selected_filter(
                                article_type
                            ),
                            top_k=top_k
                        )
                    )

                    elapsed = (
                        time.perf_counter() - start
                    )

                st.session_state.search_results = results
                st.session_state.search_mode = search_mode
                st.session_state.search_query = query
                st.session_state.search_time = elapsed

            except Exception as error:

                st.error(
                    f"Search failed: {error}"
                )

    # ----------------------------------------------
    # DISPLAY SEARCH RESULTS
    # ----------------------------------------------

    results = st.session_state.search_results

    if results is not None:

        st.divider()

        if results.empty:

            st.info(
                "No matching products found. "
                "Try changing your search or filters."
            )

        else:

            st.markdown("### Your product matches")

            st.caption(
                f"{len(results)} products · "
                f"{st.session_state.search_mode} · "
                f"{st.session_state.search_time:.2f}s"
            )

            show_product_cards(results)

            st.caption(
                "Similarity scores indicate embedding "
                "similarity, not prediction accuracy "
                "or probability."
            )

            # --------------------------------------
            # AI RECOMMENDATIONS
            # --------------------------------------

            st.markdown("""
            <div class="ai-heading">
                AI-powered recommendations
            </div>
            """, unsafe_allow_html=True)

            st.write(
                "Get personalized recommendations "
                "based on your retrieved products."
            )

            if st.button(
                "Generate AI Recommendations",
                width="stretch"
            ):

                with st.spinner(
                    "Preparing your recommendations..."
                ):

                    st.session_state.ai_answer = (
                        backend.generate_recommendation(
                            results,
                            query=(
                                st.session_state.search_query
                            ),
                            api_key=api_key
                        )
                    )

            if st.session_state.ai_answer:

                with st.container(border=True):

                    st.markdown(
                        st.session_state.ai_answer
                    )

                st.caption(
                    "Generated using Gemini and "
                    "retrieved catalogue information."
                )

    else:

        st.markdown("### Explore the catalogue")

        st.caption(
            "A selection of products available "
            "in VisionFind."
        )

        preview = catalogue.sample(
            6,
            random_state=42
        ).reset_index(drop=True)

        preview_columns = st.columns(3)

        for i, (_, row) in enumerate(
            preview.iterrows()
        ):

            with preview_columns[i % 3]:

                with st.container(border=True):

                    try:

                        st.image(
                            prepare_product_image(
                                row["image_filename"]
                            ),
                            width="stretch"
                        )

                    except Exception:

                        st.caption(
                            "Image unavailable"
                        )

                    st.markdown(
                        f"**{row['productDisplayName']}**"
                    )

                    st.caption(
                        f"{row['masterCategory']} · "
                        f"{row['baseColour']}"
                    )


# ==================================================
# 8. ABOUT AND PERFORMANCE PAGE
# ==================================================

else:

    st.markdown("# Behind VisionFind")

    st.write(
        """
        VisionFind is a multimodal AI fashion
        product discovery system that combines
        natural language search, visual similarity
        and retrieval-augmented generation.
        """
    )

    st.markdown("### System architecture")

    st.code(
        """
Text Query / Reference Image
            |
       CLIP ViT-B/32
            |
  512-Dimensional Embeddings
            |
  FAISS Similarity Retrieval
            |
     Metadata Filtering
            |
     Retrieved Products
            |
     Context Construction
            |
      Gemini Generation
            |
   Grounded Recommendations
        """,
        language=None
    )

    st.markdown("### Technology stack")

    tech = pd.DataFrame({
        "Component": [
            "Multimodal embeddings",
            "Vector search",
            "Generative AI",
            "Backend",
            "Frontend",
            "Data processing"
        ],
        "Technology": [
            "CLIP ViT-B/32",
            "FAISS IndexFlatIP",
            "Gemini 3.5 Flash Lite",
            "Python",
            "Streamlit",
            "Pandas and NumPy"
        ]
    })

    st.dataframe(
        tech,
        hide_index=True,
        width="stretch"
    )

    st.markdown("### Evaluation results")

    a, b, c = st.columns(3)

    a.metric(
        "Text Precision@5",
        "94.29%",
        "+41.43 pp"
    )

    b.metric(
        "Combined Precision@5",
        "88.00%",
        "+60.00 pp"
    )

    c.metric(
        "Product ID Groundedness",
        "100%"
    )

    performance = pd.DataFrame({
        "Search Method": [
            "Baseline Text",
            "Filtered Text",
            "Image Search",
            "Baseline Combined",
            "Filtered Combined"
        ],
        "Precision@5": [
            0.5286,
            0.9429,
            0.6000,
            0.2800,
            0.8800
        ],
        "Recall@5": [
            0.3173,
            0.5619,
            0.1236,
            0.1747,
            0.6067
        ],
        "MRR@5": [
            0.7167,
            1.0000,
            0.8133,
            0.5500,
            1.0000
        ]
    })

    st.dataframe(
        performance,
        hide_index=True,
        width="stretch"
    )

    st.bar_chart(
        performance.set_index(
            "Search Method"
        )[["Precision@5", "Recall@5"]]
    )

    st.markdown("### Evaluation methodology")

    st.write(
        """
        - Text retrieval: 14 positive test queries.
        - Image retrieval: 15 reference images.
        - Combined retrieval: 5 multimodal queries.
        - RAG evaluation: 5 queries with 15 valid
          generated product references.
        - Average measured RAG response time:
          0.97 seconds in Colab.
        """
    )

    st.markdown("### Limitations")

    st.write(
        """
        - The catalogue contains 1,000 sampled products.
        - Product images have limited resolution.
        - Prices, ratings and stock availability are
          not included in the dataset.
        - Metadata filters are manually selected.
        - Filtering enforces catalogue attributes;
          it does not improve the underlying CLIP model.
        - Combined evaluation measures attribute
          matching rather than verified style preservation.
        - Product ID groundedness does not guarantee
          that every generated statement is factual.
        - Evaluation results are preliminary and
          based on small test sets.
        """
    )


# ==================================================
# 9. FOOTER
# ==================================================

st.divider()

st.markdown("""
<div class="footer">
    VisionFind · Multimodal AI Fashion Discovery
    <br>
    Built with CLIP, FAISS, Gemini and Streamlit
    <br>
    Developed by Sivaranjani G
</div>
""", unsafe_allow_html=True)
