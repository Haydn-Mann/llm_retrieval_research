# RAG Sandbox - Retrieval & Grounding Evaluation

A modular, testable RAG (Retrieval-Augmented Generation) sandbox for pre-sales exploration. Designed to prove feasibility and measure retrieval/grounding accuracy quickly.

## 🎯 Goals

- **Measure retrieval quality** across different techniques
- **Compare chunking strategies** for document structure preservation
- **Evaluate hybrid retrieval** (BM25 + dense embeddings + reranking)
- **Test grounding accuracy** of generated answers

## 📁 Project Structure

```
llm_retrieval_research/
├── app.py                             # 🌿 Streamlit Chat Application
├── STREAMLIT_APP_README.md            # How to use the chat app
├── ENHANCED_RAG_PIPELINE_REPORT.md    # Technical deep dive report
├── notebooks/
│   ├── 00_setup.ipynb                 # Environment setup & dependency check
│   ├── 01_ingest_pdf_to_markdown.ipynb # PDF → Markdown conversion
│   ├── 02_chunking_variants.ipynb      # 3 chunking strategies
│   ├── 03_retrieval_baselines.ipynb    # BM25, Dense, Hybrid retrieval
│   ├── 04_reranking.ipynb              # Cross-encoder reranking
│   ├── 05_query_expansion_and_multiquery.ipynb # Query expansion
│   ├── 06_combined_stack_eval.ipynb    # Full pipeline evaluation
│   └── 07_enhanced_accuracy_pipeline.ipynb # Enhanced pipeline (86.7% recall)
├── data/
│   ├── input/                          # Place your PDF here
│   ├── derived/                        # Generated: markdown, chunks, indices
│   └── pdfs/                           # Example PDFs (TNFD documents)
├── eval/
│   ├── questions.json                  # Evaluation questions
│   ├── results.csv                     # Generated: evaluation metrics
│   └── complete_evaluation_report.json # Full evaluation results
├── requirements.txt                    # Python dependencies
├── .env.example                        # Environment template
└── README.md                           # This file
```

## 💬 Chat with Your Documents (NEW!)

**The fastest way to experience the enhanced RAG pipeline:**

```bash
# Make sure you're in the project directory with venv activated
streamlit run app.py
```

This launches a chat interface where you can:
- Ask natural language questions about TNFD documents
- Get answers with proper `[Source N]` citations
- View source text with confidence scores
- Experience the full 7-step enhanced pipeline

See `STREAMLIT_APP_README.md` for detailed documentation.

**Example questions to try:**
- "What is TNFD and what are its main recommendations?"
- "How should companies assess nature-related risks?"
- "What are the four pillars of disclosure?"

---

## 🚀 Quick Start (Development)

### 1. Create Virtual Environment

```bash
cd /Users/haydn/Documents/Research/llm_retrieval_research

# Create venv with Python 3.11+
python3.11 -m venv venv

# Activate (macOS/Linux)
source venv/bin/activate

# Or on Windows
# venv\Scripts\activate
```

### 2. Install Dependencies

```bash
pip install --upgrade pip
pip install -r requirements.txt

# Download NLTK data (required for tokenisation)
python -c "import nltk; nltk.download('punkt'); nltk.download('stopwords'); nltk.download('punkt_tab')"
```

### 3. Configure Environment

```bash
# Copy environment template
cp .env.example .env

# Edit .env with your Google API key (optional - for Gemini features)
# If no API key: BM25-only retrieval still works
```

### 4. Add Your PDF

Place a PDF in `data/input/` or use one of the example PDFs:

```bash
# Option 1: Copy an existing PDF
cp data/pdfs/core_recommendations/Recommendations-of-the-Taskforce-on-Nature-related-Financial-Disclosures.pdf data/input/

# Option 2: Add your own PDF
cp /path/to/your/document.pdf data/input/
```

### 5. Run Notebooks in Order

```bash
# Start Jupyter
jupyter notebook notebooks/

# Run notebooks in sequence:
# 00_setup.ipynb        → Verify environment
# 01_ingest_pdf_to_markdown.ipynb → Convert PDF
# 02_chunking_variants.ipynb → Create chunks
# 03_retrieval_baselines.ipynb → Test retrieval
# 04_reranking.ipynb    → Add reranking
# 05_query_expansion_and_multiquery.ipynb → Query expansion
# 06_combined_stack_eval.ipynb → Full evaluation
```

## 📊 Technique Matrix

### A. Ingestion
- PDF → Markdown using PyMuPDF4LLM
- Structure-aware header detection
- Plain text extraction

### B. Chunking Variants
| Variant | Description |
|---------|-------------|
| **Naive Fixed** | Token-based with overlap (baseline) |
| **Structure-Aware** | Split by Markdown headings, then size-limit |
| **Contextual** | Prepend context header (doc title + heading path) |

### C. Retrieval Methods
| Method | Description |
|--------|-------------|
| **BM25** | Sparse retrieval baseline (no API key needed) |
| **Dense** | Embedding similarity (local or Gemini) |
| **Hybrid** | BM25 + Dense with RRF fusion |

### D. Reranking
- Cross-encoder reranking (ms-marco-MiniLM-L6-v2)
- Configurable top-N candidates

### E. Query Expansion
- Single query rewrite (LLM or heuristic)
- Multi-query generation (3-5 variants)
- Result merging with deduplication

## 🔧 Configuration

### Offline Mode (No API Key)
Set in `.env`:
```bash
EMBEDDING_PROVIDER=local
ENABLE_LLM_GENERATION=false
```
This uses:
- Local sentence-transformers embeddings
- BM25-only retrieval
- No answer generation (retrieval-only)

### Full Mode (With Gemini API)
Set in `.env`:
```bash
GOOGLE_API_KEY=your_key_here
EMBEDDING_PROVIDER=gemini  # or "local" for cost savings
ENABLE_LLM_GENERATION=true
```

## 📈 Results & Achievements

### Enhanced Pipeline Performance (Notebook 07)

Our enhanced RAG pipeline achieves **state-of-the-art retrieval accuracy**:

| Metric | Score | Baseline | Improvement |
|--------|-------|----------|-------------|
| **Recall@5** | **86.7%** | 78.4% (BM25) | **+8.3 pp** |
| **MRR@5** | **96.0%** | 87.0% (BM25) | **+9.0 pp** |
| **Confidence** | **98.4%** | N/A | High agreement |
| **Latency** | 1,267ms | 0.7ms | Optimized for accuracy |

**Key Innovations:**
1. **Hierarchical Chunking**: 400-token children for retrieval, 1200-token parents for generation
2. **Weighted Hybrid Fusion**: BM25 + Dense with optimized RRF weights
3. **Query Expansion**: LLM-generated semantic variants
4. **Simplified Architecture**: 2 retrievers (not 4) for better performance

📄 See `ENHANCED_RAG_PIPELINE_REPORT.md` for complete technical analysis.

---

## 📊 Evaluation Metrics

| Metric | Description |
|--------|-------------|
| **Recall@k** | % of expected keywords in top-k results |
| **MRR@k** | Mean Reciprocal Rank (keyword-based proxy) |
| **Precision** | Reranker score distribution analysis |
| **Grounding Rate** | % of answers with cited evidence |

## 🧪 Checkpoints

Each notebook ends with a checkpoint that prints pass/fail indicators:

- ✅ **Notebook 01**: Markdown generated with basic stats
- ✅ **Notebook 02**: Chunk counts, avg tokens, heading coverage
- ✅ **Notebook 03**: Top-5 evidence for 5 sample queries per method
- ✅ **Notebook 04**: Reranking changes ordering for 3+ queries
- ✅ **Notebook 05**: Query expansion improves recall for 3+ queries
- ✅ **Notebook 06**: Full eval summary table

## 📝 Notes

- **Reproducibility**: All artefacts saved to `data/derived/`
- **Timing**: Each technique logs latency for feasibility assessment
- **Modularity**: Notebooks can be run independently after initial setup

## 🤝 Contributing

This is a pre-sales exploration sandbox. Feel free to:
- Add new chunking strategies
- Implement additional retrieval methods
- Extend the evaluation harness

---

*Built for rapid RAG feasibility testing*
