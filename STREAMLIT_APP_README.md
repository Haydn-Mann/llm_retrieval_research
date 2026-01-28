# 🌿 TNFD Document Chat - Streamlit App

A chat interface for querying TNFD documents using the enhanced RAG pipeline with 86.7% Recall@5.

## Features

- **💬 Chat Interface**: Natural conversation with your documents
- **🔍 Enhanced RAG Pipeline**: 7-step retrieval process for maximum accuracy
- **📚 Proper Citations**: Every answer includes [Source N] citations
- **🎯 High Confidence**: 98.4% retriever agreement on results
- **⚡ Fast**: Typical queries in ~1.3 seconds

## Quick Start

### 1. Ensure Dependencies are Installed

All dependencies should already be installed from `requirements.txt`. If not:

```bash
cd /Users/haydn/Documents/Research/llm_retrieval_research
source venv/bin/activate
pip install streamlit
```

### 2. Verify Environment Variables

Make sure your `.env` file contains:

```bash
GOOGLE_API_KEY=your_gemini_api_key_here
```

### 3. Run the App

```bash
streamlit run app.py
```

The app will open in your browser at `http://localhost:8501`

## How to Use

### Basic Chat

1. Type your question in the chat input at the bottom
2. Wait for the system to:
   - Expand your query
   - Search 224 chunks using hybrid BM25+Dense retrieval
   - Rerank with cross-encoder
   - Map to parent chunks for context
   - Generate answer with Gemini
3. View the answer with inline `[Source N]` citations
4. Click "📚 View Sources" to see the full source text

### Example Questions

Try asking:

- "What is TNFD and what are its main recommendations?"
- "How should companies assess nature-related risks?"
- "What are the four pillars of TNFD disclosure?"
- "How does TNFD relate to TCFD?"
- "What metrics should be disclosed for biodiversity?"

### Understanding Citations

Citations appear as `[Source N]` in the answer:

```
TNFD recommends four pillars of disclosure [Source 1]:
1. Governance [Source 1]
2. Strategy [Source 2]
3. Risk Management [Source 1]
4. Metrics and Targets [Source 3]
```

Click "📚 View Sources" to see:
- **Section**: Where in the document the information came from
- **Confidence**: HIGH (found by both BM25 and Dense) or MEDIUM
- **Score**: Relevance score from cross-encoder reranker
- **Full Text**: The complete parent chunk (1200 tokens)

## System Architecture

```
User Query
    ↓
1. Query Expansion (Gemini) - Generate 3 semantic variants
    ↓
2. Hybrid Retrieval - BM25 + Dense on 224 child chunks
    ↓
3. RRF Fusion - Weighted combination (BM25: 1.0, Dense: 1.2)
    ↓
4. Cross-Encoder Reranking - Precise relevance scoring (top 20 → top 5)
    ↓
5. Parent Mapping - Replace 400-token children with 1200-token parents
    ↓
6. Answer Generation (Gemini) - Create answer with citations
    ↓
Response with Sources
```

## Performance Metrics

The system achieves:

| Metric | Score | Description |
|--------|-------|-------------|
| **Recall@5** | 86.7% | % of relevant keywords found in top 5 results |
| **MRR@5** | 96.0% | Mean reciprocal rank of first relevant result |
| **Confidence** | 98.4% | % of results found by both retrievers |
| **Latency** | 1.3s | Average query processing time |

## Sidebar Information

The sidebar shows:

### System Information
- **Child Chunks**: 224 (400 tokens each, used for retrieval)
- **Parent Chunks**: 103 (1200 tokens each, used for generation)

### Retrieval Pipeline
Shows the 5-step process being used

### Performance
Displays the benchmark metrics

### Clear Chat History
Button to reset the conversation

## Technical Details

### Models Used

1. **Embedding Model**: `sentence-transformers/all-MiniLM-L6-v2`
   - 384-dimensional embeddings
   - Used for dense retrieval

2. **Cross-Encoder**: `cross-encoder/ms-marco-MiniLM-L6-v2`
   - Used for reranking top candidates
   - Provides precise relevance scores

3. **LLM**: `gemini-2.0-flash`
   - Used for query expansion
   - Used for answer generation with citations

### Caching

The app uses `@st.cache_resource` to cache:
- Document chunks (loaded once)
- Embedding model (loaded once)
- Cross-encoder model (loaded once)
- BM25 index (built once)
- FAISS index (built once)

This means the first query is slower (~10s) but subsequent queries are fast (~1.3s).

## Troubleshooting

### App Won't Start

```bash
# Check if streamlit is installed
pip list | grep streamlit

# If not, install it
pip install streamlit
```

### No Markdown File Found

```bash
# Run notebook 01 first to generate the markdown
cd notebooks
jupyter execute 01_ingest_pdf_to_markdown.ipynb
```

### GOOGLE_API_KEY Error

Make sure your `.env` file exists and contains:

```bash
GOOGLE_API_KEY=your_actual_key_here
```

### Slow Performance

First query is slower (~10s) because it:
1. Loads the document
2. Creates chunks
3. Loads embedding model
4. Loads cross-encoder
5. Builds BM25 index
6. Builds FAISS index

Subsequent queries are cached and fast (~1.3s).

### Import Errors

Make sure all dependencies are installed:

```bash
pip install -r requirements.txt
```

Specific packages needed:
- `streamlit`
- `sentence-transformers`
- `faiss-cpu`
- `rank-bm25`
- `google-genai`
- `tiktoken`
- `nltk`
- `python-dotenv`

## Advanced Usage

### Adjusting Number of Results

In `app.py`, modify the `top_k` parameter:

```python
retrieval_results = retrieve_with_context(
    query=prompt,
    ...,
    top_k=5,  # Change to 3, 7, 10, etc.
)
```

### Adjusting Query Variants

Modify `num_variants`:

```python
retrieval_results = retrieve_with_context(
    query=prompt,
    ...,
    num_variants=3,  # Change to 2, 4, 5, etc.
)
```

### Using Different LLM Temperature

In the `generate_answer_with_citations` function:

```python
config=types.GenerateContentConfig(
    temperature=0.3,  # Lower = more factual, Higher = more creative
    max_output_tokens=1000
)
```

## Citation Best Practices

The app follows academic citation standards:

1. **Inline Citations**: Every claim is cited immediately `[Source N]`
2. **Source Transparency**: Full source text available for verification
3. **Confidence Scores**: Shows retrieval confidence (HIGH/MEDIUM)
4. **Section Attribution**: Shows which document section the info came from
5. **Relevance Scores**: Cross-encoder scores show how relevant the source is

This allows users to:
- ✅ Verify every claim in the answer
- ✅ Explore sources in more depth
- ✅ Trust the information (high confidence scores)
- ✅ Understand context (section paths)

## Development

### Project Structure

```
llm_retrieval_research/
├── app.py                      # Streamlit application
├── data/
│   └── derived/
│       └── *.md                # Processed markdown (from notebook 01)
├── notebooks/
│   ├── 01_ingest_pdf_to_markdown.ipynb
│   ├── 07_enhanced_accuracy_pipeline.ipynb
│   └── ...
├── .env                        # API keys (not in git)
├── requirements.txt            # Python dependencies
└── ENHANCED_RAG_PIPELINE_REPORT.md
```

### Making Changes

1. Modify `app.py`
2. Save the file
3. Streamlit will auto-reload

### Deployment Options

**Local Only** (current):
- Run `streamlit run app.py`
- Access at `http://localhost:8501`

**Streamlit Cloud** (public):
1. Push code to GitHub
2. Connect repository at https://share.streamlit.io
3. Add `GOOGLE_API_KEY` to secrets
4. Deploy

**Docker** (for production):
```dockerfile
FROM python:3.11
WORKDIR /app
COPY requirements.txt .
RUN pip install -r requirements.txt
COPY . .
CMD streamlit run app.py --server.port 8501
```

## License & Credits

- **Enhanced RAG Pipeline**: Built using best practices from research papers
- **TNFD Data**: Taskforce on Nature-related Financial Disclosures
- **Models**: Sentence Transformers, Google Gemini
- **Framework**: Streamlit

## Support

For issues or questions:
1. Check this README
2. Review `ENHANCED_RAG_PIPELINE_REPORT.md` for technical details
3. Check notebook `07_enhanced_accuracy_pipeline.ipynb` for the pipeline implementation

---

**Enjoy chatting with your documents! 🌿**
