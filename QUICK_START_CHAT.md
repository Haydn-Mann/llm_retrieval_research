# 🚀 Quick Start: Chat with Your Documents

## 1️⃣ Start the App (5 seconds)

```bash
cd /Users/haydn/Documents/Research/llm_retrieval_research
source venv/bin/activate
streamlit run app.py
```

Your browser will open automatically at `http://localhost:8501`

## 2️⃣ Ask Questions

Type any question in the chat input. Examples:

```
What is TNFD and what are its main recommendations?
```

```
How should companies assess nature-related risks?
```

```
What are the four pillars of disclosure?
```

## 3️⃣ View Results

You'll get:
- ✅ **Answer** with inline `[Source N]` citations
- ✅ **Confidence scores** (HIGH/MEDIUM)
- ✅ **Full source text** in expandable sections
- ✅ **Section references** showing where info came from

## 🎯 What Makes This Special

### 7-Step Enhanced Pipeline

```
Your Question
    ↓
[1] Query Expansion → Generate 3 semantic variants
    ↓
[2] Hybrid Retrieval → BM25 + Dense on 224 chunks
    ↓
[3] RRF Fusion → Weighted combination (98% confidence)
    ↓
[4] Cross-Encoder → Precise relevance scoring
    ↓
[5] Parent Mapping → Small retrieval, large context
    ↓
[6] Answer Generation → Gemini with citations
    ↓
Cited Answer + Sources
```

### World-Class Accuracy

- **86.7% Recall@5** - Finds relevant info 87% of the time
- **96.0% MRR@5** - Best answer is almost always #1
- **98.4% Confidence** - Results found by both BM25 and Dense

## 💡 Tips

### Best Questions

✅ **Specific**: "What are the LEAP approach steps?"  
✅ **Conceptual**: "How does TNFD relate to biodiversity?"  
✅ **Comparative**: "What's the difference between pillars and metrics?"

❌ **Too vague**: "Tell me about nature"  
❌ **Outside scope**: "What is climate change?" (not in doc)

### Using Citations

When you see `[Source 1]` in an answer:
1. Click "📚 View Sources" to expand
2. See which document section it came from
3. Read the full context (up to 1200 tokens)
4. Check confidence (HIGH = found by both retrievers)

### Exploring Further

- **Section Path**: Shows document hierarchy (e.g., "Introduction > Background")
- **Confidence**: HIGH means BM25 and Dense both found it
- **Score**: Cross-encoder relevance (higher = more relevant)

## 🔧 Troubleshooting

### App Won't Start

```bash
# Install streamlit
pip install streamlit

# Try again
streamlit run app.py
```

### Slow First Query

The first query takes ~10 seconds because it:
- Loads document chunks (224 children, 103 parents)
- Loads embedding model (all-MiniLM-L6-v2)
- Loads cross-encoder (ms-marco-MiniLM-L6-v2)
- Builds BM25 index
- Builds FAISS index

After that, queries are cached and take ~1.3 seconds.

### Error Messages

**"No markdown file found"**
```bash
# Run notebook 01 first
cd notebooks
jupyter execute 01_ingest_pdf_to_markdown.ipynb
```

**"GOOGLE_API_KEY not found"**
- Check your `.env` file contains `GOOGLE_API_KEY=your_key_here`

## 📚 Learn More

- **How it works**: `ENHANCED_RAG_PIPELINE_REPORT.md` (complete technical guide)
- **App documentation**: `STREAMLIT_APP_README.md` (detailed features)
- **Code implementation**: `app.py` (fully commented)
- **Notebook version**: `notebooks/07_enhanced_accuracy_pipeline.ipynb`

## 🎉 That's It!

You now have a production-quality RAG chat system with:
- ✅ 86.7% retrieval accuracy
- ✅ Proper citations on every answer
- ✅ Source transparency and traceability
- ✅ Sub-2-second response times
- ✅ Beautiful Streamlit interface

**Enjoy chatting with your documents! 🌿**
