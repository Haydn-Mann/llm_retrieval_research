"""
Enhanced RAG Pipeline - Streamlit Chat Application

A chat interface for querying TNFD documents using the enhanced RAG pipeline
with BM25+Dense hybrid retrieval, reranking, and parent-child chunks.
"""

import streamlit as st
import time
import re
import logging
import os
from pathlib import Path
from typing import List, Dict, Tuple, Optional
from dataclasses import dataclass, asdict
from collections import Counter
from datetime import datetime

import numpy as np
import tiktoken
from nltk.corpus import stopwords
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer, CrossEncoder
import faiss
from dotenv import load_dotenv
from google import genai
from google.genai import types

# ============================================================================
# Logging Setup
# ============================================================================

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# ============================================================================
# Configuration & Setup
# ============================================================================

st.set_page_config(
    page_title="TNFD Document Chat",
    page_icon="🌿",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Load environment
PROJECT_ROOT = Path(__file__).parent
load_dotenv(PROJECT_ROOT / ".env")

GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")
if not GOOGLE_API_KEY:
    st.error("⚠️ GOOGLE_API_KEY not found in .env file")
    st.stop()

# Initialize LLM client
client = genai.Client(api_key=GOOGLE_API_KEY)

# Global tokenizer and stopwords
TOKENIZER = tiktoken.get_encoding("cl100k_base")
STOP_WORDS = set(stopwords.words('english'))

# ============================================================================
# Data Classes
# ============================================================================

@dataclass
class Chunk:
    """Chunk with parent reference for hierarchical retrieval."""
    id: str
    text: str
    token_count: int
    parent_id: Optional[str] = None
    section_path: str = ""
    chunk_type: str = "child"
    
    def to_dict(self) -> Dict:
        return asdict(self)

# ============================================================================
# Chunking Functions
# ============================================================================

def count_tokens(text: str) -> int:
    """Count tokens using tiktoken."""
    return len(TOKENIZER.encode(text))

def split_into_sentences(text: str) -> List[str]:
    """Split text into sentences."""
    sentences = re.split(r'(?<=[.!?])\s+(?=[A-Z])', text)
    return [s.strip() for s in sentences if s.strip() and len(s.strip()) > 10]

def create_chunks_fixed(
    text: str,
    section_path: str,
    chunk_size: int = 400,
    chunk_overlap: int = 80,
    parent_multiplier: int = 3
) -> Tuple[List[Chunk], List[Chunk], Dict[str, str]]:
    """Create hierarchical parent-child chunks."""
    sentences = split_into_sentences(text)
    if not sentences:
        return [], [], {}
    
    child_chunks = []
    current_sentences = []
    current_tokens = 0
    
    for sentence in sentences:
        sentence_tokens = count_tokens(sentence)
        
        if current_tokens + sentence_tokens > chunk_size and current_sentences:
            chunk_text = " ".join(current_sentences)
            child_chunks.append({
                "text": chunk_text,
                "tokens": current_tokens,
                "section": section_path,
            })
            
            overlap_sentences = []
            overlap_tokens = 0
            for s in reversed(current_sentences):
                s_tokens = count_tokens(s)
                if overlap_tokens + s_tokens > chunk_overlap:
                    break
                overlap_sentences.insert(0, s)
                overlap_tokens += s_tokens
            
            current_sentences = overlap_sentences
            current_tokens = overlap_tokens
        
        current_sentences.append(sentence)
        current_tokens += sentence_tokens
    
    if current_sentences:
        chunk_text = " ".join(current_sentences)
        child_chunks.append({
            "text": chunk_text,
            "tokens": count_tokens(chunk_text),
            "section": section_path,
        })
    
    # Create parent chunks
    parent_chunks = []
    child_to_parent = {}
    parent_size = chunk_size * parent_multiplier
    parent_text = ""
    parent_tokens = 0
    parent_children_indices = []
    parent_idx = 0
    
    for child_idx, child in enumerate(child_chunks):
        child_text = child["text"]
        child_tokens = child["tokens"]
        
        if parent_tokens + child_tokens > parent_size and parent_text:
            parent_id = f"parent_{parent_idx:04d}"
            parent_chunks.append({
                "id": parent_id,
                "text": parent_text.strip(),
                "tokens": parent_tokens,
                "section": section_path,
            })
            
            for ci in parent_children_indices:
                child_to_parent[f"child_{ci:04d}"] = parent_id
            
            parent_idx += 1
            parent_text = ""
            parent_tokens = 0
            parent_children_indices = []
        
        parent_text += child_text + " "
        parent_tokens += child_tokens
        parent_children_indices.append(child_idx)
    
    if parent_text:
        parent_id = f"parent_{parent_idx:04d}"
        parent_chunks.append({
            "id": parent_id,
            "text": parent_text.strip(),
            "tokens": parent_tokens,
            "section": section_path,
        })
        for ci in parent_children_indices:
            child_to_parent[f"child_{ci:04d}"] = parent_id
    
    # Convert to Chunk objects
    final_children = []
    for i, c in enumerate(child_chunks):
        child_id = f"child_{i:04d}"
        final_children.append(Chunk(
            id=child_id,
            text=c["text"],
            token_count=c["tokens"],
            parent_id=child_to_parent.get(child_id),
            section_path=c["section"],
            chunk_type="child",
        ))
    
    final_parents = []
    for p in parent_chunks:
        final_parents.append(Chunk(
            id=p["id"],
            text=p["text"],
            token_count=p["tokens"],
            section_path=p["section"],
            chunk_type="parent",
        ))
    
    return final_parents, final_children, child_to_parent

# ============================================================================
# Retrieval Components
# ============================================================================

def preprocess_text(text: str) -> List[str]:
    """Tokenize and remove stopwords for BM25."""
    text = text.lower()
    tokens = re.findall(r'\b[a-z0-9]+\b', text)
    return [t for t in tokens if t not in STOP_WORDS and len(t) > 2]

class HybridRetriever:
    """Simplified hybrid retriever with BM25 + Dense."""
    
    def __init__(self, chunks: List[Chunk], embed_model: SentenceTransformer,
                 bm25_weight: float = 1.0, dense_weight: float = 1.2):
        self.chunks = chunks
        self.chunk_ids = [c.id for c in chunks]
        self.chunk_texts = [c.text for c in chunks]
        self.embed_model = embed_model
        self.bm25_weight = bm25_weight
        self.dense_weight = dense_weight
        
        # Build BM25 index
        self.tokenised = [preprocess_text(t) for t in self.chunk_texts]
        self.bm25 = BM25Okapi(self.tokenised)
        
        # Build dense index
        self.embeddings = embed_model.encode(
            self.chunk_texts,
            show_progress_bar=False,
            convert_to_numpy=True,
            normalize_embeddings=True
        )
        
        self.dimension = embed_model.get_sentence_embedding_dimension()
        self.faiss_index = faiss.IndexFlatIP(self.dimension)
        self.faiss_index.add(self.embeddings.astype('float32'))
    
    def search_hybrid(self, query: str, top_k: int = 10, 
                      queries: List[str] = None, rrf_k: int = 60) -> List[Dict]:
        """Hybrid search with RRF fusion and detailed logging."""
        all_queries = queries if queries else [query]
        logger.info(f"[HYBRID RETRIEVAL] Searching with {len(all_queries)} query variants")
        
        rrf_scores = Counter()
        chunk_data = {}
        retriever_hits = Counter()
        
        bm25_total = 0
        dense_total = 0
        
        for q_idx, q in enumerate(all_queries):
            logger.info(f"[HYBRID RETRIEVAL] Processing query variant {q_idx+1}/{len(all_queries)}")
            
            # BM25 results
            bm25_start = time.time()
            scores = self.bm25.get_scores(preprocess_text(q))
            top_idx = np.argsort(scores)[::-1][:top_k * 2]
            bm25_hits = 0
            for r, i in enumerate(top_idx):
                if scores[i] > 0:
                    cid = self.chunk_ids[i]
                    rrf_scores[cid] += self.bm25_weight * (1.0 / (rrf_k + r + 1))
                    retriever_hits[cid] |= 1
                    if cid not in chunk_data:
                        chunk_data[cid] = {"text": self.chunk_texts[i]}
                    bm25_hits += 1
            bm25_time = time.time() - bm25_start
            bm25_total += bm25_hits
            logger.info(f"[HYBRID RETRIEVAL]   BM25: {bm25_hits} hits in {bm25_time*1000:.0f}ms")
            
            # Dense results
            dense_start = time.time()
            q_emb = self.embed_model.encode([q], normalize_embeddings=True, 
                                           convert_to_numpy=True).astype('float32')
            scores, indices = self.faiss_index.search(q_emb, top_k * 2)
            dense_hits = 0
            for r, (s, i) in enumerate(zip(scores[0], indices[0])):
                cid = self.chunk_ids[i]
                rrf_scores[cid] += self.dense_weight * (1.0 / (rrf_k + r + 1))
                retriever_hits[cid] |= 2
                if cid not in chunk_data:
                    chunk_data[cid] = {"text": self.chunk_texts[i]}
                dense_hits += 1
            dense_time = time.time() - dense_start
            dense_total += dense_hits
            logger.info(f"[HYBRID RETRIEVAL]   Dense: {dense_hits} hits in {dense_time*1000:.0f}ms")
        
        # Build results
        sorted_chunks = rrf_scores.most_common(top_k * 2)
        results = []
        high_conf = 0
        for rank, (cid, score) in enumerate(sorted_chunks):
            data = chunk_data[cid]
            hits = retriever_hits[cid]
            confidence = 1.0 if hits == 3 else 0.5
            
            if confidence == 1.0:
                high_conf += 1
            
            results.append({
                "chunk_id": cid,
                "score": score,
                "text": data["text"],
                "rank": rank + 1,
                "confidence": confidence,
            })
        
        logger.info(f"[HYBRID RETRIEVAL] RRF fusion: {len(results)} unique chunks")
        logger.info(f"[HYBRID RETRIEVAL]   Total BM25 hits: {bm25_total}")
        logger.info(f"[HYBRID RETRIEVAL]   Total Dense hits: {dense_total}")
        logger.info(f"[HYBRID RETRIEVAL]   High confidence: {high_conf} ({high_conf/len(results)*100:.1f}%)")
        
        return results

# ============================================================================
# Reranking
# ============================================================================

def rerank_simple(query: str, results: List[Dict], cross_encoder, top_k: int = 5) -> List[Dict]:
    """Simple cross-encoder reranking with detailed logging."""
    if not results:
        logger.warning("[RERANK] No results to rerank")
        return []
    
    logger.info(f"[RERANK] Processing {len(results)} candidates")
    t0 = time.time()
    
    pairs = [(query, r["text"]) for r in results]
    
    logger.info(f"[RERANK] Running cross-encoder on {len(pairs)} pairs")
    ce_scores = cross_encoder.predict(pairs)
    ce_time = time.time() - t0
    
    logger.info(f"[RERANK] Cross-encoder completed in {ce_time:.3f}s")
    logger.info(f"[RERANK] Score stats: min={min(ce_scores):.3f}, max={max(ce_scores):.3f}, mean={np.mean(ce_scores):.3f}")
    
    for i, r in enumerate(results):
        r["ce_score"] = float(ce_scores[i])
        r["final_score"] = r["ce_score"] * (1 + 0.1 * r.get("confidence", 0.5))
    
    sorted_results = sorted(results, key=lambda x: x["final_score"], reverse=True)[:top_k]
    
    for i, r in enumerate(sorted_results):
        r["rank"] = i + 1
    
    logger.info(f"[RERANK] Returning top {len(sorted_results)} results")
    if sorted_results:
        logger.info(f"[RERANK] Top result final_score: {sorted_results[0]['final_score']:.3f}")
    
    return sorted_results

# ============================================================================
# Query Expansion
# ============================================================================

def expand_query(query: str, num_variants: int = 3) -> Tuple[List[str], Dict]:
    """Generate query variants using LLM."""
    logger.info(f"[QUERY EXPANSION] Starting for query: '{query[:50]}...'")
    start_time = time.time()
    
    prompt = f"""Generate {num_variants} alternative search queries for: "{query}"

Requirements:
- Each query should capture the same intent but use different words
- Include specific terms that might appear in a financial/environmental document
- Return ONLY the queries, one per line, no numbering or explanation"""
    
    prompt_tokens = count_tokens(prompt)
    logger.info(f"[QUERY EXPANSION] Prompt tokens: {prompt_tokens}")
    
    try:
        response = client.models.generate_content(
            model='gemini-2.0-flash',
            contents=prompt,
            config=types.GenerateContentConfig(temperature=0.5, max_output_tokens=200)
        )
        
        response_tokens = count_tokens(response.text)
        logger.info(f"[QUERY EXPANSION] Response tokens: {response_tokens}")
        
        variants = [query]
        for line in response.text.strip().split('\n'):
            line = re.sub(r'^\d+[\.)]\s*', '', line.strip())
            if line and line not in variants and len(line) > 10:
                variants.append(line)
        
        final_variants = variants[:num_variants + 1]
        elapsed = time.time() - start_time
        
        logger.info(f"[QUERY EXPANSION] Generated {len(final_variants)} variants in {elapsed:.3f}s")
        for i, v in enumerate(final_variants):
            logger.info(f"[QUERY EXPANSION]   Variant {i+1}: {v}")
        
        metrics = {
            "prompt_tokens": prompt_tokens,
            "response_tokens": response_tokens,
            "total_tokens": prompt_tokens + response_tokens,
            "latency_ms": elapsed * 1000,
            "num_variants": len(final_variants)
        }
        
        return final_variants, metrics
        
    except Exception as e:
        logger.error(f"[QUERY EXPANSION] Error: {e}")
        elapsed = time.time() - start_time
        metrics = {
            "prompt_tokens": prompt_tokens,
            "response_tokens": 0,
            "total_tokens": prompt_tokens,
            "latency_ms": elapsed * 1000,
            "num_variants": 1,
            "error": str(e)
        }
        return [query], metrics

# ============================================================================
# Main Retrieval Pipeline
# ============================================================================

def retrieve_with_context(
    query: str,
    hybrid_retriever,
    cross_encoder,
    child_to_parent_map: Dict,
    parent_lookup: Dict,
    top_k: int = 5,
    num_variants: int = 3
) -> Dict:
    """Complete retrieval pipeline with parent context and detailed metrics."""
    logger.info("="*70)
    logger.info(f"[PIPELINE START] Query: '{query}'")
    logger.info("="*70)
    
    pipeline_start = time.time()
    metrics = {
        "query": query,
        "query_tokens": count_tokens(query),
        "timestamp": datetime.now().isoformat(),
    }
    
    # Step 1: Query expansion
    logger.info("[STEP 1/5] Query Expansion")
    t0 = time.time()
    variants, expansion_metrics = expand_query(query, num_variants)
    expansion_time = time.time() - t0
    metrics["expansion"] = expansion_metrics
    logger.info(f"[STEP 1/5] ✓ Completed in {expansion_time:.3f}s")
    
    # Step 2: Hybrid retrieval
    logger.info("[STEP 2/5] Hybrid Retrieval (BM25 + Dense)")
    t0 = time.time()
    candidates = hybrid_retriever.search_hybrid(query, top_k=20, queries=variants)
    retrieval_time = time.time() - t0
    
    logger.info(f"[STEP 2/5] ✓ Retrieved {len(candidates)} candidates in {retrieval_time:.3f}s")
    logger.info("[STEP 2/5]   Confidence breakdown:")
    high_conf = sum(1 for c in candidates if c.get("confidence", 0) == 1.0)
    med_conf = len(candidates) - high_conf
    logger.info(f"[STEP 2/5]   - HIGH confidence: {high_conf} ({high_conf/len(candidates)*100:.1f}%)")
    logger.info(f"[STEP 2/5]   - MEDIUM confidence: {med_conf} ({med_conf/len(candidates)*100:.1f}%)")
    
    metrics["retrieval"] = {
        "latency_ms": retrieval_time * 1000,
        "num_candidates": len(candidates),
        "high_confidence_count": high_conf,
        "high_confidence_pct": high_conf / len(candidates) if candidates else 0,
        "avg_score": np.mean([c["score"] for c in candidates]) if candidates else 0,
    }
    
    # Step 3: Rerank
    logger.info("[STEP 3/5] Cross-Encoder Reranking")
    t0 = time.time()
    reranked = rerank_simple(query, candidates, cross_encoder, top_k=top_k)
    rerank_time = time.time() - t0
    
    logger.info(f"[STEP 3/5] ✓ Reranked to top {len(reranked)} in {rerank_time:.3f}s")
    if reranked:
        logger.info(f"[STEP 3/5]   Top result score: {reranked[0]['final_score']:.3f}")
        logger.info(f"[STEP 3/5]   Score range: {reranked[-1]['final_score']:.3f} - {reranked[0]['final_score']:.3f}")
    
    metrics["reranking"] = {
        "latency_ms": rerank_time * 1000,
        "num_results": len(reranked),
        "top_score": reranked[0]["final_score"] if reranked else 0,
        "min_score": reranked[-1]["final_score"] if reranked else 0,
        "avg_ce_score": np.mean([r["ce_score"] for r in reranked]) if reranked else 0,
    }
    
    # Step 4: Map to parents
    logger.info("[STEP 4/5] Parent Context Mapping")
    t0 = time.time()
    mapped_count = 0
    total_parent_tokens = 0
    
    for r in reranked:
        child_id = r["chunk_id"]
        parent_id = child_to_parent_map.get(child_id)
        if parent_id and parent_id in parent_lookup:
            r["parent_id"] = parent_id
            r["parent_text"] = parent_lookup[parent_id].text
            r["section_path"] = parent_lookup[parent_id].section_path
            r["parent_tokens"] = parent_lookup[parent_id].token_count
            total_parent_tokens += r["parent_tokens"]
            mapped_count += 1
        else:
            r["parent_id"] = None
            r["parent_text"] = r["text"]
            r["section_path"] = ""
            r["parent_tokens"] = count_tokens(r["text"])
            total_parent_tokens += r["parent_tokens"]
    
    mapping_time = time.time() - t0
    logger.info(f"[STEP 4/5] ✓ Mapped {mapped_count}/{len(reranked)} to parents in {mapping_time:.3f}s")
    logger.info(f"[STEP 4/5]   Total parent context: {total_parent_tokens} tokens")
    
    metrics["mapping"] = {
        "latency_ms": mapping_time * 1000,
        "mapped_count": mapped_count,
        "total_parent_tokens": total_parent_tokens,
        "avg_parent_tokens": total_parent_tokens / len(reranked) if reranked else 0,
    }
    
    # Step 5: Calculate retrieval quality metrics
    logger.info("[STEP 5/5] Quality Metrics")
    avg_confidence = np.mean([r.get("confidence", 0.5) for r in reranked]) if reranked else 0
    high_conf_results = sum(1 for r in reranked if r.get("confidence", 0) == 1.0)
    
    logger.info(f"[STEP 5/5]   Average confidence: {avg_confidence:.1%}")
    logger.info(f"[STEP 5/5]   High confidence results: {high_conf_results}/{len(reranked)}")
    
    metrics["quality"] = {
        "avg_confidence": avg_confidence,
        "high_confidence_count": high_conf_results,
        "high_confidence_pct": high_conf_results / len(reranked) if reranked else 0,
    }
    
    # Total pipeline time
    total_time = time.time() - pipeline_start
    metrics["total_latency_ms"] = total_time * 1000
    
    logger.info("="*70)
    logger.info(f"[PIPELINE COMPLETE] Total time: {total_time:.3f}s")
    logger.info("[PIPELINE COMPLETE] Breakdown:")
    logger.info(f"[PIPELINE COMPLETE]   - Expansion: {expansion_time*1000:.0f}ms ({expansion_time/total_time*100:.1f}%)")
    logger.info(f"[PIPELINE COMPLETE]   - Retrieval: {retrieval_time*1000:.0f}ms ({retrieval_time/total_time*100:.1f}%)")
    logger.info(f"[PIPELINE COMPLETE]   - Reranking: {rerank_time*1000:.0f}ms ({rerank_time/total_time*100:.1f}%)")
    logger.info(f"[PIPELINE COMPLETE]   - Mapping: {mapping_time*1000:.0f}ms ({mapping_time/total_time*100:.1f}%)")
    logger.info("="*70)
    
    return {
        "query": query,
        "variants": variants,
        "results": reranked,
        "timing": total_time,
        "metrics": metrics,
    }

# ============================================================================
# Answer Generation with Citations
# ============================================================================

def generate_answer_with_citations(query: str, retrieval_results: Dict) -> Tuple[str, Dict]:
    """Generate answer using LLM with proper citations and track metrics."""
    logger.info("="*70)
    logger.info("[GENERATION] Starting answer generation")
    logger.info("="*70)
    
    gen_start = time.time()
    
    # Build context from retrieved chunks
    context_parts = []
    for i, result in enumerate(retrieval_results["results"], 1):
        parent_text = result.get("parent_text", result["text"])
        section = result.get("section_path", "Unknown Section")
        context_parts.append(f"[Source {i}] {section}\n{parent_text}\n")
    
    context = "\n".join(context_parts)
    context_tokens = count_tokens(context)
    
    logger.info(f"[GENERATION] Context built from {len(retrieval_results['results'])} sources")
    logger.info(f"[GENERATION] Context tokens: {context_tokens}")
    
    # Create prompt
    prompt = f"""You are a helpful assistant answering questions about the TNFD (Taskforce on Nature-related Financial Disclosures) recommendations.

Based on the following sources, answer the user's question. You MUST cite your sources using [Source N] format.

Sources:
{context}

User Question: {query}

Instructions:
1. Provide a comprehensive, accurate answer based ONLY on the provided sources
2. Use [Source N] citations after each claim (e.g., "TNFD recommends disclosure [Source 1]")
3. If sources don't contain enough information, say so
4. Be specific and include relevant details
5. Structure your answer clearly with paragraphs

Answer:"""
    
    prompt_tokens = count_tokens(prompt)
    logger.info(f"[GENERATION] Total prompt tokens: {prompt_tokens}")
    
    try:
        llm_start = time.time()
        response = client.models.generate_content(
            model='gemini-2.0-flash',
            contents=prompt,
            config=types.GenerateContentConfig(
                temperature=0.3,  # Lower for more factual responses
                max_output_tokens=1000
            )
        )
        llm_time = time.time() - llm_start
        
        answer = response.text
        answer_tokens = count_tokens(answer)
        
        logger.info(f"[GENERATION] LLM response received in {llm_time:.3f}s")
        logger.info(f"[GENERATION] Answer tokens: {answer_tokens}")
        logger.info(f"[GENERATION] Total tokens: {prompt_tokens + answer_tokens}")
        
        # Count citations in answer
        citation_pattern = r'\[Source \d+\]'
        citations = re.findall(citation_pattern, answer)
        unique_citations = len(set(citations))
        total_citations = len(citations)
        
        logger.info(f"[GENERATION] Citations: {total_citations} total, {unique_citations} unique sources")
        
        total_time = time.time() - gen_start
        
        metrics = {
            "prompt_tokens": prompt_tokens,
            "answer_tokens": answer_tokens,
            "total_tokens": prompt_tokens + answer_tokens,
            "context_tokens": context_tokens,
            "num_sources": len(retrieval_results["results"]),
            "llm_latency_ms": llm_time * 1000,
            "total_latency_ms": total_time * 1000,
            "citations_total": total_citations,
            "citations_unique": unique_citations,
            "answer_length_chars": len(answer),
        }
        
        logger.info("="*70)
        logger.info(f"[GENERATION] Complete in {total_time:.3f}s")
        logger.info("="*70)
        
        return answer, metrics
        
    except Exception as e:
        logger.error(f"[GENERATION] Error: {e}")
        error_msg = f"⚠️ Error generating answer: {str(e)}"
        
        total_time = time.time() - gen_start
        metrics = {
            "prompt_tokens": prompt_tokens,
            "answer_tokens": 0,
            "total_tokens": prompt_tokens,
            "context_tokens": context_tokens,
            "num_sources": len(retrieval_results["results"]),
            "llm_latency_ms": 0,
            "total_latency_ms": total_time * 1000,
            "citations_total": 0,
            "citations_unique": 0,
            "answer_length_chars": len(error_msg),
            "error": str(e),
        }
        
        return error_msg, metrics

# ============================================================================
# Initialize System (with caching)
# ============================================================================

@st.cache_resource
def load_system():
    """Load and initialize the entire RAG system (cached)."""
    with st.spinner("🔄 Loading RAG system..."):
        # Load markdown
        derived_dir = PROJECT_ROOT / "data" / "derived"
        md_files = list(derived_dir.glob("*.md"))
        if not md_files:
            st.error("❌ No markdown file found. Run notebook 01 first.")
            st.stop()
        
        md_file = md_files[0]
        with open(md_file, 'r', encoding='utf-8') as f:
            markdown_content = f.read()
        
        # Parse sections
        def parse_markdown_sections(content: str) -> List[Tuple[str, str]]:
            sections = []
            current_section = ""
            current_path = []
            
            for line in content.split('\n'):
                heading_match = re.match(r'^(#{1,6})\s+(.+)$', line)
                if heading_match:
                    if current_section.strip() and len(current_section.strip()) > 50:
                        path = ' > '.join(current_path) if current_path else 'Introduction'
                        sections.append((path, current_section.strip()))
                    
                    level = len(heading_match.group(1))
                    title = heading_match.group(2).strip()
                    
                    while len(current_path) >= level:
                        if current_path:
                            current_path.pop()
                    current_path.append(title)
                    current_section = ""
                else:
                    current_section += line + '\n'
            
            if current_section.strip() and len(current_section.strip()) > 50:
                path = ' > '.join(current_path) if current_path else 'Introduction'
                sections.append((path, current_section.strip()))
            
            return sections
        
        sections = parse_markdown_sections(markdown_content)
        
        # Create chunks
        all_parent_chunks = []
        all_child_chunks = []
        child_to_parent_map = {}
        
        global_child_idx = 0
        global_parent_idx = 0
        
        for section_path, content in sections:
            parents, children, mapping = create_chunks_fixed(
                content, section_path, chunk_size=400, chunk_overlap=80
            )
            
            for child in children:
                child.id = f"child_{global_child_idx:04d}"
                if child.parent_id and child.parent_id in [p.id for p in parents]:
                    parent_local_idx = int(child.parent_id.split('_')[1])
                    child.parent_id = f"parent_{global_parent_idx + parent_local_idx:04d}"
                    child_to_parent_map[child.id] = child.parent_id
                global_child_idx += 1
            
            for parent in parents:
                parent.id = f"parent_{global_parent_idx:04d}"
                global_parent_idx += 1
            
            all_child_chunks.extend(children)
            all_parent_chunks.extend(parents)
        
        parent_lookup = {p.id: p for p in all_parent_chunks}
        
        # Load models
        embed_model = SentenceTransformer("all-MiniLM-L6-v2")
        cross_encoder = CrossEncoder("cross-encoder/ms-marco-MiniLM-L6-v2")
        
        # Build retriever
        hybrid_retriever = HybridRetriever(
            chunks=all_child_chunks,
            embed_model=embed_model,
            bm25_weight=1.0,
            dense_weight=1.2
        )
        
        return {
            "hybrid_retriever": hybrid_retriever,
            "cross_encoder": cross_encoder,
            "child_to_parent_map": child_to_parent_map,
            "parent_lookup": parent_lookup,
            "num_chunks": len(all_child_chunks),
            "num_parents": len(all_parent_chunks)
        }

# ============================================================================
# Streamlit UI
# ============================================================================

def main():
    # Header
    st.title("🌿 TNFD Document Chat")
    st.markdown("*Ask questions about nature-related financial disclosures*")
    
    # Sidebar
    with st.sidebar:
        st.header("⚙️ System Information")
        
        # Load system
        system = load_system()
        
        st.success("✅ System Ready")
        st.metric("Child Chunks", system["num_chunks"])
        st.metric("Parent Chunks", system["num_parents"])
        
        st.markdown("---")
        st.markdown("### 🔍 Retrieval Pipeline")
        st.markdown("""
        1. **Query Expansion** (LLM)
        2. **Hybrid Retrieval** (BM25 + Dense)
        3. **Cross-Encoder Reranking**
        4. **Parent Context Mapping**
        5. **Answer Generation** (Gemini)
        """)
        
        st.markdown("---")
        st.markdown("### 📊 Performance")
        st.markdown("- **Recall@5**: 86.7%")
        st.markdown("- **MRR@5**: 96.0%")
        st.markdown("- **Confidence**: 98.4%")
        
        if st.button("🗑️ Clear Chat History"):
            st.session_state.messages = []
            st.rerun()
    
    # Initialize chat history
    if "messages" not in st.session_state:
        st.session_state.messages = []
    
    # Display chat history
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
            
            # Show sources and metrics if available
            if message["role"] == "assistant" and "sources" in message:
                with st.expander("📚 View Sources", expanded=False):
                    for i, source in enumerate(message["sources"], 1):
                        st.markdown(f"**[Source {i}]** {source['section']}")
                        st.caption(f"Confidence: {'HIGH' if source['confidence'] == 1.0 else 'MEDIUM'} | "
                                 f"Score: {source['score']:.3f}")
                        with st.container():
                            st.text_area(
                                f"Source {i} content",
                                source["text"][:500] + "..." if len(source["text"]) > 500 else source["text"],
                                height=150,
                                key=f"source_{message.get('msg_id', 0)}_{i}",
                                disabled=True
                            )
                
                # Show metrics if available
                if "retrieval_metrics" in message and "gen_metrics" in message:
                    retrieval_metrics = message["retrieval_metrics"]
                    gen_metrics = message["gen_metrics"]
                    quality_metrics = retrieval_metrics.get("quality", {})
                    total_latency = retrieval_metrics.get("total_latency_ms", 0) + gen_metrics.get("total_latency_ms", 0)
                    
                    st.caption(f"⏱️ Total: {total_latency:.0f}ms | "
                              f"🔢 Tokens: {gen_metrics.get('total_tokens', 0)} | "
                              f"📚 Sources: {gen_metrics.get('num_sources', 0)} | "
                              f"🎯 Confidence: {quality_metrics.get('avg_confidence', 0):.0%}")
    
    # Chat input
    if prompt := st.chat_input("Ask a question about TNFD..."):
        # Add user message
        st.session_state.messages.append({"role": "user", "content": prompt})
        
        with st.chat_message("user"):
            st.markdown(prompt)
        
        # Generate assistant response
        with st.chat_message("assistant"):
            with st.spinner("🔍 Searching documents..."):
                # Run retrieval pipeline
                retrieval_results = retrieve_with_context(
                    query=prompt,
                    hybrid_retriever=system["hybrid_retriever"],
                    cross_encoder=system["cross_encoder"],
                    child_to_parent_map=system["child_to_parent_map"],
                    parent_lookup=system["parent_lookup"],
                    top_k=5,
                    num_variants=3
                )
            
            with st.spinner("✍️ Generating answer..."):
                # Generate answer (now returns tuple)
                answer, gen_metrics = generate_answer_with_citations(prompt, retrieval_results)
            
            # Display answer
            st.markdown(answer)
            
            # Prepare sources
            sources = []
            for result in retrieval_results["results"]:
                sources.append({
                    "section": result.get("section_path", "Unknown"),
                    "text": result.get("parent_text", result["text"]),
                    "confidence": result.get("confidence", 0.5),
                    "score": result.get("final_score", 0)
                })
            
            # Show sources in expander
            with st.expander("📚 View Sources", expanded=False):
                for i, source in enumerate(sources, 1):
                    st.markdown(f"**[Source {i}]** {source['section']}")
                    st.caption(f"Confidence: {'HIGH' if source['confidence'] == 1.0 else 'MEDIUM'} | "
                             f"Score: {source['score']:.3f}")
                    with st.container():
                        st.text_area(
                            f"Source {i} content",
                            source["text"][:500] + "..." if len(source["text"]) > 500 else source["text"],
                            height=150,
                            key=f"new_source_{i}",
                            disabled=True
                        )
            
            # Comprehensive metrics display
            retrieval_metrics = retrieval_results.get("metrics", {})
            total_latency = retrieval_metrics.get("total_latency_ms", 0) + gen_metrics.get("total_latency_ms", 0)
            
            with st.expander("📊 Detailed Metrics", expanded=False):
                # Overall timing
                st.markdown("### ⏱️ Latency Breakdown")
                col1, col2, col3 = st.columns(3)
                with col1:
                    st.metric("Total", f"{total_latency:.0f}ms")
                with col2:
                    st.metric("Retrieval", f"{retrieval_metrics.get('total_latency_ms', 0):.0f}ms")
                with col3:
                    st.metric("Generation", f"{gen_metrics.get('llm_latency_ms', 0):.0f}ms")
                
                # Retrieval breakdown
                st.markdown("#### Retrieval Steps")
                exp_metrics = retrieval_metrics.get("expansion", {})
                ret_metrics = retrieval_metrics.get("retrieval", {})
                rerank_metrics = retrieval_metrics.get("reranking", {})
                map_metrics = retrieval_metrics.get("mapping", {})
                
                col1, col2, col3, col4 = st.columns(4)
                with col1:
                    st.metric("Expansion", f"{exp_metrics.get('latency_ms', 0):.0f}ms")
                with col2:
                    st.metric("Retrieval", f"{ret_metrics.get('latency_ms', 0):.0f}ms")
                with col3:
                    st.metric("Reranking", f"{rerank_metrics.get('latency_ms', 0):.0f}ms")
                with col4:
                    st.metric("Mapping", f"{map_metrics.get('latency_ms', 0):.0f}ms")
                
                st.markdown("---")
                
                # Token usage
                st.markdown("### 🔢 Token Usage")
                col1, col2, col3, col4 = st.columns(4)
                with col1:
                    st.metric("Query", retrieval_metrics.get("query_tokens", 0))
                with col2:
                    st.metric("Context", gen_metrics.get("context_tokens", 0))
                with col3:
                    st.metric("Answer", gen_metrics.get("answer_tokens", 0))
                with col4:
                    st.metric("Total", gen_metrics.get("total_tokens", 0))
                
                st.markdown("---")
                
                # Retrieval quality
                st.markdown("### 🎯 Retrieval Quality")
                quality_metrics = retrieval_metrics.get("quality", {})
                col1, col2, col3 = st.columns(3)
                with col1:
                    st.metric(
                        "Avg Confidence", 
                        f"{quality_metrics.get('avg_confidence', 0):.1%}"
                    )
                with col2:
                    st.metric(
                        "High Confidence", 
                        f"{quality_metrics.get('high_confidence_count', 0)}/{rerank_metrics.get('num_results', 0)}"
                    )
                with col3:
                    st.metric(
                        "Top Score", 
                        f"{rerank_metrics.get('top_score', 0):.3f}"
                    )
                
                st.markdown("---")
                
                # Generation metrics
                st.markdown("### ✍️ Generation Quality")
                col1, col2, col3 = st.columns(3)
                with col1:
                    st.metric("Citations (Total)", gen_metrics.get("citations_total", 0))
                with col2:
                    st.metric("Unique Sources", gen_metrics.get("citations_unique", 0))
                with col3:
                    st.metric("Answer Length", f"{gen_metrics.get('answer_length_chars', 0)} chars")
                
                st.markdown("---")
                
                # Query variants
                if retrieval_results.get("variants"):
                    st.markdown("### 🔄 Query Variants")
                    for i, variant in enumerate(retrieval_results["variants"], 1):
                        st.text(f"{i}. {variant}")
            
            # Quick summary
            st.caption(f"⏱️ Total: {total_latency:.0f}ms | "
                      f"🔢 Tokens: {gen_metrics.get('total_tokens', 0)} | "
                      f"📚 Sources: {gen_metrics.get('num_sources', 0)} | "
                      f"🎯 Confidence: {quality_metrics.get('avg_confidence', 0):.0%}")
        
        # Add to history
        msg_id = len(st.session_state.messages)
        st.session_state.messages.append({
            "role": "assistant",
            "content": answer,
            "sources": sources,
            "msg_id": msg_id,
            "retrieval_metrics": retrieval_metrics,
            "gen_metrics": gen_metrics,
        })

if __name__ == "__main__":
    main()
