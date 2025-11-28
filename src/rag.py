# src/rag.py
"""
RAG (Retrieval-Augmented Generation) module for the Company Assistant system.

This module powers internal knowledge lookup using a FAISS vector database.
Markdown files in the KB folder are chunked, embedded using OpenRouter's
`baai/bge-m3` embedding endpoint, and indexed for fast similarity search.  
User queries are embedded in real time and compared against stored vectors to
retrieve the most relevant textual context.

Key responsibilities:
    • Load and chunk Markdown knowledge base content.
    • Generate embeddings through OpenRouter.
    • Build and save a FAISS index of document chunks.
    • Load the index and documents for runtime lookup.
    • Retrieve relevant context to support LLM responses.

Environment variables:
    OPENROUTER_API_KEY — required for calling OpenRouter Embedding API.
"""

import os
import faiss
import numpy as np
import json
import requests
from glob import glob
from rich.console import Console
from typing import List, Dict

console = Console()

# Configuration
KB_PATH = "KB"
INDEX_FILE = "faiss_index.bin"
DOCS_FILE = "faiss_docs.json"
EMBEDDING_MODEL = "baai/bge-m3" # OpenRouter's BGE-M3 API endpoint

# Global index/documents variables
index = None
documents = []

def check_openrouter_balance() -> Dict[str, str]:
    """Checks API key validity by making a lightweight model list request."""
    api_key = os.getenv("OPENROUTER_API_KEY")
    if not api_key:
        return {"error": "OPENROUTER_API_KEY environment variable is not set."}
    
    headers = {"Authorization": f"Bearer {api_key}"}
    
    # 使用 models API 作为轻量级健康检查
    try:
        response = requests.get("https://openrouter.ai/api/v1/models", headers=headers, timeout=5)
        response.raise_for_status()
        
        # 成功的请求
        return {"status": "success"}
    
    except requests.exceptions.HTTPError as e:
        if response.status_code in [401, 403]:
            return {"error": "API Key is invalid or unauthorized. Please check your key on OpenRouter."}
        return {"error": f"API request failed with status code {response.status_code}: {e}"}
    except requests.exceptions.RequestException as e:
        return {"error": f"Network or connection error: {e}"}


def call_openrouter_embedding(texts: List[str]) -> np.ndarray:
    """Calls OpenRouter's Embedding API (baai/bge-m3) for text-to-vector conversion."""
    api_key = os.getenv("OPENROUTER_API_KEY")
    if not api_key:
        raise ValueError("OPENROUTER_API_KEY environment variable is not set.")

    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }
    
    # OpenRouter uses the standard OpenAI embedding endpoint structure
    data = {
        "model": EMBEDDING_MODEL,
        "input": texts,
    }

    response = requests.post(
        "https://openrouter.ai/api/v1/embeddings", 
        headers=headers, 
        json=data
    )
    response.raise_for_status()
    
    # Extract embeddings and convert to numpy array
    response_data = response.json()
    embeddings = [item['embedding'] for item in response_data['data']]
    return np.array(embeddings, dtype='float32')

def load_text_documents():
    """Reads Markdown files from the KB folder and chunks them simply."""
    all_chunks = []
    CHUNK_SIZE = 800
    
    for filepath in glob(os.path.join(KB_PATH, '**/*.md'), recursive=True):
        try:
            with open(filepath, 'r', encoding='utf-8') as f:
                content = f.read()
        except Exception as e:
            console.print(f"[bold red]Error reading {filepath}: {e}[/bold red]")
            continue
        
        # Simple sliding window chunking
        for i in range(0, len(content), CHUNK_SIZE):
            chunk = content[i:i + CHUNK_SIZE]
            if chunk.strip():
                metadata = {"source": os.path.basename(filepath)}
                all_chunks.append({"content": chunk.strip(), "metadata": metadata})

    return all_chunks

def build_index():
    """Builds and saves the Faiss index using the OpenRouter Embedding API."""
    global index, documents
    documents = load_text_documents()
    if not documents:
        console.print("[bold red]No documents found in KB folder. Indexing skipped.[/bold red]")
        return False
    
    console.print(f"--- 1. Generating embeddings for {len(documents)} chunks using OpenRouter API...")
    texts = [doc['content'] for doc in documents]
    
    # Batch processing to prevent large API calls
    BATCH_SIZE = 50
    all_embeddings = []
    for i in range(0, len(texts), BATCH_SIZE):
        batch = texts[i:i + BATCH_SIZE]
        console.print(f"   > Processing batch {i//BATCH_SIZE + 1}...")
        embeddings = call_openrouter_embedding(batch)
        all_embeddings.append(embeddings)

    final_embeddings = np.concatenate(all_embeddings, axis=0)
    
    # Faiss Indexing
    d = final_embeddings.shape[1] # Dimension (BGE-M3 is 1024)
    index = faiss.IndexFlatIP(d) 
    index.add(final_embeddings)
    
    # Save index and documents
    faiss.write_index(index, INDEX_FILE)
    with open(DOCS_FILE, 'w', encoding='utf-8') as f:
        json.dump(documents, f, ensure_ascii=False, indent=2)
        
    console.print(f"[bold green]Faiss Index built and saved (OpenRouter API used).[/bold green]")
    return True

def load_index():
    """Loads the Faiss index and documents from disk."""
    global index, documents
    if index is None or not documents:
        if os.path.exists(INDEX_FILE) and os.path.exists(DOCS_FILE):
            index = faiss.read_index(INDEX_FILE)
            with open(DOCS_FILE, 'r', encoding='utf-8') as f:
                documents = json.load(f)
            return True
        else:
            return False
    return True

def retrieve_context(query: str, k: int = 4) -> str:
    """Performs retrieval against the Faiss index."""
    if not load_index():
        return "Error: Internal knowledge base not indexed. Please run 'ingest' first."

    # 1. Embed the query using the API
    query_vector = call_openrouter_embedding([query])
    
    # 2. Search Faiss index
    D, I = index.search(query_vector, k)
    
    # 3. Compile context with sources
    context = ""
    for idx in I[0]:
        if idx != -1: 
            doc = documents[idx]
            context += f"--- Source: {doc['metadata']['source']} ---\n{doc['content']}\n\n"
            
    return context