#!/usr/bin/env python3
"""
Document indexer for RAG chatbot.
Handles loading and indexing documents from the docs/ folder.
"""

import os
import sys
from pathlib import Path
from typing import List
import logging

from llama_index.core import (
    VectorStoreIndex,
    SimpleDirectoryReader,
    StorageContext,
    Settings,
)
from llama_index.embeddings.ollama import OllamaEmbedding
from llama_index.llms.ollama import Ollama
from llama_index.vector_stores.chroma import ChromaVectorStore
import chromadb

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Constants
INDEX_STORAGE_DIR = "./index_storage"
DOCS_DIR = "./docs"
OLLAMA_MODEL = "llama3:latest"
EMBED_MODEL = "nomic-embed-text"


class DocumentIndexer:
    """Handles document loading and indexing operations."""
    
    def __init__(self):
        """Initialize the indexer with Ollama models."""
        self.llm = Ollama(model=OLLAMA_MODEL, request_timeout=120.0)
        self.embed_model = OllamaEmbedding(model_name=EMBED_MODEL)
        
        # Configure global settings
        Settings.llm = self.llm
        Settings.embed_model = self.embed_model
        
    def load_documents(self) -> List:
        """Load documents from the docs directory."""
        logger.info(f"Loading documents from {DOCS_DIR}...")
        
        if not os.path.exists(DOCS_DIR):
            logger.warning(f"Directory {DOCS_DIR} does not exist. Creating it...")
            os.makedirs(DOCS_DIR, exist_ok=True)
            return []
        
        # Check if docs directory is empty
        if not any(Path(DOCS_DIR).iterdir()):
            logger.warning(f"No documents found in {DOCS_DIR}")
            return []
        
        # Load documents with support for multiple formats
        reader = SimpleDirectoryReader(
            input_dir=DOCS_DIR,
            required_exts=[".pdf", ".txt", ".docx"],
            recursive=True
        )
        
        documents = reader.load_data()
        logger.info(f"Loaded {len(documents)} documents")
        return documents
    
    def create_index(self, documents: List) -> VectorStoreIndex:
        """Create a vector index from documents."""
        logger.info("Creating vector index...")
        
        # Create Chroma client and collection
        chroma_client = chromadb.PersistentClient(path=INDEX_STORAGE_DIR)
        chroma_collection = chroma_client.get_or_create_collection("documents")
        
        # Create vector store
        vector_store = ChromaVectorStore(chroma_collection=chroma_collection)
        storage_context = StorageContext.from_defaults(vector_store=vector_store)
        
        # Create index
        index = VectorStoreIndex.from_documents(
            documents,
            storage_context=storage_context,
            show_progress=True
        )
        
        logger.info("Index created successfully")
        return index
    
    def load_existing_index(self) -> VectorStoreIndex:
        """Load existing index from storage."""
        logger.info("Loading existing index...")
        
        chroma_client = chromadb.PersistentClient(path=INDEX_STORAGE_DIR)
        chroma_collection = chroma_client.get_collection("documents")
        
        vector_store = ChromaVectorStore(chroma_collection=chroma_collection)
        storage_context = StorageContext.from_defaults(vector_store=vector_store)
        
        index = VectorStoreIndex.from_vector_store(
            vector_store,
            storage_context=storage_context
        )
        
        logger.info("Existing index loaded successfully")
        return index
    
    def index_exists(self) -> bool:
        """Check if index already exists."""
        index_path = Path(INDEX_STORAGE_DIR)
        return index_path.exists() and any(index_path.iterdir())
    
    def build_or_load_index(self) -> VectorStoreIndex:
        """Build new index or load existing one."""
        if self.index_exists():
            logger.info("Index already exists, loading...")
            return self.load_existing_index()
        
        documents = self.load_documents()
        if not documents:
            logger.error("No documents found to index. Please add documents to the docs/ folder.")
            sys.exit(1)
        
        return self.create_index(documents)


if __name__ == "__main__":
    """Run indexer as standalone script."""
    indexer = DocumentIndexer()
    index = indexer.build_or_load_index()
    print("Indexing completed successfully!")