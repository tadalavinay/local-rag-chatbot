#!/usr/bin/env python3
"""
Test script to verify the RAG chatbot setup.
"""

import os
import sys
from pathlib import Path

def check_prerequisites():
    """Check if all prerequisites are met."""
    print("🔍 Checking prerequisites...")
    
    # Check Python version
    python_version = sys.version_info
    if python_version < (3, 10):
        print(f"❌ Python 3.10+ required, found {python_version.major}.{python_version.minor}")
        return False
    print(f"✅ Python {python_version.major}.{python_version.minor}.{python_version.micro}")
    
    # Check directories
    required_dirs = ["docs", "index_storage"]
    for dir_name in required_dirs:
        if not os.path.exists(dir_name):
            os.makedirs(dir_name, exist_ok=True)
            print(f"✅ Created directory: {dir_name}")
        else:
            print(f"✅ Directory exists: {dir_name}")
    
    return True

def check_dependencies():
    """Check if all dependencies are installed."""
    print("\n📦 Checking dependencies...")
    
    required_packages = [
        "llama_index",
        "llama_index.embeddings.ollama",
        "llama_index.llms.ollama",
        "chromadb",
        "ollama",
        "colorama"
    ]
    
    missing_packages = []
    for package in required_packages:
        try:
            __import__(package.replace("-", "_"))
            print(f"✅ {package}")
        except ImportError:
            print(f"❌ {package}")
            missing_packages.append(package)
    
    if missing_packages:
        print(f"\n❌ Missing packages: {', '.join(missing_packages)}")
        print("Run: pip install -r requirements.txt")
        return False
    
    return True

def check_ollama():
    """Check Ollama connection and model availability."""
    print("\n🤖 Checking Ollama...")
    
    try:
        import ollama
        
        # Check if Ollama is running
        try:
            models = ollama.list()
            print("✅ Ollama is running")
        except Exception as e:
            print(f"❌ Ollama connection failed: {e}")
            print("Make sure Ollama is running: ollama serve")
            return False
        
        # Check for llama3:latest
        model_found = False
        for model in models.get('models', []):
            model_name = getattr(model, 'model', '') or model.get('name', '')
            if 'llama3:latest' in model_name or 'llama3' in model_name:
                model_found = True
                break
        
        if model_found:
            print("✅ llama3:latest model is available")
        else:
            print("❌ llama3:latest model not found")
            print("Run: ollama pull llama3:latest")
            return False
            
    except ImportError:
        print("❌ ollama package not installed")
        return False
    
    return True

def create_sample_document():
    """Create a sample document for testing."""
    print("\n📝 Creating sample document...")
    
    sample_doc = """Artificial Intelligence and Machine Learning Overview

This document provides an overview of AI and ML concepts for the RAG chatbot system.

Key Concepts:

1. Artificial Intelligence (AI): The simulation of human intelligence in machines
2. Machine Learning (ML): A subset of AI that enables systems to learn from data
3. Deep Learning: A subset of ML using neural networks with multiple layers

Applications:
- Natural Language Processing (NLP)
- Computer Vision
- Speech Recognition
- Recommendation Systems

The RAG chatbot you're using leverages these technologies to provide intelligent responses based on your documents.
"""
    
    sample_path = Path("docs/example.txt")
    if not sample_path.exists():
        with open(sample_path, "w") as f:
            f.write(sample_doc)
        print("✅ Created example.txt in docs/ folder")
    else:
        print("✅ Sample document already exists")

def main():
    """Run all checks."""
    print("🚀 RAG Chatbot Setup Test\n")
    
    all_good = True
    
    all_good &= check_prerequisites()
    all_good &= check_dependencies()
    all_good &= check_ollama()
    
    if all_good:
        print("\n✅ All checks passed! Creating sample document...")
        create_sample_document()
        print("\n🎉 Setup complete! Run 'python chatbot.py' to start chatting.")
    else:
        print("\n❌ Setup incomplete. Please fix the issues above.")
        sys.exit(1)

if __name__ == "__main__":
    main()