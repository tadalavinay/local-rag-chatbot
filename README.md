# RAG Chatbot with Ollama and LlamaIndex

A Python-based Retrieval-Augmented Generation (RAG) chatbot that runs locally using Ollama's Llama 3 model. The system loads and indexes unstructured documents (PDF, TXT, DOCX) and provides context-aware answers to user queries.

## Features

- 📚 **Multi-format document support**: PDF, TXT, DOCX
- 🧠 **Local LLM**: Uses Ollama's `llama3:latest` model
- 🔍 **Vector search**: Efficient retrieval using ChromaDB
- 💬 **CLI interface**: Simple command-line chat interface
- 🔄 **Persistent storage**: Index is saved to disk for reuse
- ⚡ **Fast startup**: Reuses existing index when available

## Prerequisites

- Python 3.10+
- Ollama installed and running
- `llama3:latest` model pulled in Ollama

## Installation

### 1. Install Ollama

Follow the instructions at [ollama.ai](https://ollama.ai) to install Ollama for your operating system.

### 2. Pull the Llama 3 model

```bash
ollama pull llama3:latest
```

### 3. Install Python dependencies

```bash
# Navigate to the project directory
cd rag_chatbot

# Create virtual environment (recommended)
python -m venv venv

# Activate virtual environment
# On Linux/macOS:
source venv/bin/activate
# On Windows:
venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

## Usage

### 1. Add Documents

Place your documents (PDF, TXT, DOCX) in the `docs/` folder:

```bash
# Copy your documents to the docs folder
cp /path/to/your/documents/* docs/
```

### 2. Run the Chatbot

```bash
# Make scripts executable (Linux/macOS)
chmod +x indexer.py chatbot.py

# Run the chatbot
python chatbot.py
```

### 3. Start Chatting

Once the chatbot starts, you can ask questions about your documents:

```
=== RAG Chatbot ===
Using model: llama3:latest
Type 'quit', 'exit', or 'q' to exit
Type 'help' for commands

You: What is this document about?
Assistant: [Context-aware response based on your documents]

You: quit
Goodbye!
```

## Project Structure

```
rag_chatbot/
├── chatbot.py          # Main chatbot CLI interface
├── indexer.py          # Document indexing functionality
├── test_setup.py       # Setup verification script
├── requirements.txt    # Python dependencies
├── README.md          # This file
├── docs/              # Directory for your documents
│   └── example.txt    # Sample document for testing
└── index_storage/     # Persistent index storage (auto-created)
```

## Commands

- **Natural language queries**: Ask questions about your documents
- **help**: Show available commands
- **quit/exit/q**: Exit the chatbot

## Troubleshooting

### Ollama Connection Issues

If you get connection errors:
1. Ensure Ollama is running: `ollama serve`
2. Check if the model is available: `ollama list`
3. Pull the model if needed: `ollama pull llama3:latest`

### Document Loading Issues

- Ensure documents are in supported formats (PDF, TXT, DOCX)
- Check file permissions
- Verify documents are in the `docs/` folder

### Memory Issues

For large documents:
- The system automatically handles chunking
- Consider splitting very large documents into smaller files
- Ensure sufficient RAM (8GB+ recommended for Llama 3 model)

## Development

### Running the Indexer Separately

You can run the indexer as a standalone script to rebuild the index:

```bash
python indexer.py
```

### Adding New Documents

Simply add new documents to the `docs/` folder and restart the chatbot. The system will automatically detect changes and rebuild the index.

## License

This project is provided as-is for educational and personal use.