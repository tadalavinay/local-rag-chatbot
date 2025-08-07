#!/usr/bin/env python3
"""
CLI chatbot interface for RAG system.
Handles user queries and provides context-aware answers.
"""

import sys
import logging
from typing import Optional

from llama_index.core import Settings
from llama_index.llms.ollama import Ollama
from colorama import init, Fore, Style

from indexer import DocumentIndexer

# Initialize colorama for cross-platform colored output
init()

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Constants
OLLAMA_MODEL = "llama3:latest"
MAX_TOKENS = 2048
TOP_K = 5


class RAGChatbot:
    """Main chatbot class for handling user queries."""
    
    def __init__(self):
        """Initialize the chatbot with indexer and query engine."""
        self.indexer = DocumentIndexer()
        self.llm = Ollama(model=OLLAMA_MODEL, request_timeout=120.0)
        Settings.llm = self.llm
        
        # Build or load index
        try:
            self.index = self.indexer.build_or_load_index()
            self.query_engine = self.index.as_query_engine(
                similarity_top_k=TOP_K,
                response_mode="compact"
            )
            logger.info("Chatbot initialized successfully")
        except Exception as e:
            logger.error(f"Failed to initialize chatbot: {e}")
            sys.exit(1)
    
    def format_response(self, response: str) -> str:
        """Format the response for better readability."""
        lines = response.split('\n')
        formatted_lines = []
        
        for line in lines:
            line = line.strip()
            if line:
                # Wrap long lines
                if len(line) > 80:
                    words = line.split()
                    current_line = ""
                    for word in words:
                        if len(current_line + word) <= 80:
                            current_line += word + " "
                        else:
                            formatted_lines.append(current_line.strip())
                            current_line = word + " "
                    if current_line:
                        formatted_lines.append(current_line.strip())
                else:
                    formatted_lines.append(line)
        
        return '\n'.join(formatted_lines)
    
    def chat_loop(self):
        """Main chat loop for user interaction."""
        print(f"\n{Fore.CYAN}=== RAG Chatbot ==={Style.RESET_ALL}")
        print(f"{Fore.GREEN}Using model: {OLLAMA_MODEL}{Style.RESET_ALL}")
        print(f"{Fore.YELLOW}Type 'quit', 'exit', or 'q' to exit{Style.RESET_ALL}")
        print(f"{Fore.YELLOW}Type 'help' for commands{Style.RESET_ALL}\n")
        
        while True:
            try:
                # Get user input
                user_input = input(f"{Fore.GREEN}You: {Style.RESET_ALL}").strip()
                
                if not user_input:
                    continue
                
                # Handle exit commands
                if user_input.lower() in ['quit', 'exit', 'q']:
                    print(f"\n{Fore.CYAN}Goodbye!{Style.RESET_ALL}")
                    break
                
                # Handle help command
                if user_input.lower() == 'help':
                    self.show_help()
                    continue
                
                # Process query
                print(f"\n{Fore.BLUE}Processing...{Style.RESET_ALL}")
                
                try:
                    response = self.query_engine.query(user_input)
                    
                    # Format and display response
                    formatted_response = self.format_response(str(response))
                    
                    print(f"\n{Fore.MAGENTA}Assistant:{Style.RESET_ALL}")
                    print(formatted_response)
                    
                    # Show sources if available
                    if hasattr(response, 'source_nodes') and response.source_nodes:
                        print(f"\n{Fore.YELLOW}Sources:{Style.RESET_ALL}")
                        for i, node in enumerate(response.source_nodes[:3], 1):
                            file_path = node.metadata.get('file_path', 'Unknown')
                            page = node.metadata.get('page_label', 'N/A')
                            print(f"  {i}. {file_path} (Page: {page})")
                    
                    print()  # Empty line for readability
                    
                except Exception as e:
                    print(f"\n{Fore.RED}Error processing query: {e}{Style.RESET_ALL}")
                    logger.error(f"Query processing error: {e}")
                    
            except KeyboardInterrupt:
                print(f"\n\n{Fore.CYAN}Goodbye!{Style.RESET_ALL}")
                break
            except EOFError:
                print(f"\n\n{Fore.CYAN}Goodbye!{Style.RESET_ALL}")
                break
    
    def show_help(self):
        """Display help information."""
        help_text = f"""
{Fore.CYAN}Available Commands:{Style.RESET_ALL}
- Type your question naturally
- {Fore.YELLOW}help{Style.RESET_ALL}: Show this help message
- {Fore.YELLOW}quit{Style.RESET_ALL}, {Fore.YELLOW}exit{Style.RESET_ALL}, {Fore.YELLOW}q{Style.RESET_ALL}: Exit the chatbot

{Fore.CYAN}Tips:{Style.RESET_ALL}
- Ask specific questions about your documents
- The chatbot will provide context from your indexed documents
- Sources are shown when available
"""
        print(help_text)


def main():
    """Main entry point for the chatbot."""
    try:
        chatbot = RAGChatbot()
        chatbot.chat_loop()
    except Exception as e:
        logger.error(f"Failed to start chatbot: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()