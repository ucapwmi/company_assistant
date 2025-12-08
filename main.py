# main.py
"""
Entry point for the Company Assistant command-line application.

This module exposes CLI commands for:
    • Building or rebuilding the internal FAISS knowledge index (`ingest`)
    • Chatting with the agent through a terminal interface (`chat`)
    • Verifying OpenRouter API key authentication (`check-balance`)

The CLI uses Typer for command management and integrates the full RAG + Router
pipeline: user queries are routed, optionally enriched with internal/external
knowledge, and finally answered by the LLM.

Environment variables are loaded via `.env` to configure OPENROUTER_API_KEY.
"""

import os
import typer
from dotenv import load_dotenv
from rich.console import Console
from src.rag import build_index, check_openrouter_balance
from src.router import route_and_act

# Load environment variables
load_dotenv()
console = Console()
app = typer.Typer()

@app.command()
def ingest():
    """Builds or rebuilds the Faiss index from the KB folder."""
    console.print("[bold green]--- Company Assistant Agent Ingestion ---[/bold green]")
    # use OpenRouter API for Embedding（bge-m3）
    console.print("Note: This step calls the OpenRouter 'baai/bge-m3' API to generate embeddings for the KB. Costs are minimal.")
    if build_index():
        console.print("[bold green]Ingestion complete. The agent is ready to use.[/bold green]")
    else:
        console.print("[bold red]Ingestion failed.[/bold red] Please ensure the KB folder contains files and the OPENROUTER_API_KEY is valid.")

@app.command()
def chat():
    """Starts the interactive CLI chat interface."""
    console.print("[bold cyan]--- Company Assistant Agent CLI (Custom Router) ---[/bold cyan]")
    console.print("Core Models: Router/Generator - qwen/qwen3-vl-8b-instruct | Embedding - baai/bge-m3 (Cloud RAG)")
    console.print("Type 'quit' or 'exit' to end the session.")
    
    if not os.getenv("OPENROUTER_API_KEY"):
        console.print("[bold red]Configuration Error:[/bold red] OPENROUTER_API_KEY not set. Please check your .env file.")
        return

    # 初始化聊天历史
    chat_history = []

    while True:
        query = console.input("[bold blue]You:[/bold blue] ")
        if query.lower() in ["quit", "exit"]:
            console.print("[bold yellow]Session ended. Goodbye![/bold yellow]")
            break

        try:
            # Invoke the Custom Router Logic with chat history
            result = route_and_act(query, chat_history=chat_history)
            
            # Print the final result
            console.print(f"\n[bold green]Agent ({result['action']}):[/bold green] {result['content']}\n")
            
            # 更新聊天历史
            chat_history.append({"role": "user", "content": query})
            chat_history.append({"role": "assistant", "content": result['content']})
            
        except Exception as e:
            console.print(f"[bold red]An unexpected application error occurred:[/bold red] {e}")
            
@app.command(name="check-balance")
def check_balance_cli():
    """Checks OpenRouter API key validity and directs user for balance info."""
    console.print("[bold yellow]--- OpenRouter API Monitor ---[/bold yellow]")
    
    result = check_openrouter_balance()
    
    if 'error' in result:
        console.print(f"[bold red]Status:[/bold red] Error - {result['error']}")
    else:
        console.print("[bold green]Status:[/bold green] API Key is Valid and Active.")
        console.print("[bold yellow]Note:[/bold yellow] OpenRouter does not provide real-time balance via API.")
        console.print("[bold cyan]Check your remaining credits on the OpenRouter dashboard:[/bold cyan] https://openrouter.ai/keys")

if __name__ == "__main__":
    load_dotenv()
    app()