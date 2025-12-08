import os

import gradio as gr
from dotenv import load_dotenv

from src.rag import build_index, check_openrouter_balance
from src.router import route_and_act

load_dotenv()

AVAILABLE_MODELS = [
    {
        "id": "qwen/qwen3-8b",
        "label": "Qwen3-8B (default)",
        "description": "Cost-efficient multimodal reasoning; best for day-to-day routing and summaries.",
    },
    {
        "id": "openai/gpt-5.1-chat",
        "label": "OpenAI GPT-5.1 Chat",
        "description": "Flagship OpenAI model focused on precision, tool use, and long-context reasoning.",
    },
    {
        "id": "google/gemini-3-pro-preview",
        "label": "Google Gemini 3 Pro Preview",
        "description": "Early-access Gemini generation with strong multimodal grounding and web-centric knowledge.",
    },
]
MODEL_IDS = [model["id"] for model in AVAILABLE_MODELS]
DEFAULT_MODEL = AVAILABLE_MODELS[0]["id"]


def _require_api_key() -> tuple[bool, str | None]:
    """Ensures the OpenRouter key exists before calling remote APIs."""
    if not os.getenv("OPENROUTER_API_KEY"):
        return False, "OPENROUTER_API_KEY is missing. Add it to your .env file before using the demo."
    return True, None


def chat_endpoint(message: str, history: list[dict], model_choice: str) -> str:
    ok, error_msg = _require_api_key()
    if not ok:
        return error_msg

    try:
        # 将Gradio格式的历史记录转换为OpenRouter格式
        chat_history = []
        for msg in history:
            if msg['role'] in ['user', 'assistant']:
                chat_history.append({
                    'role': msg['role'],
                    'content': msg['content']
                })
        
        result = route_and_act(message, chat_history=chat_history, model_override=model_choice)
        return f"[{result['action']}] {result['content']}"
    except Exception as exc:
        return f"Chat flow failed: {exc}"


def ingest_endpoint() -> str:
    ok, error_msg = _require_api_key()
    if not ok:
        return error_msg

    success = build_index()
    if success:
        return "Ingestion complete. The FAISS index is up to date."
    return "Ingestion failed. Check console logs for details."


def balance_endpoint() -> str:
    ok, error_msg = _require_api_key()
    if not ok:
        return error_msg

    result = check_openrouter_balance()
    if "error" in result:
        return f"Status: Error – {result['error']}"

    return (
        "Status: API key validated. Visit https://openrouter.ai/keys to review remaining credits."
    )


with gr.Blocks() as demo:
    model_descriptions = "\n".join(
        [
            f"- **{model['label']}** (`{model['id']}`): {model['description']}"
            for model in AVAILABLE_MODELS
        ]
    )

    intro_md = (
        "# Company Assistant (Gradio Demo)\n"
        "English-only front-end that mirrors the CLI commands:\n"
        "1. Run ingestion over the local Markdown KB.\n"
        "2. Start a routed chat session with internal RAG / web search.\n"
        "3. Validate the OpenRouter API key.\n\n"
        "**Available Models**\n"
        f"{model_descriptions}\n\n"
        "Use the **Model (OpenRouter ID)** dropdown to switch between the enabled OpenRouter models above. "
        "The default remains `qwen3-vl-8b-instruct`; append more IDs to `AVAILABLE_MODELS` if you enable additional models on OpenRouter."
    )

    gr.Markdown(intro_md)

    with gr.Tab("Chat"):
        model_dropdown = gr.Dropdown(
            choices=MODEL_IDS,
            value=DEFAULT_MODEL,
            label="Model (OpenRouter ID)",
            allow_custom_value=False,
        )

        chat_state = gr.State([])

        user_box = gr.Textbox(
            label="Message",
            placeholder="Ask the Company Assistant...",
            lines=3,
        )
        with gr.Row():
            send_btn = gr.Button("Send", variant="primary")
            reset_btn = gr.Button("Reset Chat")

        chatbot = gr.Chatbot(
            label="Conversation",
            height=420,
        )

        def chat_submit(message, history, model):
            if not message.strip():
                return history, history
            answer = chat_endpoint(message, history, model)
            updated = history + [
                {"role": "user", "content": message},
                {"role": "assistant", "content": answer},
            ]
            return updated, updated

        user_box.submit(
            fn=chat_submit,
            inputs=[user_box, chat_state, model_dropdown],
            outputs=[chatbot, chat_state],
        )
        send_btn.click(
            fn=chat_submit,
            inputs=[user_box, chat_state, model_dropdown],
            outputs=[chatbot, chat_state],
        )
        reset_btn.click(
            fn=lambda: ([], [], ""),
            inputs=[],
            outputs=[chatbot, chat_state, user_box],
        )

    with gr.Tab("Ingest KB"):
        ingest_btn = gr.Button("Run ingestion now")
        ingest_status = gr.Textbox(label="Ingestion status", interactive=False)
        ingest_btn.click(fn=ingest_endpoint, outputs=ingest_status)

    with gr.Tab("API Monitor"):
        balance_btn = gr.Button("Check OpenRouter key")
        balance_status = gr.Textbox(label="Monitor output", interactive=False)
        balance_btn.click(fn=balance_endpoint, outputs=balance_status)


if __name__ == "__main__":
    demo.launch()

