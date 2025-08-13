import gradio as gr
import os
import time
import markdown
import requests
from typing import Iterator
import json

FASTAPI_URL = "http://localhost:8000"  # Backend URL

# Mapping from dropdown choice to actual collection name
DATASET_MAP = {
    "Gufic": "gufic",
    "Call Average": "callaverage",
    "Coverage": "coverage"
}

os.makedirs("chroma_db", exist_ok=True)

def markdown_with_scroll(md_text):
    """Convert markdown to HTML with horizontal scroll for tables."""
    html = markdown.markdown(md_text, extensions=['tables'])
    return f"<div style='overflow-x:auto; max-width:100%;'>{html}</div>"

def embed_dataset(dataset_display: str):
    """Trigger embedding for a specific dataset."""
    try:
        dataset_key = DATASET_MAP[dataset_display]
        endpoint = f"{FASTAPI_URL}/embed-{dataset_display.lower().replace(' ', '')}"
        response = requests.post(endpoint)
        if response.status_code == 200:
            return f"✅ Embedding started for {dataset_display} ({dataset_key})"
        else:
            return f"⚠️ Failed to start embedding: {response.json().get('detail', 'Unknown error')}"
    except Exception as e:
        return f"⚠️ Error connecting to server: {str(e)}"

def check_embedding_status(dataset_display: str):
    """Check embedding status for a dataset."""
    try:
        dataset_key = DATASET_MAP[dataset_display]
        endpoint = f"{FASTAPI_URL}/embedding-status-fixed?dataset_name={dataset_key}"
        response = requests.get(endpoint)
        if response.status_code == 200:
            status = response.json()
            if status['embedding_in_progress']:
                return f"🔄 Embedding in progress for {dataset_display}"
            else:
                return f"✅ {dataset_display} dataset is ready"
        else:
            return f"⚠️ Failed to check status: {response.json().get('detail', 'Unknown error')}"
    except Exception as e:
        return f"⚠️ Error connecting to server: {str(e)}"

def respond_streaming(question: str, dataset_display: str, chat_history):
    """Stream answers from backend to chatbot."""
    if not question.strip():
        return chat_history + [{"role": "user", "content": question},
                               {"role": "assistant", "content": "❗ Please enter a question."}], ""
    
    if not dataset_display:
        return chat_history + [{"role": "user", "content": question},
                               {"role": "assistant", "content": "❗ Please select a dataset."}], ""
    
    dataset_key = DATASET_MAP[dataset_display]
    params = {
        "question": question,
        "dataset_name": dataset_key,  
        "os": "Windows"
    }
    
    chat_history = chat_history + [{"role": "user", "content": question}, {"role": "assistant", "content": ""}]
    yield chat_history, ""
    
    try:
        start_time = time.time()
        url = f"{FASTAPI_URL}/ask-dataset"
        params = {
            "question": question,
            "dataset_name": dataset_key,
            "os": "Windows"
        }
        
        with requests.get(url, params=params, stream=True) as r:
            if r.status_code != 200:
                error_msg = f"⚠️ Error from server: {r.json().get('detail', 'Unknown error')}"
                chat_history[-1]["content"] = error_msg
                yield chat_history, ""
                return
            
            full_response = ""
            for line in r.iter_lines():
                if line:
                    decoded_line = line.decode('utf-8')
                    if decoded_line.startswith('data:'):
                        try:
                            data = json.loads(decoded_line[5:])
                            if 'content' in data:
                                full_response += data['content']
                                chat_history[-1]["content"] = markdown_with_scroll(full_response)
                                yield chat_history, ""
                        except json.JSONDecodeError:
                            continue
        
        print(f"Response generated in {time.time()-start_time:.2f}s")
    except Exception as e:
        error_msg = f"⚠️ Error: {str(e)}"
        chat_history[-1]["content"] = error_msg
        yield chat_history, ""

with gr.Blocks(title="PAT-GPT Sales Assistant", theme=gr.themes.Soft()) as demo:
    gr.Markdown("# 🧠 PAT-GPT: Smart Sales Assistant")
    
    with gr.Row():
        with gr.Column(scale=3):
            chatbot = gr.Chatbot(height=500, type="messages", render_markdown=False)
            question_box = gr.Textbox(
                placeholder="Ask about sales performance...", 
                label="Question",
                lines=2
            )
            with gr.Row():
                dataset_dropdown = gr.Dropdown(
                    choices=list(DATASET_MAP.keys()),
                    label="Select Dataset",
                    value="Gufic"
                )
                check_status_btn = gr.Button("Check Status")
            submit_btn = gr.Button("Submit", variant="primary")
            
        with gr.Column(scale=1):
            gr.Markdown("## Data Management")
            with gr.Group():
                gr.Markdown("### Embed Dataset")
                embed_btn = gr.Button("Embed Selected Dataset")
                status_display = gr.Textbox(label="Status", interactive=False)
            
    embed_btn.click(fn=embed_dataset, inputs=dataset_dropdown, outputs=status_display)
    check_status_btn.click(fn=check_embedding_status, inputs=dataset_dropdown, outputs=status_display)
    submit_btn.click(fn=respond_streaming, inputs=[question_box, dataset_dropdown, chatbot], outputs=[chatbot, question_box])
    question_box.submit(fn=respond_streaming, inputs=[question_box, dataset_dropdown, chatbot], outputs=[chatbot, question_box])

if __name__ == "__main__":
    demo.launch(server_port=7860, share=False, show_error=True)