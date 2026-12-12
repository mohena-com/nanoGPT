"""
RAG chatbot over a PDF, using your fine-tuned nanoGPT model (out-chat/ckpt.pt).
Optional backend: Qwen3-8B via Ollama, for comparison.

Place this file INSIDE your nanoGPT folder (next to model.py), and copy the PDF
there as paper.pdf (or pass a path).

Run:
    python3 rag_chatbot.py                 # uses paper.pdf
    python3 rag_chatbot.py path/to/file.pdf
"""
import os
import re
import sys

import chromadb
import gradio as gr
import tiktoken
import torch
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer

from model import GPT, GPTConfig  # nanoGPT's model.py

# ---------------- Settings ----------------
PDF_PATH = sys.argv[1] if len(sys.argv) > 1 else "paper.pdf"
CKPT_PATH = "out-chat/ckpt.pt"
OLLAMA_MODEL = "qwen3:8b"
CHUNK_WORDS = 120      # small chunks: GPT-2 was fine-tuned on 512-token sequences
CHUNK_OVERLAP = 20
TOP_K = 2              # chunks sent to your SLM (Qwen can take more)
MAX_NEW_TOKENS = 150
DEVICE = "mps" if torch.backends.mps.is_available() else "cpu"

# ---------------- 1. Load and chunk the PDF ----------------
def load_pdf_chunks(path):
    reader = PdfReader(path)
    chunks = []  # (text, page_number)
    for page_no, page in enumerate(reader.pages, start=1):
        text = page.extract_text() or ""
        text = re.sub(r"-\n", "", text)          # fix hyphenated line breaks
        text = re.sub(r"\s+", " ", text).strip()
        words = text.split()
        step = CHUNK_WORDS - CHUNK_OVERLAP
        for i in range(0, len(words), step):
            piece = " ".join(words[i:i + CHUNK_WORDS])
            if len(piece.split()) > 30:
                chunks.append((piece, page_no))
    return chunks

print(f"Reading {PDF_PATH} ...")
chunks = load_pdf_chunks(PDF_PATH)
print(f"Created {len(chunks)} chunks")

# ---------------- 2. Embed and store in ChromaDB ----------------
embedder = SentenceTransformer("all-MiniLM-L6-v2")
client = chromadb.Client()  # in-memory; rebuilt on each run
collection = client.get_or_create_collection("pdf_chunks")
embeddings = embedder.encode([c[0] for c in chunks], show_progress_bar=True).tolist()
collection.add(
    ids=[str(i) for i in range(len(chunks))],
    documents=[c[0] for c in chunks],
    metadatas=[{"page": c[1]} for c in chunks],
    embeddings=embeddings,
)

def retrieve(question, k=TOP_K):
    q_emb = embedder.encode([question]).tolist()
    res = collection.query(query_embeddings=q_emb, n_results=k)
    return list(zip(res["documents"][0], [m["page"] for m in res["metadatas"][0]]))

# ---------------- 3. Load your fine-tuned SLM ----------------
print(f"Loading {CKPT_PATH} on {DEVICE} ...")
ckpt = torch.load(CKPT_PATH, map_location="cpu", weights_only=False)
slm = GPT(GPTConfig(**ckpt["model_args"]))
state = ckpt["model"]
for key in list(state.keys()):
    if key.startswith("_orig_mod."):
        state[key[len("_orig_mod."):]] = state.pop(key)
slm.load_state_dict(state)
slm.eval().to(DEVICE)
del ckpt
enc = tiktoken.get_encoding("gpt2")

def ask_slm(question, passages):
    context = "\n".join(p for p, _ in passages)
    # Same format used in fine-tuning (Alpaca): Instruction + Input + Response
    prompt = (
        f"### Instruction:\nAnswer the question using only the context. {question}\n"
        f"### Input:\n{context}\n### Response:\n"
    )
    ids = enc.encode(prompt, allowed_special={"<|endoftext|>"})
    ids = ids[-(slm.config.block_size - MAX_NEW_TOKENS):]  # keep room for the answer
    x = torch.tensor(ids, dtype=torch.long, device=DEVICE)[None, :]
    with torch.no_grad():
        y = slm.generate(x, MAX_NEW_TOKENS, temperature=0.4, top_k=40)
    out = enc.decode(y[0].tolist()[len(ids):], )
    out = out.split("<|endoftext|>")[0].split("### Instruction")[0]
    return out.strip() or "(no answer generated)"

# ---------------- 4. Optional: Qwen3 via Ollama ----------------
def ask_qwen(question, passages):
    import ollama
    context = "\n\n".join(f"[Page {pg}] {p}" for p, pg in passages)
    msg = (
        "Answer the question using only the context below. "
        "If the answer is not in the context, say you don't know.\n\n"
        f"Context:\n{context}\n\nQuestion: {question} /no_think"
    )
    r = ollama.chat(model=OLLAMA_MODEL, messages=[{"role": "user", "content": msg}])
    text = r["message"]["content"]
    return re.sub(r"<think>.*?</think>", "", text, flags=re.S).strip()

# ---------------- 5. Chat UI ----------------
def chat(message, history, backend):
    if backend.startswith("Qwen"):
        passages = retrieve(message, k=4)
        answer = ask_qwen(message, passages)
    else:
        passages = retrieve(message, k=TOP_K)
        answer = ask_slm(message, passages)
    sources = "\n\n".join(f"**Page {pg}:** {p[:300]}..." for p, pg in passages)
    return f"{answer}\n\n---\n**Retrieved context**\n\n{sources}"

demo = gr.ChatInterface(
    fn=chat,
    additional_inputs=[
        gr.Dropdown(
            ["My SLM (nanoGPT)", "Qwen3-8B (Ollama)"],
            value="My SLM (nanoGPT)",
            label="Answer with",
        )
    ],
    title=f"RAG chatbot: {os.path.basename(PDF_PATH)}",
    description="Ask questions about the PDF. Retrieved passages are shown under each answer.",
)

if __name__ == "__main__":
    demo.launch()
