## nanoGPT
## SLM Karpathy Shakespear Model Training

## Follow below steps to start the model training

## Phase 1: Get the code and set up the environment

(base) sanjeev@webmaster-ai shakespeare % git clone https://github.com/mohena-com/nanoGPT.git -b DEV_1.0
(base) sanjeev@webmaster-ai shakespeare % cd nanoGPT
(base) sanjeev@webmaster-ai nanoGPT % python -m venv venv
(base) sanjeev@webmaster-ai nanoGPT % source venv/bin/activate
(venv) (base) sanjeev@webmaster-ai nanoGPT % pip install torch numpy transformers datasets tiktoken tqdm

## Phase 2: Prepare the Shakespeare dataset
(venv) (base) sanjeev@webmaster-ai nanoGPT % python data/shakespeare_char/prepare.py
length of dataset in characters: 1,115,394
all the unique characters:
 !$&',-.3:;?ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz
vocab size: 65
train has 1,003,854 tokens
val has 111,540 tokens

## Phase 3: Train  on 24 GB McBOOk
export PYTORCH_ENABLE_MPS_FALLBACK=1
python3 train.py config/train_shakespeare_char.py --device=mps --compile=False --eval_iters=20 --log_interval=10 --batch_size=64 --block_size=256 --n_layer=6 --n_head=6 --n_embd=384 --max_iters=5000 --lr_decay_iters=5000 --dropout=0.2

## Phase 4: Generate Shakespeare Text 
python3 sample.py --out_dir=out-shakespeare-char --device=mps --num_samples=3 --max_new_tokens=500

## Ollama
ollama serve &
ollama run qwen2.5:7b
/bye

## RAG 
mkdir ~/slm-rag && cd ~/slm-rag
python3 -m venv venv
source venv/bin/activate
pip install ollama sentence-transformers chromadb gradio pypdf



(base) sanjeev@webmaster-ai nanoGPT % cd "/Volumes/Extreme SSD/webmaster-ai/shakespeare/nanoGPT"
(base) sanjeev@webmaster-ai nanoGPT % git pull
(base) sanjeev@webmaster-ai nanoGPT % source venv/bin/activate
(venv) (base) sanjeev@webmaster-ai nanoGPT %

python3 data/chat/prepare.py
export PYTORCH_ENABLE_MPS_FALLBACK=1
python3 train.py config/finetune_chat.py --device=mps --compile=False --dtype=float32


ls -lh out-chat
python3 sample.py --out_dir=out-chat --device=mps --start=$'### Instruction:\nExplain what a neural network is.\n### Response:\n' --max_new_tokens=200 --num_samples=1

pip install sentence-transformers chromadb gradio pypdf