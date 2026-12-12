import os, numpy as np, tiktoken
from datasets import load_dataset

enc = tiktoken.get_encoding("gpt2")
ds = load_dataset("tatsu-lab/alpaca")["train"]

def fmt(x):
    inp = f"\n### Input:\n{x['input']}" if x["input"] else ""
    return f"### Instruction:\n{x['instruction']}{inp}\n### Response:\n{x['output']}<|endoftext|>"

texts = [fmt(x) for x in ds]
n = int(len(texts) * 0.95)
for name, part in [("train", texts[:n]), ("val", texts[n:])]:
    ids = []
    for t in part:
        ids.extend(enc.encode(t, allowed_special={"<|endoftext|>"}))
    np.array(ids, dtype=np.uint16).tofile(os.path.join(os.path.dirname(__file__), f"{name}.bin"))