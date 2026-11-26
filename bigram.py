# bigram.py — the smallest possible "language model": context length 1.
import os, urllib.request, torch
import torch.nn as nn
from torch.nn import functional as F

torch.manual_seed(1337)

# ---------- 1. data ----------
URL = "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt"
PATH = "data/tinyshakespeare.txt"
os.makedirs("data", exist_ok=True)
if not os.path.exists(PATH):
    urllib.request.urlretrieve(URL, PATH)

text = open(PATH, encoding="utf-8").read()
print(f"text length: {len(text)}")
print(repr(text[:200]))

# ---------- 2. tokenizer (character level) ----------
chars = sorted(set(text))
vocab_size = len(chars)
stoi = {c: i for i, c in enumerate(chars)}
itos = {i: c for i, c in enumerate(chars)}
encode = lambda s: [stoi[c] for c in s]
decode = lambda ids: "".join(itos[i] for i in ids)
print(f"vocab size: {vocab_size}")
print("alphabet:", "".join(chars))

data = torch.tensor(encode(text), dtype=torch.long)
n = int(0.9 * len(data))
train_data, val_data = data[:n], data[n:]

# ---------- 3. batching ----------
block_size = 8      # context length (T)
batch_size = 32     # (B)
device = "cuda" if torch.cuda.is_available() else "cpu"

def get_batch(split):
    d = train_data if split == "train" else val_data
    ix = torch.randint(len(d) - block_size, (batch_size,))
    x = torch.stack([d[i   : i + block_size    ] for i in ix])
    y = torch.stack([d[i+1 : i + block_size + 1] for i in ix])
    return x.to(device), y.to(device)

# ---------- 4. the model ----------
class Bigram(nn.Module):
    def __init__(self):
        super().__init__()
        self.table = nn.Embedding(vocab_size, vocab_size)

    def forward(self, idx, targets=None):
        logits = self.table(idx)                 # (B, T, vocab)
        if targets is None:
            return logits, None
        B, T, C = logits.shape
        loss = F.cross_entropy(logits.view(B*T, C), targets.view(B*T))
        return logits, loss

model = Bigram().to(device)

print(f"parameters: {sum(p.numel() for p in model.parameters()):,}")
optimizer = torch.optim.AdamW(model.parameters(), lr=1e-2)

# ---------- 5. training loop ----------
@torch.no_grad()
def estimate_loss():
    model.eval()
    out = {}
    for split in ("train", "val"):
        L = torch.zeros(20)
        for k in range(20):
            xb, yb = get_batch(split)
            _, loss = model(xb, yb)
            L[k] = loss.item()
        out[split] = L.mean().item()
    model.train()
    return out

for step in range(3000):
    xb, yb = get_batch("train")
    _, loss = model(xb, yb)
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    optimizer.step()
    if step % 500 == 0:
        e = estimate_loss()
        print(f"step {step:4d} | train {e['train']:.4f} | val {e['val']:.4f}")

# ---------- 6. sample ----------
@torch.no_grad()
def generate(n=200):
    model.eval()
    idx = torch.zeros((1, 1), dtype=torch.long, device=device)
    for _ in range(n):
        logits, _ = model(idx)
        probs = F.softmax(logits[:, -1, :], dim=-1)
        idx = torch.cat((idx, torch.multinomial(probs, 1)), dim=1)
    return idx[0].tolist()

print("\n--- sample ---")
print(decode(generate()))

print(model.table)
