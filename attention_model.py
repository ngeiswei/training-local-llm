# attention_model.py — v1: the bigram, plus causal self-attention.
#
# What changed relative to bigram.py:
#   1. embedding dim (n_embd) is now DECOUPLED from vocab_size
#   2. positional embeddings, so the model knows the order of tokens
#   3. one causal self-attention head, so position t can read positions 0..t
#   4. a linear head projecting n_embd -> vocab_size to produce logits
#
# What is NOT here yet (added in later stages):
#   multiple heads, feed-forward, residual connections, LayerNorm, stacking.
#
# All the non-architecture machinery (data, batching, training, sampling,
# parameter printing) lives in common.py.
import torch
import torch.nn as nn
from torch.nn import functional as F

import common

# --------------------------------------------------------------------------
# this experiment's configuration
# --------------------------------------------------------------------------
SEED = 1337

n_embd = 64          # width of the representation (was vocab_size in the bigram)
n_head = 1           # single head for now; head_size = n_embd

CFG = common.Config(
    block_size=32,   # context length: how far back a token may look
    batch_size=64,
    max_steps=3000,
    lr=1e-3,
)


# --------------------------------------------------------------------------
# one causal self-attention head
# --------------------------------------------------------------------------
class Head(nn.Module):
    """Single head of self-attention, with a causal mask."""

    def __init__(self, n_embd, head_size, block_size):
        super().__init__()
        self.key = nn.Linear(n_embd, head_size, bias=False)
        self.query = nn.Linear(n_embd, head_size, bias=False)
        self.value = nn.Linear(n_embd, head_size, bias=False)
        # registered as a buffer: it is not a parameter, but it moves with .to(device)
        self.register_buffer("tril", torch.tril(torch.ones(block_size, block_size)))

    def forward(self, x):
        B, T, C = x.shape
        k = self.key(x)                              # (B, T, head_size)
        print("k =", k)
        q = self.query(x)                            # (B, T, head_size)
        print("q =", q)
        v = self.value(x)
        print("v =", v)
        # affinity: how much does each token care about each other token
        wei = q @ k.transpose(-2, -1) * k.shape[-1] ** -0.5     # (B, T, T)
        print("wei (before mask) =", wei)
        # causal mask: -inf above the diagonal -> exp(-inf) = 0 after softmax
        wei = wei.masked_fill(self.tril[:T, :T] == 0, float("-inf"))
        print("wei (after mask) =", wei)
        wei = F.softmax(wei, dim=-1)
        print("wei (after softmax) =", wei)
        return wei @ self.value(x)                   # (B, T, head_size)


# --------------------------------------------------------------------------
# the model
# --------------------------------------------------------------------------
class AttentionModel(nn.Module):
    def __init__(self, vocab_size, block_size, n_embd=n_embd):
        super().__init__()
        self.token_embedding = nn.Embedding(vocab_size, n_embd)
        self.position_embedding = nn.Embedding(block_size, n_embd)
        # head_size == n_embd for a single head
        self.head = Head(n_embd, n_embd, block_size)
        self.lm_head = nn.Linear(n_embd, vocab_size)

    def forward(self, idx, targets=None):
        B, T = idx.shape
        tok = self.token_embedding(idx)                          # (B, T, n_embd)
        print("tok =", tok)
        pos = self.position_embedding(torch.arange(T, device=idx.device))  # (T, n_embd)
        print("pos =", pos)
        x = tok + pos                                            # broadcast over batch
        print("x (before head) =", x)
        x = self.head(x)                                         # (B, T, n_embd)
        print("x (after head) =", x)
        logits = self.lm_head(x)                                 # (B, T, vocab_size)

        if targets is None:
            return logits, None
        B, T, C = logits.shape
        loss = F.cross_entropy(logits.view(B * T, C), targets.view(B * T))
        return logits, loss


# --------------------------------------------------------------------------
# run it
# --------------------------------------------------------------------------
if __name__ == "__main__":
    common.set_seed(SEED)
    ds = common.load_tinyshakespeare()
    model = AttentionModel(ds.vocab_size, CFG.block_size).to(common.device)

    common.print_setup(ds, CFG, n_embd=n_embd, n_head=n_head)
    common.print_parameters(model, show_values=common.values_from_argv())
    print()

    common.train(model, ds, CFG)

    print("\n--- sample (temperature 1.0) ---")
    print(common.generate(model, ds, CFG, "ROMEO: ", 300))
    print("\n--- sample (temperature 0.5) ---")
    print(common.generate(model, ds, CFG, "ROMEO: ", 300, temperature=0.5))
