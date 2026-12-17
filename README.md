# How to train your own LLM

## Setting up the environment

### PyTorch Prerequisites

1. Make sure you are under the `render` group, if not type and reboot:

```bash
sudo usermod -aG render "$USER"
```

2. Test that you can open your HIP compute interface

```bash
test -r /dev/kfd && test -w /dev/kfd && echo "kfd: rw OK" || echo "kfd: still no access"
```

which should output

```
kfd: rw OK
```

3. Setup Python environment


```bash
python3 -m venv .venv
source .venv/bin/activate
```

4. Update setuptools

```bash
pip install --upgrade pip wheel setuptools
```

5. Install PyTorch

```bash
pip install "torch==2.14.1" --index-url https://download.pytorch.org/whl/rocm7.2
```

6. Install NumPy

```bash
pip install numpy
```

7. Install Matplotlib (only needed for the visualizer)

```bash
pip install matplotlib
```

## Training the bigram model

`bigram.py` trains the smallest possible language model: a single
65×65 table that maps each character to a score for every possible
next character. It is called a *bigram* model because it only ever
looks at one character of context.

### Run it

```bash
source .venv/bin/activate
python bigram.py
```

The loss should fall from about `4.17` — the "no idea" baseline,
`ln(65)` — toward `2.5`, followed by a sample of text that looks
vaguely Shakespearean but is nonsense. That is expected: the model has
no memory beyond one character.

### What the table means

The table is a first-order Markov chain. Row `i` holds the scores for
whatever follows character `i`; after a softmax, that row *is* the
probability distribution `P(next | previous)`. The model is therefore
a 65-state transition matrix, learned by gradient descent.

The clearest signal is the cell at row `q`, column `u`: after training
it lights up, because the model discovered that `u` almost always
follows `q` in English. Nothing about that was programmed — it falls
out of the loss.

### Watch it learn

```bash
python viz_table.py all
```

This trains the model while snapshotting the table every 20 steps,
renders each snapshot as a heatmap, and stitches the frames into a
video. Outputs land in `viz/`:

| file | what it is |
|---|---|
| `table.mp4` | the animation, 150 frames |
| `table.gif` | the same, as a looping GIF |
| `contact_sheet.png` | twelve moments in one image |
| `table_history.npz` | the raw snapshots |

Each frame shows two views of the same table: the raw logits (red =
favoured, blue = disfavoured) and the row-wise softmax (yellow = high
probability). The title tracks the step, the loss, and what the model
currently thinks follows `q`.

![animated bigram table over training](viz/table.gif)
![bigram table over training](viz/contact_sheet.png)

The colour scale is fixed across all frames, so early frames look
washed out and later ones fill in — that is the table genuinely
gaining structure, not a rescaling artefact. Zoom in on the PNG to
read the axis labels; the rows for `q` and for space are the most
informative.

To re-render after changing colours or layout, without retraining:

```bash
python viz_table.py render
python viz_table.py encode
```

### Why this matters

The bigram cannot use context: its output depends only on the current
character. That is precisely the limitation that attention removes, so
this table is the baseline against which every later model is
measured.

## Attention

`attention.py` builds self-attention from first principles. It does not train
anything: it prints the intermediate matrices so the mechanism is visible.

### How to run

```bash
cd ~/Work/ngeiswei/training-local-llm
source .venv/bin/activate
python attention.py
```

The script walks through six steps, each a superset of the previous one:

| step | what it adds |
|---|---|
| 1–2 | a fixed average over past tokens — context with zero parameters |
| 3 | weights computed from the data (`x @ xᵀ`) instead of hardcoded |
| 4 | softmax, so each row becomes a distribution |
| 5 | causal mask, so no token can read the future |
| 6 | `Q`, `K`, `V` projections — the learnable version |

Every step is the same line,

```python
out = weights @ x
```

Only the source of `weights` changes.

### The one formula

```
out = softmax( Q K^T / sqrt(d) + mask ) V
```

- `Q K^T` scores every token against every other → an `(T, T)` matrix
- `/ sqrt(d)` keeps softmax out of saturation, so gradients survive
- `mask` is `-inf` in the upper triangle: `exp(-inf) = 0`, the future is invisible
- softmax turns each row into a distribution over which tokens to read
- `@ V` collects each token's weighted mix of values

### Two things that look like details but are not

**`-inf`, never `0`.** Filling the future with `0` leaves it a legitimate logit
(`exp(0) = 1`), so a third of the attention leaks forward. `-inf` forces exactly
zero.

**`/ sqrt(head_size)`, not `/ sqrt(n_embd)`.** Without it, `head_size` silently
becomes an attention-temperature knob: widening a head sharpens attention as a
side effect. The scaling decouples the two.

### Reading the output

- `xbow[0,3]` should equal the mean of `x[0,:4]` — that is the fixed average.
- In step 5, the upper triangle of the attention matrix prints as exactly `0.`,
  and row `i` has exactly `i+1` non-zeros.
- Step 6 introduces `48` parameters: three `4×4` projections, no bias.

### Why this matters

The bigram could not use context. Here position `t` finally sees positions
`0..t`. Next: put this into the model, add multiple heads, a feed-forward layer,
residuals and LayerNorm, and the loss drops below the bigram's `2.5`.

## License

Dual licensed, at your option, under either of:

- [GPL-3.0](LICENSE) — see `LICENSE`
- [MIT](LICENSE-MIT) — see `LICENSE-MIT`

In other words: you may use this code under the terms of the GPL-3.0,
or under the much more permissive terms of the MIT license. Pick
whichever suits you.
