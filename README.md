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

## The attention model

`attention_model.py` is the first *trainable* model: the bigram plus causal
self-attention. It finally beats the bigram.

### Run it

```bash
source .venv/bin/activate
python attention_model.py
```

Expect the loss to fall from `~4.18` to `~2.34`, followed by a sample. Roughly
two minutes on the RX 6900 XT.

| model | val loss | gain |
|---|---|---|
| bigram | ~2.50 | — |
| attention only | **~2.34** | **−0.16** |

A modest gain, and that is the lesson. Attention alone buys less than you would
expect: it can only *mix* existing representations (a convex combination, so it
cannot even subtract), and there is no per-token nonlinear computation between
the embedding and the output. That is what the MLP is for. Residuals and
LayerNorm are what make deep stacks trainable. The next stage adds those one at
a time and measures each.

### What changed from the bigram

| # | change | why |
|---|---|---|
| 1 | `n_embd` (64) decoupled from `vocab_size` (65) | the representation is no longer the prediction |
| 2 | positional embeddings | without them attention is order-blind and *worse* than the bigram |
| 3 | one causal self-attention head | position `t` can read positions `0..t` |
| 4 | `lm_head`: `n_embd → vocab_size` | produces the scores |

Not there yet: multi-head, MLP, residual connections, LayerNorm, stacking.

### Files

| file | contains |
|---|---|
| `common.py` | data, tokenizer, batching, training loop, sampling, introspection |
| `attention_model.py` | **only the architecture** |

Everything non-architectural lives in `common.py`, so later stages
(`transformer.py`, `gpt.py`) differ from this one only in the model itself.

### Inspect the weights

```bash
python attention_model.py -v      # adds a value excerpt + min/max/mean/std
```

From Python:

```python
import common, attention_model as am
common.print_parameters(am.model, show_values=True)
```

The `std` column is the useful one: `1.0` for the embeddings (`N(0,1)`, a gather)
versus `~0.07` for the linear layers (kaiming, `±1/√fan_in`, a sum). After
training, embeddings whose `std` grew are doing work.

### Why this matters

This is the first model that genuinely uses context, so it is the reference
point for everything after it. Note how little the single head achieves — that
gap is the motivation for the next stage, where each of multi-head, MLP,
residual and LayerNorm gets added and measured separately.

## The affine model (no attention at all)

`affine_model.py` removes the attention head entirely. What is left is:

```
token idx -> embedding(n_embd) -> [+ position] -> lm_head -> softmax
```

With `block_size = 1` this is a bare lookup `token -> next token`, in 4–19
parameters. It is *not* the bigram: the bigram stores a full `V × V` table,
whereas here that table must be produced as a product of two thin matrices, so
it has rank at most `n_embd + 1`.

### Run it

```bash
python affine_model.py --segments learnable --alphabet 3 --n-embd 1
python affine_model.py --segments learnable --alphabet 4 --no-position
python affine_model.py --segments xor --n-embd 1
python affine_model.py --sweep-alphabet        # periods 1..6 in one table
python affine_model.py -v                      # dump weights
```

`--alphabet k` sets the period of the learnable pattern: `1` = `aaaa`,
`2` = `abab`, `3` = `abcabc`, `4` = `abcdabcd`, …

### What it shows

**Every period is learned with `n_embd = 1`.** That refutes the natural guess
that a k-cycle needs rank k−1:

| period | pattern | vocab | params | rank | loss |
|---|---|---|---|---|---|
| 1 | `a` | 1 | 4 | 1 | 0.0000 |
| 3 | `abc` | 3 | 10 | 2 | 0.0002 |
| 6 | `abcdef` | 6 | 19 | 2 | 0.0026 |

The reason: with `n_embd = 1` the embedding is a scalar `s`, so
`logits[i][j] = aⱼ·sᵢ + bⱼ`. Each row is a point on a **line** through logit
space; as `s` varies the argmax walks the upper envelope of V lines and visits
up to V tokens. **Low rank limits how well the distribution is calibrated, not
which token wins** — softmax and argmax discard everything except the ordering.

### The three-way comparison that motivates attention

For the XOR task, sweeping `block_size` isolates what each piece contributes:

| model | `block_size` | xor loss | floor | gap | why |
|---|---|---|---|---|---|
| affine | 1 | 1.4176 | 1.3842 | **+0.03** | at the floor: the answer isn't in 1 token |
| affine | 2 | 1.4502 | **0.0000** | **+1.45** | answer *is* in the window, but unreachable |
| attention | 3 | 0.5248 | 0.0000 | **+0.52** | positions now mix → partial success |

`floor` is the empirical conditional entropy of the next character given the
last `block_size` tokens — the best *any* model could do with that window. So
`gap = model − floor` isolates architectural limitation from missing
information.

The second row is the decisive one: with `block_size = 2` the floor drops to
**zero**, so the information is fully present, yet the affine model stays at
1.45 because **it never mixes positions**. That is exactly, measurably, what
attention buys.

### Files

| file | contains |
|---|---|
| `synthetic.py` | the toy corpora and the measurements (`floor`, per-segment loss, transition table) |
| `affine_model.py` | embedding → affine → logits. Nothing else |
| `micro_attention_model.py` | the same corpora with the attention head, at `n_embd=6` / `block_size=3` |

Both experiments share `synthetic.py`, so their numbers are directly
comparable.

### Why this matters

The progression is now quantitative rather than rhetorical:

```
affine      no position mixing        periodic ✓   xor ✗ (at the floor)
attention   mixing, no nonlinearity   periodic ✓   xor plateau 0.52
+ MLP       adds nonlinearity         periodic ✓   xor ?
```

## License

Dual licensed, at your option, under either of:

- [GPL-3.0](LICENSE) — see `LICENSE`
- [MIT](LICENSE-MIT) — see `LICENSE-MIT`

In other words: you may use this code under the terms of the GPL-3.0,
or under the much more permissive terms of the MIT license. Pick
whichever suits you.
