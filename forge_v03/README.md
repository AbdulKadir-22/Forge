# Forge 0.3

Decoder-only Transformer language model (GPT-style) trained on character-level Tiny Shakespeare.

## Architecture (Defaults)

- `vocab_size`: 65 (reuses `tokenizer.py` / `checkpoints/forge02_tokenizer.json`)
- `context_length`: 128
- `d_model`: 128
- `num_layers`: 4
- `num_heads`: 4 (`head_dim=32`)
- `d_ff`: 512 (GELU)
- `dropout`: 0.1
- Pre-LayerNorm, residual connections, learnable positional embeddings, causal mask
- Weight tying: `lm_head.weight = embedding.token_emb.weight`
- Unique parameters: **818,048**

## Files

- `data.py` — Tokenizer reuse, train/val splits (90/10), shifted next-token batching `(x, y)`
- `model.py` — `Embedding`, `causal_attention`, `MultiHeadAttention`, `FFN`, `TransformerBlock`, `Forge03`
- `train.py` — AdamW, linear warmup + cosine decay, grad clipping, best-val checkpointing, loss curve plot
- `generate.py` — Autoregressive generation with temperature and top-k sampling
- `benchmark.py` — Compare & benchmark Forge 0.1, Forge 0.2, and Forge 0.3 (val loss, PPL, BPC, speed, samples)

## Commands

```bash
# Phase 1: data pipeline check
python3 -m forge_v03.data

# Phase 2: model shape / weight-tying / causal-mask check
python3 -m forge_v03.model

# Phase 3: overfit 4 sequences
python3 -m forge_v03.train --overfit --max-steps 200

# Phase 4: training (smoke test / full run)
python3 -m forge_v03.train --max-steps 200 --eval-interval 50 --eval-batches 20 --no-save
python3 -m forge_v03.train --max-steps 4000 --batch-size 64 --eval-interval 250 --eval-batches 40

# Phase 5: generation
python3 -m forge_v03.generate --prompt "ROMEO:" --temperature 0.8 --top-k 10 --max-new-tokens 300

# Phase 6: benchmark against Forge 0.1 & Forge 0.2
python3 -m forge_v03.benchmark --gen-tokens 200 --temperature 0.8 --top-k 10
```

## Results

*(To be updated after full training, generation, and v0.2 comparison.)*
