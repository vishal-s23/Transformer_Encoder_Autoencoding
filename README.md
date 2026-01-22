# Transformer Encoder – Autoencoding (Masked Language Model)

This mini-lab walks through building a Transformer encoder, training it for masked language modeling (MLM), and repurposing the same encoder for sentence classification. It highlights how self-attention captures global context without any recurrence and contrasts the encoder against a simple feed-forward baseline.

---

## 🧠 Architecture Overview

```
[Token IDs]
    │
[Embedding] + [Positional Encoding]
    │
┌── Transformer Encoder Layer (×L) ────────────────────────────┐
│  ┌────────────┐   ┌───────────────┐   ┌────────────┐         │
│  │ Multi-Head │   │ Add & Layer   │   │ Feed-Forward│        │
│  │ Self-      │──▶│ Norm          │──▶│ Network     │▶ Add & │
│  │ Attention  │   └───────────────┘   └────────────┘  Layer  │
│  └────────────┘                                         Norm │
└──────────────────────────────────────────────────────────────┘
    │
[LayerNorm Output]
    │
  ┌─────┴────────────┐
  │                  │
[MLM Head]       [CLS Head]
(Reconstruct)    (Classify)
```

*Self-attention* lets every token reason about every other token in a single step, avoiding the sequential bottlenecks of RNNs/CNNs. Autoencoding uses the encoder output to predict the masked tokens, forcing it to learn contextual representations.

---

## 📚 Dataset (Lab Samples)

| Student ID | Masked Input | Expected Reconstruction |
|------------|--------------|--------------------------|
| SAMPLE1    | Transformers use **[MASK]** attention | Transformers use **self** attention |
| SAMPLE4    | Exercise improves **[MASK]** health | Exercise improves **mental** health |
| SAMPLE7    | Neural networks have **[MASK]** layers | Neural networks have **hidden** layers |
| SAMPLE10   | Solar power is a **[MASK]** source | Solar power is a **renewable** source |

The repo encodes all 10 SAMPLE rows from the prompt and also includes a tiny sentiment-like classification set to reuse the encoder.

---

## 🗂️ Repository Layout

```
transformer-encoder-autoencoding/
├── attention.py               # Multi-head self-attention
├── encoder.py                 # Transformer encoder stack
├── positional_encoding.py     # Sine/cos positional encoding
├── train_mlm.py               # MLM + classification training loop
├── visualize_attention.ipynb  # Heatmap + positional encoding viz
├── results/                   # Metrics, reconstructions, attention dump
└── README.md
```

---

## 🚀 Quickstart

1. **Install dependencies** (Python ≥3.9):
   ```bash
   pip install torch matplotlib seaborn jupyter
   ```

2. **Train MLM + classifier**
   ```bash
   python train_mlm.py
   ```
   This script:
   - Builds vocab from the lab samples
   - Trains MLM head (reconstruction)
   - Fine-tunes CLS head (binary classification)
   - Compares against a simple feed-forward baseline
   - Saves outputs in `results/`

3. **Inspect outputs**
   - `results/sample_reconstructions.txt` – text reconstructions per student ID
   - `results/metrics.json` – Transformer vs baseline accuracy
   - `results/last_attention.pt` – final-layer attention (for visualization)

---

## 📊 Sample Output

Contents of `results/sample_reconstructions.txt` will resemble:
```
SAMPLE1: transformers use self attention
SAMPLE2: mars is called the red planet
...
```
Classification metrics (example):
```json
{
  "classification_accuracy": 0.83,
  "baseline_accuracy": 0.58,
  "vocab_size": 68
}
```
(Exact numbers vary because of random initialization.)

---

## 🔍 Attention & Positional Encoding Visualization

Open `visualize_attention.ipynb` after running training:

1. Load `results/last_attention.pt` to inspect the stored attention map.
2. Overlay the token labels to see which words influenced the reconstruction.
3. Compare heads/layers and export heatmaps (add screenshots to your report in `results/`).
4. The notebook also plots the sine-cos positional encodings to illustrate how positions are encoded globally.

> 📸 **Report requirement**: Take screenshots of the generated heatmaps and place them under `results/attention_heatmap.png` (or similar) for easy inclusion in submissions.

---

## 🧪 Baseline vs Transformer

| Model | Encoder | Classification Accuracy |
|-------|---------|------------------------|
| Baseline FFN | Mean-pooled embeddings + MLP | ~55–65% |
| Transformer Encoder | 2 layers, 4 heads | ~75–90% |

The Transformer typically outperforms the baseline thanks to multi-head self-attention capturing global context for the CLS representation.

---

## 🧩 Key Takeaways

1. **Self-attention** captures relationships between any two tokens in O(1) sequential depth.
2. **Autoencoding** via MLM teaches contextual embeddings by reconstructing masked tokens.
3. **Positional encoding** injects order information without recurrence.
4. **Shared encoder, multiple heads** makes it easy to plug the same representation into downstream tasks (classification, generation, etc.).

---

## ✅ Next Ideas

1. Increase dataset size and observe how attention heads specialize.
2. Add token-type embeddings or segment IDs for paired sentences.
3. Implement decoder side for sequence-to-sequence autoencoding.
4. Swap in Hugging Face tokenizers to handle real-world corpora.

Enjoy experimenting with Transformers! ✨
