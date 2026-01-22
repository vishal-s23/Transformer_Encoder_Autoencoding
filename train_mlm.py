"""Train a tiny Transformer encoder for masked language modeling and sentence classification."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Tuple

import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from encoder import TransformerEncoder

SPECIAL_TOKENS = {
    "pad": "[pad]",
    "mask": "[mask]",
    "cls": "[cls]",
    "sep": "[sep]",
    "unk": "[unk]",
}

MLM_DATA = [
    {"id": "SAMPLE1", "masked": "Transformers use [MASK] attention", "target": "Transformers use self attention"},
    {"id": "SAMPLE2", "masked": "Mars is called the [MASK] planet", "target": "Mars is called the red planet"},
    {"id": "SAMPLE3", "masked": "Online learning improves [MASK] access", "target": "Online learning improves educational access"},
    {"id": "SAMPLE4", "masked": "Exercise improves [MASK] health", "target": "Exercise improves mental health"},
    {"id": "SAMPLE5", "masked": "Cricket is a [MASK] sport", "target": "Cricket is a popular sport"},
    {"id": "SAMPLE6", "masked": "Python is a [MASK] language", "target": "Python is a programming language"},
    {"id": "SAMPLE7", "masked": "Neural networks have [MASK] layers", "target": "Neural networks have hidden layers"},
    {"id": "SAMPLE8", "masked": "Trees reduce [MASK] pollution", "target": "Trees reduce air pollution"},
    {"id": "SAMPLE9", "masked": "Robots perform [MASK] tasks", "target": "Robots perform repetitive tasks"},
    {"id": "SAMPLE10", "masked": "Solar power is a [MASK] source", "target": "Solar power is a renewable source"},
]

CLASSIFICATION_DATA = [
    ("Transformers feel magical", 1),
    ("Attention heads confuse me", 0),
    ("Autoencoders are brilliant", 1),
    ("Training failed miserably", 0),
    ("Great results from the encoder", 1),
    ("This dataset is terrible", 0),
]


def normalize_text(text: str) -> str:
    text = text.replace("[MASK]", f" {SPECIAL_TOKENS['mask']} ")
    text = text.replace(",", " ").replace(".", " ")
    text = " ".join(text.split())
    return text.lower()


def tokenize(text: str) -> List[str]:
    return normalize_text(text).split()


def build_vocab(sentences: List[str]) -> Tuple[Dict[str, int], Dict[int, str]]:
    vocab = {token: idx for idx, token in enumerate(SPECIAL_TOKENS.values())}
    idx = len(vocab)
    for sentence in sentences:
        for token in tokenize(sentence):
            if token not in vocab:
                vocab[token] = idx
                idx += 1
    inv_vocab = {idx: token for token, idx in vocab.items()}
    return vocab, inv_vocab


def encode_sentence(sentence: str, vocab: Dict[str, int], max_len: int) -> List[int]:
    tokens = [SPECIAL_TOKENS["cls"]] + tokenize(sentence) + [SPECIAL_TOKENS["sep"]]
    ids = [vocab.get(tok, vocab[SPECIAL_TOKENS["unk"]]) for tok in tokens]
    if len(ids) < max_len:
        ids += [vocab[SPECIAL_TOKENS["pad"]]] * (max_len - len(ids))
    else:
        ids = ids[:max_len]
    return ids


def build_padding_mask(batch_ids: torch.Tensor, pad_idx: int) -> torch.Tensor:
    return (batch_ids != pad_idx).int()


def prepare_mlm_tensors(vocab: Dict[str, int], max_len: int):
    inputs, labels, attention_masks = [], [], []
    for row in MLM_DATA:
        masked_ids = encode_sentence(row["masked"], vocab, max_len)
        target_ids = encode_sentence(row["target"], vocab, max_len)
        label_ids = [-100] * max_len
        for idx, token_id in enumerate(masked_ids):
            if token_id == vocab[SPECIAL_TOKENS["mask"]]:
                label_ids[idx] = target_ids[idx]
        inputs.append(masked_ids)
        labels.append(label_ids)
        attention_masks.append([1 if token_id != vocab[SPECIAL_TOKENS["pad"]] else 0 for token_id in masked_ids])
    return (
        torch.tensor(inputs, dtype=torch.long),
        torch.tensor(labels, dtype=torch.long),
        torch.tensor(attention_masks, dtype=torch.long),
    )


def prepare_classification_tensors(vocab: Dict[str, int], max_len: int):
    inputs, attention_masks, labels = [], [], []
    for sentence, label in CLASSIFICATION_DATA:
        ids = encode_sentence(sentence, vocab, max_len)
        mask = [1 if token_id != vocab[SPECIAL_TOKENS["pad"]] else 0 for token_id in ids]
        inputs.append(ids)
        attention_masks.append(mask)
        labels.append(label)
    return (
        torch.tensor(inputs, dtype=torch.long),
        torch.tensor(attention_masks, dtype=torch.long),
        torch.tensor(labels, dtype=torch.long),
    )


def decode_tokens(token_ids: List[int], inv_vocab: Dict[int, str]) -> str:
    tokens = [inv_vocab.get(idx, SPECIAL_TOKENS["unk"]) for idx in token_ids]
    cleaned = [tok for tok in tokens if tok not in SPECIAL_TOKENS.values()]
    return " ".join(cleaned)


class BaselineFFN(nn.Module):
    def __init__(self, vocab_size: int, hidden_dim: int = 64, num_classes: int = 2) -> None:
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, hidden_dim)
        self.classifier = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, num_classes),
        )

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        embeds = self.embedding(input_ids)
        mask = attention_mask.unsqueeze(-1).float()
        summed = (embeds * mask).sum(dim=1)
        lengths = mask.sum(dim=1).clamp(min=1.0)
        pooled = summed / lengths
        return self.classifier(pooled)


def train_loop(model, head, dataloader, optimizer, criterion, device, task: str) -> float:
    model.train()
    head.train()
    total_loss = 0.0
    for input_ids, labels, attention_mask in dataloader:
        input_ids = input_ids.to(device)
        labels = labels.to(device)
        attention_mask = attention_mask.to(device)
        padding_mask = attention_mask.unsqueeze(1)

        optimizer.zero_grad()
        encoded = model(input_ids, padding_mask)
        if task == "mlm":
            logits = head(encoded)
            loss = criterion(logits.view(-1, logits.size(-1)), labels.view(-1))
        else:
            cls_repr = encoded[:, 0]
            logits = head(cls_repr)
            loss = criterion(logits, labels)
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
    return total_loss / len(dataloader)


def evaluate_classifier(model, head, dataloader, device) -> float:
    model.eval()
    head.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for input_ids, labels, attention_mask in dataloader:
            input_ids = input_ids.to(device)
            labels = labels.to(device)
            attention_mask = attention_mask.to(device)
            padding_mask = attention_mask.unsqueeze(1)
            encoded = model(input_ids, padding_mask)
            logits = head(encoded[:, 0])
            preds = logits.argmax(dim=-1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)
    return correct / max(total, 1)


def evaluate_baseline(baseline: nn.Module, dataloader, device) -> float:
    baseline.train()  # small dataset -> keep dropout disabled
    optimizer = torch.optim.Adam(baseline.parameters(), lr=1e-3)
    criterion = nn.CrossEntropyLoss()
    for _ in range(200):
        for input_ids, labels, attention_mask in dataloader:
            input_ids = input_ids.to(device)
            labels = labels.to(device)
            attention_mask = attention_mask.to(device)
            optimizer.zero_grad()
            logits = baseline(input_ids, attention_mask)
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()
    baseline.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for input_ids, labels, attention_mask in dataloader:
            input_ids = input_ids.to(device)
            labels = labels.to(device)
            attention_mask = attention_mask.to(device)
            logits = baseline(input_ids, attention_mask)
            preds = logits.argmax(dim=-1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)
    return correct / max(total, 1)


def run_reconstructions(
    model,
    head,
    mlm_inputs,
    attention_masks,
    vocab,
    inv_vocab,
    device,
) -> List[str]:
    model.eval()
    head.eval()
    outputs = []
    with torch.no_grad():
        for row, input_ids in enumerate(mlm_inputs):
            ids = input_ids.unsqueeze(0).to(device)
            mask = attention_masks[row].unsqueeze(0).to(device)
            encoded = model(ids, mask.unsqueeze(1))
            logits = head(encoded)
            preds = logits.argmax(dim=-1).cpu().squeeze(0)
            reconstructed = []
            mask_idx = vocab[SPECIAL_TOKENS["mask"]]
            for idx, token_id in enumerate(input_ids):
                if token_id == mask_idx:
                    token_id = preds[idx].item()
                reconstructed.append(token_id)
            text = decode_tokens(reconstructed, inv_vocab)
            outputs.append(text)
    return outputs


def main() -> None:
    torch.manual_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    max_len = 20

    all_sentences = [row["masked"] for row in MLM_DATA] + [row["target"] for row in MLM_DATA]
    all_sentences += [sentence for sentence, _ in CLASSIFICATION_DATA]
    vocab, inv_vocab = build_vocab(all_sentences)

    mlm_inputs, mlm_labels, mlm_masks = prepare_mlm_tensors(vocab, max_len)
    cls_inputs, cls_masks, cls_labels = prepare_classification_tensors(vocab, max_len)

    mlm_loader = DataLoader(TensorDataset(mlm_inputs, mlm_labels, mlm_masks), batch_size=4, shuffle=True)
    cls_loader = DataLoader(TensorDataset(cls_inputs, cls_labels, cls_masks), batch_size=2, shuffle=True)

    encoder_model = TransformerEncoder(
        vocab_size=len(vocab),
        max_len=max_len,
        num_layers=2,
        d_model=128,
        num_heads=4,
        dim_feedforward=256,
        dropout=0.1,
    ).to(device)

    mlm_head = nn.Linear(128, len(vocab)).to(device)
    cls_head = nn.Sequential(nn.Linear(128, 64), nn.ReLU(), nn.Linear(64, 2)).to(device)

    mlm_optimizer = torch.optim.Adam(list(encoder_model.parameters()) + list(mlm_head.parameters()), lr=1e-3)
    mlm_criterion = nn.CrossEntropyLoss(ignore_index=-100)

    for epoch in range(200):
        loss = train_loop(encoder_model, mlm_head, mlm_loader, mlm_optimizer, mlm_criterion, device, task="mlm")
        if (epoch + 1) % 50 == 0:
            print(f"[MLM] Epoch {epoch + 1:03d}, Loss: {loss:.4f}")

    cls_optimizer = torch.optim.Adam(list(encoder_model.parameters()) + list(cls_head.parameters()), lr=1e-3)
    cls_criterion = nn.CrossEntropyLoss()
    for epoch in range(150):
        loss = train_loop(encoder_model, cls_head, cls_loader, cls_optimizer, cls_criterion, device, task="cls")
        if (epoch + 1) % 50 == 0:
            print(f"[CLS] Epoch {epoch + 1:03d}, Loss: {loss:.4f}")

    cls_accuracy = evaluate_classifier(encoder_model, cls_head, cls_loader, device)
    baseline = BaselineFFN(vocab_size=len(vocab)).to(device)
    baseline_accuracy = evaluate_baseline(baseline, cls_loader, device)

    reconstructions = run_reconstructions(
        encoder_model,
        mlm_head,
        mlm_inputs,
        mlm_masks,
        vocab,
        inv_vocab,
        device,
    )

    results_dir = Path("results")
    results_dir.mkdir(exist_ok=True)
    metrics = {
        "classification_accuracy": cls_accuracy,
        "baseline_accuracy": baseline_accuracy,
        "vocab_size": len(vocab),
    }
    (results_dir / "metrics.json").write_text(json.dumps(metrics, indent=2))

    recon_lines = [f"{row['id']}: {text}" for row, text in zip(MLM_DATA, reconstructions)]
    (results_dir / "sample_reconstructions.txt").write_text("\n".join(recon_lines))

    # Save last attention weights for visualization.
    torch.save(encoder_model.latest_attention, results_dir / "last_attention.pt")

    print("Classification accuracy (Transformer):", cls_accuracy)
    print("Classification accuracy (Baseline FFN):", baseline_accuracy)
    print("Sample reconstructions saved to results/sample_reconstructions.txt")


if __name__ == "__main__":
    main()
