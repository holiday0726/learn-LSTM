"""mean pooling vs mean pooling + bidir이 같은 문장을 맞히는지 확인"""
import json
import random

import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import ReduceLROnPlateau

from dataset import (
    load_data, preprocess_text,
    train_valid_test_split, build_vocab,
    build_loaders, PAD_TOKEN,
)
from model import RNNClassifier
from train import evaluate

SEED = 42


def reset_seed():
    random.seed(SEED)
    torch.manual_seed(SEED)


def train_model(config, train_loader, valid_loader, word2idx, device):
    reset_seed()
    model = RNNClassifier(
        vocab_size=len(word2idx), embed_dim=16, hidden_dim=32, num_classes=2,
        pad_idx=word2idx[PAD_TOKEN], dropout=0.5,
        pooling=config["pooling"], bidirectional=config["bidirectional"],
    ).to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=0.005)
    scheduler = ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=3)

    best_valid_acc = 0.0
    best_state = None

    for epoch in range(30):
        model.train()
        for _, x, lengths, y in train_loader:
            x, lengths, y = x.to(device), lengths.to(device), y.to(device)
            loss = criterion(model(x, lengths), y)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

        model.eval()
        with torch.no_grad():
            val_loss = val_acc = val_n = 0
            for _, x, lengths, y in valid_loader:
                x, lengths, y = x.to(device), lengths.to(device), y.to(device)
                logits = model(x, lengths)
                val_loss += criterion(logits, y).item() * x.size(0)
                val_acc += (logits.argmax(1) == y).float().sum().item()
                val_n += x.size(0)
            val_loss /= val_n
            val_acc /= val_n

        scheduler.step(val_loss)
        if val_acc > best_valid_acc:
            best_valid_acc = val_acc
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

    if best_state:
        model.load_state_dict(best_state)
    return model


@torch.no_grad()
def get_predictions(model, loader, device):
    model.eval()
    results = []
    for sentences, x, lengths, y in loader:
        x, lengths, y = x.to(device), lengths.to(device), y.to(device)
        logits = model(x, lengths)
        probs = torch.softmax(logits, dim=1)
        preds = logits.argmax(1)
        for i in range(len(sentences)):
            results.append({
                "sentence": sentences[i],
                "true": y[i].item(),
                "pred": preds[i].item(),
                "conf": probs[i][preds[i].item()].item(),
                "correct": (preds[i] == y[i]).item(),
            })
    return results


def main():
    reset_seed()
    data = load_data("data_ko.json")
    data = [(preprocess_text(s), y) for s, y in data]
    random.shuffle(data)

    train_data, valid_data, test_data = train_valid_test_split(data)
    word2idx = build_vocab(data, min_freq=1)
    train_loader, valid_loader, test_loader = build_loaders(
        train_data, valid_data, test_data, word2idx, batch_size=8
    )
    device = torch.device("cpu")

    configs = [
        {"name": "mean pooling",         "pooling": "mean", "bidirectional": False},
        {"name": "mean pooling + bidir", "pooling": "mean", "bidirectional": True},
    ]

    all_results = {}
    for cfg in configs:
        model = train_model(cfg, train_loader, valid_loader, word2idx, device)
        preds = get_predictions(model, test_loader, device)
        all_results[cfg["name"]] = preds

    r1 = all_results["mean pooling"]
    r2 = all_results["mean pooling + bidir"]

    label = lambda v: "pos" if v == 1 else "neg"

    print(f"\n{'='*80}")
    print(f"{'문장':<30} {'정답':>5} {'mean':>6} {'bidir':>6} {'일치':>5}")
    print(f"{'='*80}")

    same_correct = same_wrong = diff = 0
    for a, b in zip(r1, r2):
        match = "O" if a["correct"] == b["correct"] else "X"
        if a["correct"] and b["correct"]:
            same_correct += 1
        elif not a["correct"] and not b["correct"]:
            same_wrong += 1
        else:
            diff += 1
        print(
            f"{a['sentence']:<30} "
            f"{label(a['true']):>5} "
            f"{'O' if a['correct'] else 'X':>3}({a['conf']:.2f}) "
            f"{'O' if b['correct'] else 'X':>3}({b['conf']:.2f}) "
            f"{match:>5}"
        )

    print(f"\n둘 다 정답: {same_correct}")
    print(f"둘 다 오답: {same_wrong}")
    print(f"결과 다름 : {diff}")
    print(f"overlap   : {(same_correct + same_wrong) / len(r1) * 100:.1f}%")


if __name__ == "__main__":
    main()
