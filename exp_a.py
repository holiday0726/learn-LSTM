"""
실험 A: Pooling 방식 비교 (통제 실험)
- 변수: pooling (last hidden / mean / mean+bidir)
- 고정: LSTM, hidden=128, embed=64, dropout=0.5, train=82k
- 평가: valid_acc best checkpoint, seed 3개 평균±표준편차
- test: best config에 한 번만 사용
"""
import random
import numpy as np

import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import ReduceLROnPlateau

torch.backends.cudnn.enabled = False

from dataset import (
    load_data, preprocess_text, build_vocab,
    SentimentDataset, make_collate_fn, PAD_TOKEN,
)
from torch.utils.data import DataLoader
from model import RNNClassifier
from train import train_one_epoch, evaluate

# ── 고정 하이퍼파라미터 ──────────────────────────────────
SEEDS      = [42, 123, 777]
EPOCHS     = 30
EARLY_STOP = 7
BATCH_SIZE = 256
EMBED_DIM  = 64
HIDDEN_DIM = 128
DROPOUT    = 0.5
TRAIN_SIZE = 82_000

CONFIGS = [
    {"name": "last hidden",          "pooling": "last", "bidirectional": False},
    {"name": "mean pooling",         "pooling": "mean", "bidirectional": False},
    {"name": "mean pooling + bidir", "pooling": "mean", "bidirectional": True},
]

TRAIN_FILE = "nsmc_train.txt"
TEST_FILE  = "nsmc_test.txt"
TOTAL_POOL = 100_000
VALID_SIZE = 18_000


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def make_loader(data, word2idx, shuffle):
    dataset = SentimentDataset(data, word2idx)
    collate_fn = make_collate_fn(word2idx[PAD_TOKEN])
    return DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=shuffle, collate_fn=collate_fn)


def run_once(config, train_data, valid_loader, word2idx, device):
    model = RNNClassifier(
        vocab_size=len(word2idx),
        embed_dim=EMBED_DIM,
        hidden_dim=HIDDEN_DIM,
        num_classes=2,
        pad_idx=word2idx[PAD_TOKEN],
        dropout=DROPOUT,
        pooling=config["pooling"],
        bidirectional=config["bidirectional"],
    ).to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=0.005)
    scheduler = ReduceLROnPlateau(optimizer, patience=5, factor=0.5)
    train_loader = make_loader(train_data, word2idx, shuffle=True)

    best_valid_acc = 0.0
    best_state = None
    no_improve = 0
    for epoch in range(EPOCHS):
        train_one_epoch(model, train_loader, criterion, optimizer, device)
        valid_loss, valid_acc = evaluate(model, valid_loader, criterion, device)
        scheduler.step(valid_loss)
        if valid_acc > best_valid_acc:
            best_valid_acc = valid_acc
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= EARLY_STOP:
                break

    return best_valid_acc, best_state


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device: {device}")

    # ── 데이터 준비 ───────────────────────────────────────
    set_seed(42)
    raw = load_data(TRAIN_FILE)
    raw = [(preprocess_text(s), y) for s, y in raw]
    raw = [(s, y) for s, y in raw if s.strip()]
    random.shuffle(raw)
    pool = raw[:TOTAL_POOL]

    valid_data = pool[-VALID_SIZE:]
    train_pool = pool[:-VALID_SIZE]

    test_raw = load_data(TEST_FILE)
    test_raw = [(preprocess_text(s), y) for s, y in test_raw]
    test_raw = [(s, y) for s, y in test_raw if s.strip()]
    set_seed(42); random.shuffle(test_raw)
    test_data = test_raw[:10_000]

    word2idx = build_vocab(train_pool, min_freq=2)
    print(f"vocab: {len(word2idx)}  train: {TRAIN_SIZE}  valid: {len(valid_data)}  test: {len(test_data)}\n")

    valid_loader = make_loader(valid_data, word2idx, shuffle=False)

    # ── 실험 루프 ─────────────────────────────────────────
    results = {c["name"]: [] for c in CONFIGS}
    best_states = {}

    for config in CONFIGS:
        print(f"[{config['name']}]")
        for seed in SEEDS:
            set_seed(seed)
            train_data = random.sample(train_pool, TRAIN_SIZE)
            acc, state = run_once(config, train_data, valid_loader, word2idx, device)
            results[config["name"]].append(acc)
            best_states[(config["name"], seed)] = state
            print(f"  seed={seed}  valid_acc={acc:.4f}")
        m, s = np.mean(results[config["name"]]), np.std(results[config["name"]])
        print(f"  → mean={m:.4f} ± std={s:.4f}\n")

    # ── 결과 테이블 ───────────────────────────────────────
    print(f"\n{'='*55}")
    print("  실험 A 결과: best valid_acc (mean ± std, n=3 seeds)")
    print(f"{'='*55}")
    print(f"{'config':<26} {'mean':>8} {'std':>8}  {'rank':>4}")
    print(f"{'-'*55}")
    ranked = sorted(CONFIGS, key=lambda c: -np.mean(results[c["name"]]))
    for rank, config in enumerate(ranked, 1):
        m = np.mean(results[config["name"]])
        s = np.std(results[config["name"]])
        print(f"  {config['name']:<24} {m:.4f}   {s:.4f}    {rank}")
    print(f"{'='*55}")

    # ── test 평가 (best config만) ─────────────────────────
    best_config = ranked[0]
    best_seed = SEEDS[np.argmax(results[best_config["name"]])]
    model = RNNClassifier(
        vocab_size=len(word2idx),
        embed_dim=EMBED_DIM,
        hidden_dim=HIDDEN_DIM,
        num_classes=2,
        pad_idx=word2idx[PAD_TOKEN],
        dropout=DROPOUT,
        pooling=best_config["pooling"],
        bidirectional=best_config["bidirectional"],
    ).to(device)
    model.load_state_dict({k: v.to(device) for k, v in best_states[(best_config["name"], best_seed)].items()})

    test_loader = make_loader(test_data, word2idx, shuffle=False)
    criterion = nn.CrossEntropyLoss()
    test_loss, test_acc = evaluate(model, test_loader, criterion, device)
    print(f"\n[최종 test — best config: {best_config['name']}, seed={best_seed}]")
    print(f"  test_loss={test_loss:.4f}  test_acc={test_acc:.4f}")


if __name__ == "__main__":
    main()
