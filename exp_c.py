"""
실험 C: 데이터 크기 학습 곡선
- 변수: train_size (1k / 5k / 20k / 50k / 82k)
- 고정: LSTM, hidden=128, embed=64, dropout=0.5
- 평가: valid_acc best checkpoint, seed 3개 평균±표준편차
- test: 최종 best config (largest train_size 기준)에 한 번만 사용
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
    build_loaders, PAD_TOKEN,
    train_valid_test_split, SentimentDataset, make_collate_fn,
)
from torch.utils.data import DataLoader
from model import RNNClassifier
from train import train_one_epoch, evaluate

# ── 고정 하이퍼파라미터 ──────────────────────────────────
SEEDS       = [42, 123]
EPOCHS      = 30
EARLY_STOP  = 7   # valid_acc 개선 없으면 중단
BATCH_SIZE  = 256
EMBED_DIM   = 64
HIDDEN_DIM  = 128
DROPOUT     = 0.5
TRAIN_SIZES = [1_000, 5_000, 20_000, 50_000, 82_000]

CONFIGS = [
    {"name": "last hidden",          "pooling": "last", "bidirectional": False},
    {"name": "mean pooling",         "pooling": "mean", "bidirectional": False},
    {"name": "mean pooling + bidir", "pooling": "mean", "bidirectional": True},
]

TRAIN_FILE = "nsmc_train.txt"
TEST_FILE  = "nsmc_test.txt"
TOTAL_POOL = 100_000   # train+valid 합산 풀
VALID_SIZE = 18_000    # 풀에서 고정 valid


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def make_loader(data, word2idx, shuffle, batch_size=BATCH_SIZE):
    dataset = SentimentDataset(data, word2idx)
    collate_fn = make_collate_fn(word2idx[PAD_TOKEN])
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, collate_fn=collate_fn)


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
    for _ in range(EPOCHS):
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

    # ── 데이터 로드 및 전처리 ──────────────────────────────
    set_seed(42)
    raw = load_data(TRAIN_FILE)
    raw = [(preprocess_text(s), y) for s, y in raw]
    raw = [(s, y) for s, y in raw if s.strip()]
    random.shuffle(raw)
    pool = raw[:TOTAL_POOL]          # 100k 고정 풀

    valid_data = pool[-VALID_SIZE:]  # 뒤 18k → valid (고정)
    train_pool = pool[:-VALID_SIZE]  # 앞 82k → train 풀

    # test 데이터 (마지막에만 사용)
    test_raw = load_data(TEST_FILE)
    test_raw = [(preprocess_text(s), y) for s, y in test_raw]
    test_raw = [(s, y) for s, y in test_raw if s.strip()]
    set_seed(42); random.shuffle(test_raw)
    test_data = test_raw[:10_000]

    # vocab: train 풀 전체 기준으로 고정 (모든 실험에서 동일)
    word2idx = build_vocab(train_pool, min_freq=2)
    print(f"vocab size: {len(word2idx)}  |  valid: {len(valid_data)}  |  test: {len(test_data)}\n")

    valid_loader = make_loader(valid_data, word2idx, shuffle=False)

    # ── 결과 저장 ──────────────────────────────────────────
    # results[config_name][train_size] = [acc_seed1, acc_seed2, acc_seed3]
    results = {c["name"]: {sz: [] for sz in TRAIN_SIZES} for c in CONFIGS}
    best_states = {}  # (config_name, train_size, seed) → state_dict

    # ── 실험 루프 ──────────────────────────────────────────
    for train_size in TRAIN_SIZES:
        print(f"\n{'='*60}")
        print(f"  train_size = {train_size:,}")
        print(f"{'='*60}")
        for config in CONFIGS:
            accs = []
            for seed in SEEDS:
                set_seed(seed)
                train_data = random.sample(train_pool, train_size)
                acc, state = run_once(config, train_data, valid_loader, word2idx, device)
                accs.append(acc)
                best_states[(config["name"], train_size, seed)] = state
                print(f"  [{config['name']:22s}] seed={seed}  valid_acc={acc:.4f}")
            results[config["name"]][train_size] = accs

    # ── 결과 테이블 ────────────────────────────────────────
    col = 22
    header = f"{'train_size':>10} | " + " | ".join(f"{c['name']:^{col}}" for c in CONFIGS)
    print(f"\n{'='*len(header)}")
    print("  실험 C 결과: best valid_acc (mean ± std, n=3 seeds)")
    print(f"{'='*len(header)}")
    print(header)
    print("-" * len(header))
    for sz in TRAIN_SIZES:
        row = f"{sz:>10,} | "
        for config in CONFIGS:
            accs = results[config["name"]][sz]
            row += f"{np.mean(accs):.4f} ± {np.std(accs):.4f}".center(col) + " | "
        print(row)
    print(f"{'='*len(header)}")

    # ── bidir이 last hidden을 처음 앞서는 구간 탐색 ──────
    print("\n[bidir > last hidden 구간]")
    for sz in TRAIN_SIZES:
        last_mean = np.mean(results["last hidden"][sz])
        bidir_mean = np.mean(results["mean pooling + bidir"][sz])
        marker = " ← 역전" if bidir_mean > last_mean else ""
        print(f"  {sz:>8,}개: last={last_mean:.4f}  bidir={bidir_mean:.4f}{marker}")

    # ── test 평가 (최대 train_size, 가장 좋은 config만) ───
    print("\n[최종 test 평가 — train_size=82k, best valid config 기준]")
    max_sz = TRAIN_SIZES[-1]
    best_config_name = max(
        CONFIGS,
        key=lambda c: np.mean(results[c["name"]][max_sz])
    )["name"]
    best_seed = SEEDS[
        np.argmax([results[best_config_name][max_sz][i] for i in range(len(SEEDS))])
    ]
    best_config = next(c for c in CONFIGS if c["name"] == best_config_name)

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
    model.load_state_dict({k: v.to(device) for k, v in best_states[(best_config_name, max_sz, best_seed)].items()})

    test_loader = make_loader(test_data, word2idx, shuffle=False)
    criterion = nn.CrossEntropyLoss()
    test_loss, test_acc = evaluate(model, test_loader, criterion, device)
    print(f"  config : {best_config_name}")
    print(f"  seed   : {best_seed}")
    print(f"  test_loss={test_loss:.4f}  test_acc={test_acc:.4f}")


if __name__ == "__main__":
    main()
