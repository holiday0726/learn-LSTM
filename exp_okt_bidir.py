"""
Okt + LSTM + bidirectional (last hidden) 학습 곡선
- pooling=last, bidirectional=True (mean pooling 없음)
- 한국어 NSMC, Okt 형태소 분석
- 단일 라인 시각화
"""
import random
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker

import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import ReduceLROnPlateau

torch.backends.cudnn.enabled = False

from dataset import load_data, preprocess_text, build_vocab, SentimentDataset, make_collate_fn, PAD_TOKEN
from torch.utils.data import DataLoader
from model import RNNClassifier
from train import train_one_epoch, evaluate

plt.rcParams["font.family"] = "NanumGothic"
plt.rcParams.update({"font.size": 12, "figure.dpi": 130})

SEEDS       = [42, 123]
EPOCHS      = 30
EARLY_STOP  = 7
BATCH_SIZE  = 256
EMBED_DIM   = 64
HIDDEN_DIM  = 128
DROPOUT     = 0.5
TRAIN_SIZES = [1_000, 3_000, 8_000, 15_000, 20_000]
POOL_SIZE   = 25_000
VALID_SIZE  = 5_000


def set_seed(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)


def make_loader(data, word2idx, shuffle):
    ds = SentimentDataset(data, word2idx)
    return DataLoader(ds, batch_size=BATCH_SIZE, shuffle=shuffle,
                      collate_fn=make_collate_fn(word2idx[PAD_TOKEN]))


def run_once(train_data, valid_loader, word2idx, device):
    model = RNNClassifier(
        vocab_size=len(word2idx), embed_dim=EMBED_DIM, hidden_dim=HIDDEN_DIM,
        num_classes=2, pad_idx=word2idx[PAD_TOKEN], dropout=DROPOUT,
        pooling="last", bidirectional=True,
    ).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=0.005)
    scheduler = ReduceLROnPlateau(optimizer, patience=5, factor=0.5)
    loader = make_loader(train_data, word2idx, shuffle=True)

    best_acc, no_imp = 0.0, 0
    for epoch in range(EPOCHS):
        train_one_epoch(model, loader, criterion, optimizer, device)
        _, acc = evaluate(model, valid_loader, criterion, device)
        scheduler.step(acc)
        if acc > best_acc:
            best_acc = acc
            no_imp = 0
        else:
            no_imp += 1
            if no_imp >= EARLY_STOP:
                print(f"      early stop @ epoch {epoch+1}")
                break
    return best_acc


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device: {device}")

    # ── 데이터 로드 ───────────────────────────────────────
    print("\n데이터 로드 중...")
    raw = load_data("nsmc_train.txt")
    raw = [(preprocess_text(s), y) for s, y in raw]
    raw = [(s, y) for s, y in raw if s.strip()]
    set_seed(42); random.shuffle(raw)
    pool = raw[:POOL_SIZE]

    # ── Okt 형태소 분석 (1회) ─────────────────────────────
    print(f"Okt 형태소 분석 중 ({POOL_SIZE:,}개)...")
    from konlpy.tag import Okt
    okt = Okt()
    okt_pool = []
    for i, (s, y) in enumerate(pool):
        tokens = okt.morphs(s)
        joined = " ".join(tokens)
        if joined.strip():
            okt_pool.append((joined, y))
        if (i + 1) % 5000 == 0:
            print(f"  {i+1:,}/{POOL_SIZE:,}")
    print(f"  완료: {len(okt_pool):,}개\n")

    valid_data = okt_pool[-VALID_SIZE:]
    train_pool = okt_pool[:-VALID_SIZE]
    word2idx = build_vocab(train_pool, min_freq=2)
    valid_loader = make_loader(valid_data, word2idx, shuffle=False)
    print(f"vocab={len(word2idx):,}  valid={len(valid_data):,}\n")

    # ── 학습 곡선 ─────────────────────────────────────────
    means, stds = [], []
    for sz in TRAIN_SIZES:
        accs = []
        for seed in SEEDS:
            set_seed(seed)
            td = random.sample(train_pool, min(sz, len(train_pool)))
            acc = run_once(td, valid_loader, word2idx, device)
            accs.append(acc)
            print(f"  train_size={sz:>6,}  seed={seed}  valid_acc={acc:.4f}")
        means.append(np.mean(accs))
        stds.append(np.std(accs))
        print(f"  → mean={np.mean(accs):.4f}  std={np.std(accs):.4f}\n")

    # ── 결과 테이블 ───────────────────────────────────────
    print(f"{'='*40}")
    print(f"{'train_size':>10}  {'valid_acc':>10}  {'std':>8}")
    print(f"{'-'*40}")
    for sz, m, s in zip(TRAIN_SIZES, means, stds):
        print(f"{sz:>10,}  {m:>10.4f}  {s:>8.4f}")
    print(f"{'='*40}")

    # ── 시각화 ────────────────────────────────────────────
    fig, ax = plt.subplots(figsize=(8, 5))

    ax.plot(TRAIN_SIZES, means, "-o", color="#9B59B6",
            linewidth=2.5, markersize=8, label="Okt + LSTM + Bidir (last)")
    ax.fill_between(TRAIN_SIZES,
                    [m - s for m, s in zip(means, stds)],
                    [m + s for m, s in zip(means, stds)],
                    alpha=0.2, color="#9B59B6")

    for x, y in zip(TRAIN_SIZES, means):
        ax.annotate(f"{y:.4f}", (x, y),
                    textcoords="offset points", xytext=(0, 10),
                    ha="center", fontsize=10)

    ax.set_xlabel("Train size")
    ax.set_ylabel("Best valid accuracy")
    ax.set_title("Okt 형태소 + LSTM Bidirectional (last hidden)\n한국어 NSMC 학습 곡선")
    ax.xaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"{int(x):,}"))
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig("plot_okt_bidir.png", bbox_inches="tight")
    print("\n저장 완료: plot_okt_bidir.png")


if __name__ == "__main__":
    main()
