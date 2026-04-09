"""
Tokenizer 비교 실험: space vs Okt (형태소 분석)
- Exp C와 동일한 형태: train_size vs valid_acc 학습 곡선
- Okt 전처리는 한 번만 수행 후 재사용
- Early stopping: patience=7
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

from dataset import (
    load_data, preprocess_text, build_vocab,
    SentimentDataset, make_collate_fn, PAD_TOKEN,
)
from torch.utils.data import DataLoader
from model import RNNClassifier
from train import train_one_epoch, evaluate

plt.rcParams["font.family"] = "NanumGothic"
plt.rcParams.update({"font.size": 12, "figure.dpi": 130})

# ── 하이퍼파라미터 ────────────────────────────────────────
SEEDS       = [42, 123]
EPOCHS      = 30
EARLY_STOP  = 7
BATCH_SIZE  = 256
EMBED_DIM   = 64
HIDDEN_DIM  = 128
DROPOUT     = 0.5

TRAIN_SIZES = [1_000, 3_000, 8_000, 15_000, 20_000]
TOTAL_POOL  = 25_000
VALID_SIZE  = 5_000

TRAIN_FILE  = "nsmc_train.txt"

CONFIGS = [
    {"name": "last hidden",          "pooling": "last", "bidirectional": False},
    {"name": "mean pooling",         "pooling": "mean", "bidirectional": False},
    {"name": "mean pooling + bidir", "pooling": "mean", "bidirectional": True},
]

COLORS = {
    "last hidden": "#4C72B0",
    "mean pooling": "#DD8452",
    "mean pooling + bidir": "#55A868",
}


def set_seed(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)


def make_loader(data, word2idx, shuffle):
    ds = SentimentDataset(data, word2idx)
    return DataLoader(ds, batch_size=BATCH_SIZE, shuffle=shuffle,
                      collate_fn=make_collate_fn(word2idx[PAD_TOKEN]))


def run_once(config, train_data, valid_loader, word2idx, device):
    model = RNNClassifier(
        vocab_size=len(word2idx), embed_dim=EMBED_DIM, hidden_dim=HIDDEN_DIM,
        num_classes=2, pad_idx=word2idx[PAD_TOKEN], dropout=DROPOUT,
        pooling=config["pooling"], bidirectional=config["bidirectional"],
    ).to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=0.005)
    scheduler = ReduceLROnPlateau(optimizer, patience=5, factor=0.5)
    loader = make_loader(train_data, word2idx, shuffle=True)

    best_acc, no_imp = 0.0, 0
    for epoch in range(EPOCHS):
        train_loss, train_acc = train_one_epoch(model, loader, criterion, optimizer, device)
        valid_loss, valid_acc = evaluate(model, valid_loader, criterion, device)
        scheduler.step(valid_loss)

        if valid_acc > best_acc:
            best_acc = valid_acc
            no_imp = 0
        else:
            no_imp += 1
            if no_imp >= EARLY_STOP:
                print(f"      early stop at epoch {epoch+1}")
                break

    return best_acc


def apply_okt(data):
    """Okt 형태소 분석 적용 (한 번만 호출)"""
    from konlpy.tag import Okt
    okt = Okt()
    result = []
    for i, (s, y) in enumerate(data):
        tokens = okt.morphs(s)
        joined = " ".join(tokens)
        if joined.strip():
            result.append((joined, y))
        if (i + 1) % 2000 == 0:
            print(f"  Okt tokenizing... {i+1}/{len(data)}")
    print(f"  Okt tokenizing... {len(data)}/{len(data)} done")
    return result


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device: {device}")

    # ── 데이터 로드 ───────────────────────────────────────
    set_seed(42)
    raw = load_data(TRAIN_FILE)
    raw = [(preprocess_text(s), y) for s, y in raw]
    raw = [(s, y) for s, y in raw if s.strip()]
    random.shuffle(raw)
    pool = raw[:TOTAL_POOL]

    # ── space 토크나이저 (이미 공백 분리 상태) ────────────
    space_valid = pool[-VALID_SIZE:]
    space_train_pool = pool[:-VALID_SIZE]
    space_vocab = build_vocab(space_train_pool, min_freq=2)
    print(f"[space] vocab={len(space_vocab)}, train_pool={len(space_train_pool)}, valid={len(space_valid)}")

    # ── Okt 토크나이저 (전체 풀을 한 번만 변환) ──────────
    print("\nOkt 전처리 시작 (전체 풀)...")
    okt_pool = apply_okt(pool)
    okt_valid = okt_pool[-VALID_SIZE:]
    okt_train_pool = okt_pool[:-VALID_SIZE]
    okt_vocab = build_vocab(okt_train_pool, min_freq=2)
    print(f"[okt]   vocab={len(okt_vocab)}, train_pool={len(okt_train_pool)}, valid={len(okt_valid)}")

    # ── 실험 루프 ─────────────────────────────────────────
    # results[tokenizer][config_name] = [acc_at_size1, acc_at_size2, ...]
    tokenizers = {
        "space": (space_train_pool, space_valid, space_vocab),
        "Okt":   (okt_train_pool,   okt_valid,   okt_vocab),
    }
    results = {tok: {c["name"]: [] for c in CONFIGS} for tok in tokenizers}

    for tok_name, (train_pool, valid_data, word2idx) in tokenizers.items():
        valid_loader = make_loader(valid_data, word2idx, shuffle=False)
        print(f"\n{'='*60}")
        print(f"  Tokenizer: {tok_name}")
        print(f"{'='*60}")

        for sz in TRAIN_SIZES:
            print(f"\n  train_size = {sz:,}")
            for config in CONFIGS:
                accs = []
                for seed in SEEDS:
                    set_seed(seed)
                    td = random.sample(train_pool, min(sz, len(train_pool)))
                    acc = run_once(config, td, valid_loader, word2idx, device)
                    accs.append(acc)
                    print(f"    [{config['name']:22s}] seed={seed}  valid_acc={acc:.4f}")
                results[tok_name][config["name"]].append(np.mean(accs))

    # ── 결과 테이블 ───────────────────────────────────────
    print(f"\n{'='*70}")
    print(f"{'결과 요약':^70}")
    print(f"{'='*70}")
    for tok_name in tokenizers:
        print(f"\n[{tok_name}]")
        print(f"  {'train_size':>10} | {'last hidden':>12} | {'mean pooling':>12} | {'mean+bidir':>12}")
        print(f"  {'-'*55}")
        for i, sz in enumerate(TRAIN_SIZES):
            row = f"  {sz:>10,} |"
            for config in CONFIGS:
                row += f" {results[tok_name][config['name']][i]:>12.4f} |"
            print(row)

    # ── 시각화 ────────────────────────────────────────────
    fig, axes = plt.subplots(1, 2, figsize=(14, 6), sharey=True)
    line_styles = {"space": "-", "Okt": "--"}
    markers = {"space": "o", "Okt": "s"}

    # 왼쪽: config별 비교 (space=실선, Okt=점선)
    ax = axes[0]
    for tok_name in tokenizers:
        for config in CONFIGS:
            ax.plot(TRAIN_SIZES, results[tok_name][config["name"]],
                    linestyle=line_styles[tok_name], marker=markers[tok_name],
                    color=COLORS[config["name"]], linewidth=2, markersize=6,
                    label=f"{config['name']} ({tok_name})")
    ax.set_xlabel("Train size")
    ax.set_ylabel("Best valid accuracy")
    ax.set_title("Config별 토크나이저 비교\n(실선=space, 점선=Okt)")
    ax.xaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"{int(x):,}"))
    ax.legend(fontsize=8, loc="lower right")
    ax.grid(True, alpha=0.3)

    # 오른쪽: 토크나이저별 평균 (3 config 평균)
    ax2 = axes[1]
    for tok_name, ls, mk in [("space", "-", "o"), ("Okt", "--", "s")]:
        means = []
        for i in range(len(TRAIN_SIZES)):
            vals = [results[tok_name][c["name"]][i] for c in CONFIGS]
            means.append(np.mean(vals))
        color = "#4C72B0" if tok_name == "space" else "#DD8452"
        ax2.plot(TRAIN_SIZES, means, linestyle=ls, marker=mk, color=color,
                 linewidth=2.5, markersize=8, label=f"{tok_name} (3-config avg)")
        for x, y in zip(TRAIN_SIZES, means):
            ax2.annotate(f"{y:.4f}", (x, y), textcoords="offset points",
                         xytext=(0, 10), ha="center", fontsize=9, color=color)
    ax2.set_xlabel("Train size")
    ax2.set_title("토크나이저별 평균 성능\n(3 config 평균)")
    ax2.xaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"{int(x):,}"))
    ax2.legend(fontsize=10)
    ax2.grid(True, alpha=0.3)

    plt.suptitle("Exp Tokenizer: Space vs Okt 형태소 분석", fontsize=14, y=1.02)
    plt.tight_layout()
    plt.savefig("plot_exp_tokenizer.png", bbox_inches="tight")
    print(f"\n저장 완료: plot_exp_tokenizer.png")


if __name__ == "__main__":
    main()
