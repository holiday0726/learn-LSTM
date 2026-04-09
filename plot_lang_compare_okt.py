"""
English (IMDb) vs Korean-space (NSMC) vs Korean-Okt (NSMC) 비교 시각화
- 왼쪽: 3그룹 bar chart (3 configs × 3 언어/토크나이저)
- 오른쪽: bump chart (config 순위 변화)
- Korean-Okt 결과는 이 스크립트에서 직접 학습
"""
import random
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


import torch
import torch.nn as nn
torch.backends.cudnn.enabled = False

from dataset import load_data, preprocess_text, build_vocab, SentimentDataset, make_collate_fn, PAD_TOKEN
from torch.utils.data import DataLoader
from model import RNNClassifier
from train import train_one_epoch, evaluate

plt.rcParams["font.family"] = "NanumGothic"
plt.rcParams.update({"font.size": 12, "figure.dpi": 130})

EPOCHS = 30; EARLY_STOP = 7; BATCH_SIZE = 256
EMBED_DIM = 64; HIDDEN_DIM = 128; DROPOUT = 0.5
TRAIN_SIZE = 20_000; POOL_SIZE = 25_000; VALID_SIZE = 5_000

CONFIGS = [
    {"name": "last hidden",          "pooling": "last", "bidirectional": False},
    {"name": "mean pooling",         "pooling": "mean", "bidirectional": False},
    {"name": "mean pooling + bidir", "pooling": "mean", "bidirectional": True},
]


def set_seed(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)


def make_loader(data, word2idx, shuffle):
    ds = SentimentDataset(data, word2idx)
    return DataLoader(ds, batch_size=BATCH_SIZE, shuffle=shuffle,
                      collate_fn=make_collate_fn(word2idx[PAD_TOKEN]))


def run_config(config, train_data, valid_loader, word2idx, device):
    model = RNNClassifier(
        vocab_size=len(word2idx), embed_dim=EMBED_DIM, hidden_dim=HIDDEN_DIM,
        num_classes=2, pad_idx=word2idx[PAD_TOKEN], dropout=DROPOUT,
        pooling=config["pooling"], bidirectional=config["bidirectional"],
    ).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.005)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=5, factor=0.5)
    loader = make_loader(train_data, word2idx, shuffle=True)

    best_acc, best_state, no_imp = 0.0, None, 0
    for epoch in range(EPOCHS):
        train_one_epoch(model, loader, criterion, optimizer, device)
        _, acc = evaluate(model, valid_loader, criterion, device)
        scheduler.step(acc)
        if acc > best_acc:
            best_acc = acc
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            no_imp = 0
        else:
            no_imp += 1
            if no_imp >= EARLY_STOP:
                break
    print(f"    [{config['name']:22s}]  valid_acc={best_acc:.4f}")
    return best_acc


def train_all_configs(pool, device, label=""):
    set_seed(42)
    random.shuffle(pool)
    valid_data = pool[-VALID_SIZE:]
    train_pool = pool[:-VALID_SIZE]
    word2idx = build_vocab(train_pool, min_freq=2)
    valid_loader = make_loader(valid_data, word2idx, shuffle=False)

    accs = []
    for config in CONFIGS:
        set_seed(42)
        train_data = random.sample(train_pool, TRAIN_SIZE)
        acc = run_config(config, train_data, valid_loader, word2idx, device)
        accs.append(acc)
    return accs


def apply_okt(data):
    from konlpy.tag import Okt
    okt = Okt()
    result = []
    for i, (s, y) in enumerate(data):
        tokens = okt.morphs(s)
        joined = " ".join(tokens)
        if joined.strip():
            result.append((joined, y))
        if (i + 1) % 5000 == 0:
            print(f"  Okt {i+1}/{len(data)}")
    return result


def main():
    device = torch.device("cuda:2" if torch.cuda.is_available() else "cpu")
    print(f"device: {device}\n")

    # ── 기존 결과 (hardcoded) ──────────────────────────────
    # IMDb (English, train=20k) — 이전 실험 결과
    imdb_acc = [0.8064, 0.8664, 0.8746]

    # NSMC space (Korean, train=20k) — 이전 실험 결과
    nsmc_space_acc = [0.7600, 0.7549, 0.7631]

    # ── Korean Okt 학습 ────────────────────────────────────
    print("[Korean Okt] 데이터 로드 중...")
    raw = load_data("nsmc_train.txt")
    raw = [(preprocess_text(s), y) for s, y in raw]
    raw = [(s, y) for s, y in raw if s.strip()]
    set_seed(42); random.shuffle(raw)
    pool = raw[:POOL_SIZE]

    print(f"  Okt 형태소 분석 중 ({POOL_SIZE:,}개)...")
    okt_pool = apply_okt(pool)
    print(f"  완료: {len(okt_pool)}개\n")

    print("[Korean Okt] 학습 시작...")
    nsmc_okt_acc = train_all_configs(okt_pool, device, label="Korean-Okt")

    # ── 결과 출력 ─────────────────────────────────────────
    print(f"\n{'='*60}")
    print(f"{'config':<24} {'English':>10} {'KO-space':>10} {'KO-okt':>10}")
    print(f"{'-'*60}")
    for i, c in enumerate(CONFIGS):
        print(f"{c['name']:<24} {imdb_acc[i]:>10.4f} {nsmc_space_acc[i]:>10.4f} {nsmc_okt_acc[i]:>10.4f}")
    print(f"{'='*60}")

    # ── 시각화 ────────────────────────────────────────────
    configs_label = ["last hidden", "mean pooling", "mean+bidir"]
    x = np.arange(len(configs_label))
    width = 0.25

    fig, axes = plt.subplots(1, 2, figsize=(15, 6))

    # 왼쪽: bar chart
    ax = axes[0]
    colors = ["#4C72B0", "#DD8452", "#55A868"]
    bars_en = ax.bar(x - width, imdb_acc,       width, label="English (IMDb)",   color=colors[0], alpha=0.85)
    bars_sp = ax.bar(x,         nsmc_space_acc,  width, label="Korean-space",     color=colors[1], alpha=0.85)
    bars_ok = ax.bar(x + width, nsmc_okt_acc,   width, label="Korean-Okt",       color=colors[2], alpha=0.85)

    for bars, vals in [(bars_en, imdb_acc), (bars_sp, nsmc_space_acc), (bars_ok, nsmc_okt_acc)]:
        for bar, v in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.003,
                    f"{v:.3f}", ha="center", va="bottom", fontsize=9)

    ax.set_xticks(x)
    ax.set_xticklabels(configs_label, rotation=10, ha="right")
    ax.set_ylabel("Test / Valid Accuracy")
    ax.set_title("English vs Korean-space vs Korean-Okt\n(train=20k, LSTM)")
    ax.set_ylim(0.70, 0.93)
    ax.legend()
    ax.grid(True, alpha=0.3, axis="y")

    # 오른쪽: bump chart (순위 변화)
    ax2 = axes[1]

    def get_ranks(accs):
        # 높은 acc = 낮은 순위번호 (1위)
        order = np.argsort(accs)[::-1]
        ranks = [0] * len(accs)
        for rank, idx in enumerate(order):
            ranks[idx] = rank + 1
        return ranks

    ranks_en = get_ranks(imdb_acc)
    ranks_sp = get_ranks(nsmc_space_acc)
    ranks_ok = get_ranks(nsmc_okt_acc)

    bump_colors = ["#E74C3C", "#E67E22", "#27AE60"]
    x_pos = [0, 1, 2]
    x_labels = ["영어 (SVO)", "한국어\n(space)", "한국어\n(Okt)"]

    for i, (cname, re, rs, ro, c) in enumerate(
            zip(configs_label, ranks_en, ranks_sp, ranks_ok, bump_colors)):
        ax2.plot(x_pos, [re, rs, ro], "-o", color=c, linewidth=2.5, markersize=10, label=cname)
        ax2.text(-0.15, re, f"{cname}\n(rank {re})", ha="right", va="center", fontsize=8, color=c)
        ax2.text(2.15,  ro, f"rank {ro}",            ha="left",  va="center", fontsize=8, color=c)

    ax2.set_xlim(-0.7, 2.7)
    ax2.set_ylim(0.5, 3.5)
    ax2.set_yticks([1, 2, 3])
    ax2.set_yticklabels(["1위", "2위", "3위"])
    ax2.invert_yaxis()
    ax2.set_xticks(x_pos)
    ax2.set_xticklabels(x_labels, fontsize=11)
    ax2.set_title("순위 변화: 언어 · 토크나이저 효과")
    ax2.grid(True, alpha=0.2, axis="y")
    ax2.legend(loc="upper right", fontsize=9)

    plt.tight_layout()
    plt.savefig("plot_lang_compare_okt.png", bbox_inches="tight")
    print("\n저장 완료: plot_lang_compare_okt.png")


if __name__ == "__main__":
    main()
