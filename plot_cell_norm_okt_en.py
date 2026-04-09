"""
Cell State Norm 시각화
- plot_cell_norm_okt.png : 한국어 Okt 형태소 분석
- plot_cell_norm_en.png  : 영어 IMDb
각각 1장씩, 동일 규격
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

EPOCHS = 30; EARLY_STOP = 7; BATCH_SIZE = 256
EMBED_DIM = 64; HIDDEN_DIM = 128; DROPOUT = 0.5


def set_seed(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)


def make_loader(data, word2idx, shuffle):
    ds = SentimentDataset(data, word2idx)
    return DataLoader(ds, batch_size=BATCH_SIZE, shuffle=shuffle,
                      collate_fn=make_collate_fn(word2idx[PAD_TOKEN]))


def train_model(train_data, valid_data, word2idx, device):
    model = RNNClassifier(
        vocab_size=len(word2idx), embed_dim=EMBED_DIM, hidden_dim=HIDDEN_DIM,
        num_classes=2, pad_idx=word2idx[PAD_TOKEN], dropout=DROPOUT,
        pooling="last", bidirectional=False,
    ).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.005)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=5, factor=0.5)
    loader = make_loader(train_data, word2idx, shuffle=True)
    valid_loader = make_loader(valid_data, word2idx, shuffle=False)

    best_acc, best_state, no_imp = 0.0, None, 0
    for epoch in range(EPOCHS):
        train_one_epoch(model, loader, criterion, optimizer, device)
        _, acc = evaluate(model, valid_loader, criterion, device)
        scheduler.step(acc)
        print(f"  epoch {epoch+1:02d}  valid_acc={acc:.4f}")
        if acc > best_acc:
            best_acc = acc
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            no_imp = 0
        else:
            no_imp += 1
            if no_imp >= EARLY_STOP:
                print(f"  early stop")
                break

    model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    model.eval()
    print(f"  best valid_acc={best_acc:.4f}")
    return model


def get_cell_norms(tokens, model, word2idx):
    W_ih = model.rnn.weight_ih_l0.detach().cpu()
    W_hh = model.rnn.weight_hh_l0.detach().cpu()
    b_ih = model.rnn.bias_ih_l0.detach().cpu()
    b_hh = model.rnn.bias_hh_l0.detach().cpu()
    H = HIDDEN_DIM
    h = torch.zeros(H); c = torch.zeros(H)
    norms = []
    for token in tokens:
        idx = word2idx.get(token, word2idx[PAD_TOKEN])
        x = model.embedding.weight[idx].detach().cpu()
        gates = W_ih @ x + W_hh @ h + b_ih + b_hh
        c = torch.sigmoid(gates[H:2*H]) * c + torch.sigmoid(gates[2*H:3*H]) * torch.tanh(gates[:H])
        h = torch.sigmoid(gates[3*H:]) * torch.tanh(c)
        norms.append(c.norm().item())
    return norms


def save_plot(sentences, model, word2idx, title, fname, font_family):
    plt.rcParams["font.family"] = font_family
    plt.rcParams.update({"font.size": 11, "figure.dpi": 130})

    line_styles = ["-o", "-s", "-^"]
    colors = ["#2196F3", "#F44336", "#4CAF50"]

    fig, ax = plt.subplots(figsize=(9, 5))
    for (label, tokens), ls, color in zip(sentences.items(), line_styles, colors):
        norms = get_cell_norms(tokens, model, word2idx)
        ax.plot(range(len(tokens)), norms, ls, label=label, color=color, linewidth=2, markersize=7)
        for i, (t, n) in enumerate(zip(tokens, norms)):
            ax.annotate(t, (i, n), textcoords="offset points",
                        xytext=(0, 8), ha="center", fontsize=9, color=color)

    ax.set_xlabel("토큰 위치" if font_family == "NanumGothic" else "Token position")
    ax.set_ylabel("셀 상태 노름 ‖c‖" if font_family == "NanumGothic" else "Cell state norm ‖c‖")
    ax.set_title(title)
    ax.legend(loc="upper left"); ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(fname)
    plt.close()
    print(f"저장 완료: {fname}")


# ──────────────────────────────────────────────────────────
# 한국어 Okt
# ──────────────────────────────────────────────────────────
def run_korean_okt(device):
    print("\n[1/2] 한국어 Okt 모델 학습 중...")
    from konlpy.tag import Okt
    okt = Okt()

    raw = load_data("nsmc_train.txt")
    raw = [(preprocess_text(s), y) for s, y in raw]
    raw = [(s, y) for s, y in raw if s.strip()]
    set_seed(42); random.shuffle(raw)
    pool = raw[:25_000]

    print("  Okt 형태소 분석 중 (25k)...")
    okt_pool = []
    for i, (s, y) in enumerate(pool):
        tokens = okt.morphs(s)
        joined = " ".join(tokens)
        if joined.strip():
            okt_pool.append((joined, y))
        if (i + 1) % 5000 == 0:
            print(f"  {i+1}/25000")

    valid_data = okt_pool[-5_000:]
    train_pool = okt_pool[:-5_000]
    word2idx = build_vocab(train_pool, min_freq=2)
    train_data = random.sample(train_pool, 20_000)
    model = train_model(train_data, valid_data, word2idx, device)

    # 시각화용 문장 — Okt로 직접 토크나이징
    raw_sents = {
        "긍정: '정말 좋았어'":       "이 영화 정말 좋았어",
        "부정: '좋지 않았어'":       "이 영화 생각보다 좋지 않았어",
        "이중부정: '나쁘지 않았어'": "이 영화 생각보다 나쁘지 않았어",
    }
    tokenized = {
        label: okt.morphs(preprocess_text(sent))
        for label, sent in raw_sents.items()
    }

    save_plot(tokenized, model, word2idx,
              title="토큰별 Cell State Norm 변화 (한국어 · Okt 형태소)",
              fname="plot_cell_norm_okt.png",
              font_family="NanumGothic")


# ──────────────────────────────────────────────────────────
# 영어 IMDb
# ──────────────────────────────────────────────────────────
def run_english(device):
    print("\n[2/2] 영어 IMDb 모델 학습 중...")

    raw = load_data("imdb_train.txt")
    raw = [(preprocess_text(s), y) for s, y in raw if preprocess_text(s).strip()]
    set_seed(42); random.shuffle(raw)
    pool = raw[:25_000]
    valid_data = pool[-5_000:]
    train_pool = pool[:-5_000]
    word2idx = build_vocab(train_pool, min_freq=2)
    train_data = random.sample(train_pool, 20_000)
    model = train_model(train_data, valid_data, word2idx, device)

    sentences = {
        "Positive: 'really good'":      ["this", "movie", "was", "really", "good"],
        "Negative: 'not that good'":    ["this", "movie", "was", "not", "that", "good"],
        "Double neg: 'not that bad'":   ["this", "movie", "was", "not", "that", "bad"],
    }

    save_plot(sentences, model, word2idx,
              title="Cell State Norm per Token (English · IMDb)",
              fname="plot_cell_norm_en.png",
              font_family="DejaVu Sans")


if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device: {device}")

    run_korean_okt(device)
    run_english(device)

    print("\n완료: plot_cell_norm_okt.png / plot_cell_norm_en.png")
