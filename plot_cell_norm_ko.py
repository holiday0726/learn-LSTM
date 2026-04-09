import random
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams["font.family"] = "NanumGothic"

import torch
import torch.nn as nn
torch.backends.cudnn.enabled = False

from dataset import load_data, preprocess_text, build_vocab, SentimentDataset, make_collate_fn, PAD_TOKEN
from torch.utils.data import DataLoader
from model import RNNClassifier
from train import train_one_epoch, evaluate

SEEDS = [42, 123]; EPOCHS = 30; EARLY_STOP = 7
BATCH_SIZE = 256; EMBED_DIM = 64; HIDDEN_DIM = 128; DROPOUT = 0.5
TRAIN_FILE = "nsmc_train.txt"


def set_seed(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)


def make_loader(data, word2idx, shuffle):
    ds = SentimentDataset(data, word2idx)
    return DataLoader(ds, batch_size=BATCH_SIZE, shuffle=shuffle,
                      collate_fn=make_collate_fn(word2idx[PAD_TOKEN]))


def load_pool():
    set_seed(42)
    raw = load_data(TRAIN_FILE)
    raw = [(preprocess_text(s), y) for s, y in raw if preprocess_text(s).strip()]
    random.shuffle(raw)
    pool = raw[:25_000]
    valid_data = pool[-5_000:]
    train_pool = pool[:-5_000]
    return train_pool, valid_data, build_vocab(train_pool, min_freq=2)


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
    for _ in range(EPOCHS):
        train_one_epoch(model, loader, criterion, optimizer, device)
        _, acc = evaluate(model, valid_loader, criterion, device)
        scheduler.step(_)
        if acc > best_acc:
            best_acc = acc
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            no_imp = 0
        else:
            no_imp += 1
            if no_imp >= EARLY_STOP: break
    model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    return model


def get_cell_norms(sentence, model, word2idx):
    tokens = preprocess_text(sentence).split()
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
    return tokens, norms


if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device: {device}, 데이터 로드 중...")
    train_pool, valid_data, word2idx = load_pool()
    set_seed(42)
    train_data = random.sample(train_pool, 20_000)
    print("모델 학습 중...")
    model = train_model(train_data, valid_data, word2idx, device)
    model.eval()

    sentences = {
        "긍정: '정말 좋았어'":     "이 영화 정말 좋았어",
        "부정: '좋지 않았어'":     "이 영화 생각보다 좋지 않았어",
        "이중부정: '나쁘지 않았어'": "이 영화 생각보다 나쁘지 않았어",
    }
    line_styles = ["-o", "-s", "-^"]
    colors = ["#2196F3", "#F44336", "#4CAF50"]

    fig, ax = plt.subplots(figsize=(9, 5))
    for (label, sent), ls, color in zip(sentences.items(), line_styles, colors):
        tokens, norms = get_cell_norms(sent, model, word2idx)
        ax.plot(range(len(tokens)), norms, ls, label=label, color=color, linewidth=2, markersize=7)
        for i, (t, n) in enumerate(zip(tokens, norms)):
            ax.annotate(t, (i, n), textcoords="offset points",
                        xytext=(0, 8), ha="center", fontsize=9, color=color)

    ax.set_xlabel("토큰 위치")
    ax.set_ylabel("셀 상태 노름 ‖c‖")
    ax.set_title("토큰별 Cell State Norm 변화")
    ax.legend(loc="upper left"); ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig("plot_cell_norm_ko.png")
    print("저장 완료: plot_cell_norm_ko.png")
