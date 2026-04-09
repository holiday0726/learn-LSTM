"""
LSTM 게이트 heatmap - 영어 IMDb 버전
"""
import random
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams.update({"font.size": 11, "figure.dpi": 130})

import torch
import torch.nn as nn
torch.backends.cudnn.enabled = False

from dataset import load_data, preprocess_text, build_vocab, SentimentDataset, make_collate_fn, PAD_TOKEN
from torch.utils.data import DataLoader
from model import RNNClassifier
from train import train_one_epoch, evaluate

EPOCHS = 30; EARLY_STOP = 7; BATCH_SIZE = 256
EMBED_DIM = 64; HIDDEN_DIM = 128; DROPOUT = 0.5
TRAIN_FILE = "imdb_train.txt"


def set_seed(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)


def make_loader(data, word2idx, shuffle):
    ds = SentimentDataset(data, word2idx)
    return DataLoader(ds, batch_size=BATCH_SIZE, shuffle=shuffle,
                      collate_fn=make_collate_fn(word2idx[PAD_TOKEN]))


def load_and_train():
    set_seed(42)
    raw = load_data(TRAIN_FILE)
    raw = [(preprocess_text(s), y) for s, y in raw if preprocess_text(s).strip()]
    random.shuffle(raw)
    pool = raw[:25_000]
    valid_data = pool[-5_000:]
    train_pool = pool[:-5_000]
    word2idx = build_vocab(train_pool, min_freq=2)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = RNNClassifier(
        vocab_size=len(word2idx), embed_dim=EMBED_DIM, hidden_dim=HIDDEN_DIM,
        num_classes=2, pad_idx=word2idx[PAD_TOKEN], dropout=DROPOUT,
        pooling="last", bidirectional=False,
    ).to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.005)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=5, factor=0.5)
    train_data = random.sample(train_pool, 20_000)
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
            if no_imp >= EARLY_STOP: break

    model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    model.eval()
    print(f"best valid_acc={best_acc:.4f}")
    return model, word2idx


def get_gates(sentence, model, word2idx):
    tokens = preprocess_text(sentence).split()
    W_ih = model.rnn.weight_ih_l0.detach().cpu()
    W_hh = model.rnn.weight_hh_l0.detach().cpu()
    b_ih = model.rnn.bias_ih_l0.detach().cpu()
    b_hh = model.rnn.bias_hh_l0.detach().cpu()
    H = HIDDEN_DIM
    h = torch.zeros(H); c = torch.zeros(H)
    f_vals, i_vals, o_vals = [], [], []
    for token in tokens:
        idx = word2idx.get(token, word2idx[PAD_TOKEN])
        x = model.embedding.weight[idx].detach().cpu()
        gates = W_ih @ x + W_hh @ h + b_ih + b_hh
        f = torch.sigmoid(gates[H:2*H]).mean().item()
        i = torch.sigmoid(gates[2*H:3*H]).mean().item()
        o = torch.sigmoid(gates[3*H:]).mean().item()
        g = torch.tanh(gates[:H])
        c = torch.sigmoid(gates[H:2*H]) * c + torch.sigmoid(gates[2*H:3*H]) * g
        h = torch.sigmoid(gates[3*H:]) * torch.tanh(c)
        f_vals.append(f); i_vals.append(i); o_vals.append(o)
    return tokens, f_vals, i_vals, o_vals


if __name__ == "__main__":
    print("Training on IMDb...")
    model, word2idx = load_and_train()

    sentences = {
        "Positive: 'this movie was really good'":   "this movie was really good",
        "Negative: 'this movie was not that good'": "this movie was not that good",
    }
    gate_names = ["forget", "input", "output"]

    fig, axes = plt.subplots(2, 1, figsize=(10, 7))
    vmin, vmax = 0.3, 0.8

    for ax, (title, sent) in zip(axes, sentences.items()):
        tokens, f, i, o = get_gates(sent, model, word2idx)
        data = np.array([f, i, o])
        im = ax.imshow(data, aspect="auto", cmap="RdYlGn", vmin=vmin, vmax=vmax)
        ax.set_xticks(range(len(tokens)))
        ax.set_xticklabels(tokens, fontsize=12)
        ax.set_yticks(range(3))
        ax.set_yticklabels(gate_names, fontsize=11)
        ax.set_title(title, fontsize=12, pad=8)
        for row in range(3):
            for col in range(len(tokens)):
                ax.text(col, row, f"{data[row, col]:.2f}",
                        ha="center", va="center", fontsize=11,
                        color="black", fontweight="bold")

    fig.subplots_adjust(hspace=0.55, bottom=0.15)
    cbar_ax = fig.add_axes([0.15, 0.04, 0.70, 0.025])
    fig.colorbar(im, cax=cbar_ax, orientation="horizontal", label="Gate activation")

    fig.suptitle("LSTM Gate Activations per Token (English / IMDb)", fontsize=14, y=1.01)
    plt.savefig("plot_gate_heatmap_en.png", bbox_inches="tight")
    print("Saved: plot_gate_heatmap_en.png")
