"""
Experiment result visualization (4 plots)
1. Exp C - train_size vs valid_acc curve
2. Exp D - RNN vs LSTM 2x2 bar chart
3. LSTM gate heatmap (positive vs negative)
4. Cell state norm trajectory
"""
import random
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
from matplotlib.patches import Patch

import torch
import torch.nn as nn

torch.backends.cudnn.enabled = False

from dataset import load_data, preprocess_text, build_vocab, SentimentDataset, make_collate_fn, PAD_TOKEN
from torch.utils.data import DataLoader
from model import RNNClassifier
from train import train_one_epoch, evaluate

plt.rcParams.update({"font.size": 12, "figure.dpi": 120})

# ── Fixed hyperparameters ────────────────────────────────
SEEDS      = [42, 123]
EPOCHS     = 30
EARLY_STOP = 7
BATCH_SIZE = 256
EMBED_DIM  = 64
HIDDEN_DIM = 128
DROPOUT    = 0.5

TRAIN_FILE = "nsmc_train.txt"
COLORS = {"last hidden": "#4C72B0", "mean pooling": "#DD8452", "mean pooling + bidir": "#55A868"}

# Korean token → English display label
TOKEN_EN = {
    "이": "this", "영화": "movie", "정말": "really", "좋았어": "was good",
    "생각보다": "less than\nexpected", "좋지": "good(adj)", "않았어": "was not",
    "나쁘지": "bad(adj)", "보는": "watching", "내내": "throughout",
    "행복했어": "was happy", "별로였어": "was meh",
}


def set_seed(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)


def make_loader(data, word2idx, shuffle):
    ds = SentimentDataset(data, word2idx)
    return DataLoader(ds, batch_size=BATCH_SIZE, shuffle=shuffle,
                      collate_fn=make_collate_fn(word2idx[PAD_TOKEN]))


def train_model(config, train_data, valid_loader, word2idx, device, cell="lstm"):
    model = RNNClassifier(
        vocab_size=len(word2idx), embed_dim=EMBED_DIM, hidden_dim=HIDDEN_DIM,
        num_classes=2, pad_idx=word2idx[PAD_TOKEN], dropout=DROPOUT,
        pooling=config["pooling"], bidirectional=config["bidirectional"],
    ).to(device)
    if cell == "rnn":
        model.rnn = nn.RNN(EMBED_DIM, HIDDEN_DIM, batch_first=True,
                           bidirectional=config["bidirectional"]).to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.005)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=5, factor=0.5)
    loader = make_loader(train_data, word2idx, shuffle=True)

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
    return best_acc, best_state, model


def load_ko_pool(n_pool=25_000, valid_size=5_000):
    set_seed(42)
    raw = load_data(TRAIN_FILE)
    raw = [(preprocess_text(s), y) for s, y in raw if preprocess_text(s).strip()]
    random.shuffle(raw)
    pool = raw[:n_pool]
    valid_data = pool[-valid_size:]
    train_pool = pool[:-valid_size]
    word2idx = build_vocab(train_pool, min_freq=2)
    return train_pool, valid_data, word2idx




# ═════════════════════════════════════════════════════════
# Plot 1 - Exp C: train_size vs valid_acc
# ═════════════════════════════════════════════════════════
def plot_exp_c(train_pool, valid_data, word2idx, device):
    print(">> Plot 1: Exp C learning curve...")
    TRAIN_SIZES = [1_000, 3_000, 8_000, 15_000, 20_000]
    configs = [
        {"name": "last hidden",          "pooling": "last", "bidirectional": False},
        {"name": "mean pooling",         "pooling": "mean", "bidirectional": False},
        {"name": "mean pooling + bidir", "pooling": "mean", "bidirectional": True},
    ]
    valid_loader = make_loader(valid_data, word2idx, shuffle=False)
    results = {c["name"]: [] for c in configs}

    for sz in TRAIN_SIZES:
        for config in configs:
            accs = []
            for seed in SEEDS:
                set_seed(seed)
                td = random.sample(train_pool, sz)
                acc, _, _ = train_model(config, td, valid_loader, word2idx, device)
                accs.append(acc)
            results[config["name"]].append(np.mean(accs))
            print(f"   sz={sz:>6,}  {config['name']}: {np.mean(accs):.4f}")

    fig, ax = plt.subplots(figsize=(8, 5))
    for config in configs:
        ax.plot(TRAIN_SIZES, results[config["name"]],
                marker="o", label=config["name"], color=COLORS[config["name"]], linewidth=2)
    ax.set_xlabel("Train size")
    ax.set_ylabel("Best valid accuracy")
    ax.set_title("Exp C: Train Size vs Valid Accuracy")
    ax.xaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"{int(x):,}"))
    ax.legend(); ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig("plot_exp_c.png"); plt.close()
    print("   -> saved: plot_exp_c.png\n")


# ═════════════════════════════════════════════════════════
# Plot 2 - Exp D: RNN vs LSTM 2x2
# ═════════════════════════════════════════════════════════
def plot_exp_d(train_pool, valid_data, word2idx, device):
    print(">> Plot 2: Exp D RNN vs LSTM...")
    TRAIN_SIZE = 20_000
    configs_d = [
        {"name": "RNN + last",        "cell": "rnn",  "pooling": "last", "bidirectional": False},
        {"name": "RNN + mean+bidir",  "cell": "rnn",  "pooling": "mean", "bidirectional": True},
        {"name": "LSTM + last",       "cell": "lstm", "pooling": "last", "bidirectional": False},
        {"name": "LSTM + mean+bidir", "cell": "lstm", "pooling": "mean", "bidirectional": True},
    ]
    valid_loader = make_loader(valid_data, word2idx, shuffle=False)
    means, stds = [], []
    for config in configs_d:
        accs = []
        for seed in SEEDS:
            set_seed(seed)
            td = random.sample(train_pool, TRAIN_SIZE)
            acc, _, _ = train_model(config, td, valid_loader, word2idx, device, cell=config["cell"])
            accs.append(acc)
        means.append(np.mean(accs)); stds.append(np.std(accs))
        print(f"   {config['name']}: {np.mean(accs):.4f} +/- {np.std(accs):.4f}")

    labels = [c["name"] for c in configs_d]
    bar_colors = ["#4C72B0", "#4C72B0", "#DD8452", "#DD8452"]
    hatches = ["", "//", "", "//"]

    fig, ax = plt.subplots(figsize=(8, 5))
    bars = ax.bar(labels, means, yerr=stds, capsize=5,
                  color=bar_colors, hatch=hatches, alpha=0.85, edgecolor="white")
    ax.set_ylabel("Best valid accuracy")
    ax.set_title("Exp D: RNN vs LSTM x Pooling")
    ax.set_ylim(min(means) - 0.01, max(means) + 0.015)
    for bar, m in zip(bars, means):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.002,
                f"{m:.4f}", ha="center", va="bottom", fontsize=10)
    legend_elements = [
        Patch(facecolor="#4C72B0", label="RNN"),
        Patch(facecolor="#DD8452", label="LSTM"),
        Patch(facecolor="gray", hatch="//", label="mean+bidir"),
    ]
    ax.legend(handles=legend_elements)
    ax.grid(True, alpha=0.3, axis="y")
    plt.xticks(rotation=15, ha="right")
    plt.tight_layout()
    plt.savefig("plot_exp_d.png"); plt.close()
    print("   -> saved: plot_exp_d.png\n")


# ═════════════════════════════════════════════════════════
# Plot 3 - LSTM gate heatmap
# ═════════════════════════════════════════════════════════
def plot_gate_heatmap(train_pool, valid_data, word2idx, device):
    print(">> Plot 3: LSTM gate heatmap...")
    TRAIN_SIZE = 20_000
    config = {"pooling": "last", "bidirectional": False}
    valid_loader = make_loader(valid_data, word2idx, shuffle=False)
    set_seed(42)
    td = random.sample(train_pool, TRAIN_SIZE)
    _, best_state, model = train_model(config, td, valid_loader, word2idx, device)
    model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    model.eval()

    sentences = {
        "Positive: 'this movie was really good'":   "이 영화 정말 좋았어",
        "Negative: 'this movie was not that good'": "이 영화 생각보다 좋지 않았어",
    }

    def get_gates(sentence):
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

    fig, axes = plt.subplots(1, 2, figsize=(13, 4))
    gate_names = ["forget", "input", "output"]

    for ax, (title, sent) in zip(axes, sentences.items()):
        tokens, f, i, o = get_gates(sent)
        data = np.array([f, i, o])
        im = ax.imshow(data, aspect="auto", cmap="RdYlGn", vmin=0.3, vmax=0.8)
        en_tokens = [TOKEN_EN.get(t, t) for t in tokens]
        ax.set_xticks(range(len(tokens)))
        ax.set_xticklabels(en_tokens, rotation=30, ha="right")
        ax.set_yticks(range(3))
        ax.set_yticklabels(gate_names)
        ax.set_title(title, fontsize=10)
        for row in range(3):
            for col in range(len(tokens)):
                ax.text(col, row, f"{data[row, col]:.2f}", ha="center", va="center",
                        fontsize=9, color="black")

    plt.colorbar(im, ax=axes, shrink=0.8, label="Gate activation")
    plt.suptitle("LSTM Gate Activations per Token", fontsize=13, y=1.02)
    plt.tight_layout()
    plt.savefig("plot_gate_heatmap.png", bbox_inches="tight"); plt.close()
    print("   -> saved: plot_gate_heatmap.png\n")


# ═════════════════════════════════════════════════════════
# Plot 4 - Cell state norm trajectory
# ═════════════════════════════════════════════════════════
def plot_cell_norm(train_pool, valid_data, word2idx, device):
    print(">> Plot 4: Cell state norm trajectory...")
    TRAIN_SIZE = 20_000
    config = {"pooling": "last", "bidirectional": False}
    valid_loader = make_loader(valid_data, word2idx, shuffle=False)
    set_seed(42)
    td = random.sample(train_pool, TRAIN_SIZE)
    _, best_state, model = train_model(config, td, valid_loader, word2idx, device)
    model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    model.eval()

    sentences = {
        "Positive: 'was really good'":      "이 영화 정말 좋았어",
        "Negative: 'was not good'":         "이 영화 생각보다 좋지 않았어",
        "Double neg: 'was not bad'":        "이 영화 생각보다 나쁘지 않았어",
    }

    def get_cell_norms(sentence):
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

    line_styles = ["-o", "-s", "-^"]
    colors_cell = ["#2196F3", "#F44336", "#4CAF50"]

    fig, ax = plt.subplots(figsize=(9, 5))
    for (label, sent), ls, color in zip(sentences.items(), line_styles, colors_cell):
        tokens, norms = get_cell_norms(sent)
        ax.plot(range(len(tokens)), norms, ls, label=label, color=color,
                linewidth=2, markersize=7)
        for idx, (t, n) in enumerate(zip(tokens, norms)):
            label = TOKEN_EN.get(t, t)
            ax.annotate(label, (idx, n), textcoords="offset points",
                        xytext=(0, 8), ha="center", fontsize=8, color=color)

    ax.set_xlabel("Token position")
    ax.set_ylabel("Cell state norm ||c||")
    ax.set_title("Cell State Norm Trajectory per Token")
    ax.legend(loc="upper left"); ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig("plot_cell_norm.png"); plt.close()
    print("   -> saved: plot_cell_norm.png\n")


# ═════════════════════════════════════════════════════════
# Main
# ═════════════════════════════════════════════════════════
if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device: {device}")

    print("Loading data...")
    train_pool, valid_data, word2idx = load_ko_pool()
    print(f"  vocab={len(word2idx)}  train_pool={len(train_pool)}  valid={len(valid_data)}\n")

    plot_exp_c(train_pool, valid_data, word2idx, device)
    plot_exp_d(train_pool, valid_data, word2idx, device)
    plot_gate_heatmap(train_pool, valid_data, word2idx, device)
    plot_cell_norm(train_pool, valid_data, word2idx, device)

    print("Done: plot_exp_c.png / plot_exp_d.png / plot_gate_heatmap.png / plot_cell_norm.png")
