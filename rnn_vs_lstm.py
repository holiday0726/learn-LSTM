"""
Step 3. RNN hidden vs LSTM cell — 정보 보존 비교
- 같은 문장, 같은 구조에서 RNN과 LSTM의 hidden state 변화 비교
- 토큰이 늘어날수록 초기 정보가 얼마나 살아있는지 추적
"""
import random
import copy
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

SEED = 42
random.seed(SEED)
torch.manual_seed(SEED)


def train(cell_type, word2idx, train_loader, valid_loader):
    """cell_type: 'rnn' | 'lstm'"""
    device = torch.device("cpu")

    # RNN/LSTM을 동적으로 교체
    import torch.nn as nn
    from model import RNNClassifier

    model = RNNClassifier(
        vocab_size=len(word2idx), embed_dim=16, hidden_dim=32,
        num_classes=2, pad_idx=word2idx[PAD_TOKEN],
        dropout=0.5, pooling="last", bidirectional=False,
    ).to(device)

    # cell_type에 따라 rnn 레이어 교체
    if cell_type == "rnn":
        model.rnn = nn.RNN(input_size=16, hidden_size=32, batch_first=True)

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=0.005)
    scheduler = ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=3)

    best_acc, best_state = 0.0, None
    for epoch in range(30):
        model.train()
        for _, x, lengths, y in train_loader:
            loss = criterion(model(x, lengths), y)
            optimizer.zero_grad(); loss.backward(); optimizer.step()
        model.eval()
        with torch.no_grad():
            vl = va = vn = 0
            for _, x, lengths, y in valid_loader:
                logits = model(x, lengths)
                vl += criterion(logits, y).item() * x.size(0)
                va += (logits.argmax(1) == y).float().sum().item()
                vn += x.size(0)
        scheduler.step(vl / vn)
        if va / vn > best_acc:
            best_acc = va / vn
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_state)
    return model, best_acc


@torch.no_grad()
def get_hidden_trajectory_rnn(model, sentence, word2idx):
    sentence = preprocess_text(sentence)
    tokens   = sentence.split()
    encoded  = [word2idx.get(t, word2idx["<UNK>"]) for t in tokens]

    H    = model.rnn.hidden_size
    W_ih = model.rnn.weight_ih_l0
    W_hh = model.rnn.weight_hh_l0
    b    = model.rnn.bias_ih_l0 + model.rnn.bias_hh_l0
    emb  = model.embedding(torch.tensor(encoded))

    h = torch.zeros(H)
    hiddens = [h.clone()]
    for e in emb:
        h = torch.tanh(W_ih @ e + W_hh @ h + b)
        hiddens.append(h.clone())

    return tokens, hiddens[1:]   # 첫 토큰 이후부터


@torch.no_grad()
def get_hidden_trajectory_lstm(model, sentence, word2idx):
    sentence = preprocess_text(sentence)
    tokens   = sentence.split()
    encoded  = [word2idx.get(t, word2idx["<UNK>"]) for t in tokens]

    H    = model.rnn.hidden_size
    W_ih = model.rnn.weight_ih_l0
    W_hh = model.rnn.weight_hh_l0
    b    = model.rnn.bias_ih_l0 + model.rnn.bias_hh_l0
    emb  = model.embedding(torch.tensor(encoded))

    h = torch.zeros(H)
    c = torch.zeros(H)
    hiddens, cells = [], []
    for e in emb:
        raw    = W_ih @ e + W_hh @ h + b
        i_gate = torch.sigmoid(raw[    : H])
        f_gate = torch.sigmoid(raw[  H:2*H])
        g_gate = torch.tanh(   raw[2*H:3*H])
        o_gate = torch.sigmoid(raw[3*H:4*H])
        c = f_gate * c + i_gate * g_gate
        h = o_gate * torch.tanh(c)
        hiddens.append(h.clone())
        cells.append(c.clone())

    return tokens, hiddens, cells


def bar(value, width=30):
    filled = int(round(value * width))
    return "█" * filled + "░" * (width - filled)


def print_comparison(tokens, rnn_h, lstm_h, lstm_c, sentence):
    print(f"\n{'='*72}")
    print(f"문장: {sentence}")
    print(f"{'='*72}")
    print(f"\n{'토큰':<14} {'RNN |h| ':^14} {'LSTM |h|':^14} {'LSTM |c|':^14}")
    print(f"{'-'*72}")

    rnn_norms  = [h.norm().item() for h in rnn_h]
    lstm_norms = [h.norm().item() for h in lstm_h]
    cell_norms = [c.norm().item() for c in lstm_c]
    scale = max(rnn_norms + lstm_norms + cell_norms)

    for i, tok in enumerate(tokens):
        rn = rnn_norms[i]
        hn = lstm_norms[i]
        cn = cell_norms[i]
        print(
            f"  {tok:<12} "
            f"{bar(rn/scale, 12)} {rn:.3f}  "
            f"{bar(hn/scale, 12)} {hn:.3f}  "
            f"{bar(cn/scale, 12)} {cn:.3f}"
        )

    # 인접 토큰 간 cosine similarity — 낮을수록 상태가 많이 바뀜
    print(f"\n[인접 시점 cosine similarity — 낮을수록 이전 상태와 달라짐]")
    print(f"{'토큰':<14} {'RNN cos':>10} {'LSTM cos':>10}")
    cos = nn.functional.cosine_similarity
    for i in range(1, len(tokens)):
        r = cos(rnn_h[i-1].unsqueeze(0),  rnn_h[i].unsqueeze(0)).item()
        l = cos(lstm_h[i-1].unsqueeze(0), lstm_h[i].unsqueeze(0)).item()
        print(f"  {tokens[i]:<12} {r:>10.4f} {l:>10.4f}")

    # 첫 토큰 기준 long-range 보존
    print(f"\n[첫 토큰 대비 이후 시점 cosine similarity — 높을수록 초기 정보 보존]")
    print(f"{'토큰':<14} {'RNN cos':>10} {'LSTM cos':>10}")
    for i in range(1, len(tokens)):
        r = cos(rnn_h[0].unsqueeze(0),  rnn_h[i].unsqueeze(0)).item()
        l = cos(lstm_h[0].unsqueeze(0), lstm_h[i].unsqueeze(0)).item()
        print(f"  {tokens[i]:<12} {r:>10.4f} {l:>10.4f}")


def main():
    data = load_data("data_ko.json")
    data = [(preprocess_text(s), y) for s, y in data]
    random.shuffle(data)

    train_data, valid_data, _ = train_valid_test_split(data)
    word2idx = build_vocab(data, min_freq=1)
    train_loader, valid_loader, _ = build_loaders(
        train_data, valid_data, valid_data, word2idx, batch_size=8
    )

    print("=== RNN 학습 ===")
    rnn_model,  rnn_acc  = train("rnn",  word2idx, train_loader, valid_loader)
    print(f"RNN  best valid acc: {rnn_acc:.4f}")

    print("\n=== LSTM 학습 ===")
    lstm_model, lstm_acc = train("lstm", word2idx, train_loader, valid_loader)
    print(f"LSTM best valid acc: {lstm_acc:.4f}\n")

    sentences = [
        "이 영화 정말 좋았어",
        "이 영화 생각보다 좋지 않았어",
        "이 영화 생각보다 나쁘지 않았어",
        "보는 내내 행복했어",
    ]

    for sent in sentences:
        tokens,  rnn_h          = get_hidden_trajectory_rnn(rnn_model, sent, word2idx)
        tokens2, lstm_h, lstm_c = get_hidden_trajectory_lstm(lstm_model, sent, word2idx)
        print_comparison(tokens, rnn_h, lstm_h, lstm_c, sent)


if __name__ == "__main__":
    main()
