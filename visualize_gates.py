"""
LSTM 게이트 값 시각화
토큰별 forget / input / output gate 평균 활성화를 ASCII 바로 출력
"""
import random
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


# =========================================================
# 모델 학습 (last hidden, 단방향 — 게이트 시각화에 적합)
# =========================================================
def train_model(data_path="data_ko.json"):
    data = load_data(data_path)
    data = [(preprocess_text(s), y) for s, y in data]
    random.shuffle(data)

    train_data, valid_data, _ = train_valid_test_split(data)
    word2idx = build_vocab(data, min_freq=1)
    train_loader, valid_loader, _ = build_loaders(
        train_data, valid_data, valid_data, word2idx, batch_size=8
    )

    device = torch.device("cpu")
    model = RNNClassifier(
        vocab_size=len(word2idx), embed_dim=16, hidden_dim=32,
        num_classes=2, pad_idx=word2idx[PAD_TOKEN],
        dropout=0.5, pooling="last", bidirectional=False,
    ).to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=0.005)
    scheduler = ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=3)

    best_valid_acc = 0.0
    best_state = None

    for epoch in range(30):
        model.train()
        for _, x, lengths, y in train_loader:
            logits = model(x, lengths)
            loss = criterion(logits, y)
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
        if va / vn > best_valid_acc:
            best_valid_acc = va / vn
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_state)
    print(f"학습 완료 — best valid acc: {best_valid_acc:.4f}\n")
    return model, word2idx


# =========================================================
# 게이트 값 추출 (가중치로 직접 계산)
# =========================================================
@torch.no_grad()
def extract_gates(model, sentence, word2idx):
    sentence = preprocess_text(sentence)
    tokens = sentence.split()
    encoded = [word2idx.get(t, word2idx["<UNK>"]) for t in tokens]

    H = model.rnn.hidden_size
    W_ih = model.rnn.weight_ih_l0   # (4H, E)
    W_hh = model.rnn.weight_hh_l0   # (4H, H)
    b    = model.rnn.bias_ih_l0 + model.rnn.bias_hh_l0  # (4H,)

    emb = model.embedding(torch.tensor(encoded))  # (T, E)

    h = torch.zeros(H)
    c = torch.zeros(H)
    records = []

    for t, (token, e) in enumerate(zip(tokens, emb)):
        raw = W_ih @ e + W_hh @ h + b      # (4H,)

        i_gate = torch.sigmoid(raw[    :  H])   # input gate
        f_gate = torch.sigmoid(raw[  H:2*H])    # forget gate
        g_gate = torch.tanh(   raw[2*H:3*H])    # candidate cell
        o_gate = torch.sigmoid(raw[3*H:4*H])    # output gate

        c = f_gate * c + i_gate * g_gate
        h = o_gate * torch.tanh(c)

        records.append({
            "token":  token,
            "forget": f_gate.mean().item(),
            "input":  i_gate.mean().item(),
            "output": o_gate.mean().item(),
            "cell_norm": c.norm().item(),
        })

    # 예측
    x       = torch.tensor(encoded, dtype=torch.long).unsqueeze(0)
    lengths = torch.tensor([len(encoded)], dtype=torch.long)
    logits  = model(x, lengths)
    probs   = torch.softmax(logits, dim=1)
    pred    = logits.argmax(1).item()
    pred_label = "positive" if pred == 1 else "negative"
    conf       = probs[0][pred].item()

    return records, pred_label, conf


# =========================================================
# ASCII 바 출력
# =========================================================
def bar(value, width=20):
    filled = int(round(value * width))
    return "█" * filled + "░" * (width - filled)


def print_gates(sentence, records, pred_label, conf):
    print(f"\n{'='*72}")
    print(f"문장  : {sentence}")
    print(f"예측  : {pred_label}  (confidence {conf:.3f})")
    print(f"{'='*72}")
    print(f"{'토큰':<14} {'forget':^24} {'input':^24} {'output':^10}  cell_norm")
    print(f"{'-'*72}")
    for r in records:
        print(
            f"{r['token']:<14} "
            f"{bar(r['forget'])} {r['forget']:.2f}  "
            f"{bar(r['input'])} {r['input']:.2f}  "
            f"{r['output']:.2f}  "
            f"{r['cell_norm']:.2f}"
        )
    print()


# =========================================================
# 실행
# =========================================================
def main():
    model, word2idx = train_model("data_ko.json")

    examples = [
        # 긍정
        "이 영화 정말 좋았어",
        "연기가 너무 훌륭했어",
        # 부정
        "이 영화 정말 별로였어",
        "연기가 너무 어색했어",
        # 부정문 (negation) — 핵심 비교
        "이 영화 생각보다 좋지 않았어",
        "이 영화 생각보다 나쁘지 않았어",
        "연기가 자연스럽지 않았어",
        "연기가 어색하지 않았어",
    ]

    for sent in examples:
        records, pred_label, conf = extract_gates(model, sent, word2idx)
        print_gates(sent, records, pred_label, conf)


if __name__ == "__main__":
    main()
