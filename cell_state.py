"""
Step 2. Cell state 추적
- 토큰별 cell state 벡터가 어떻게 변하는지 추적
- 긍정 / 부정 / 부정문(negation) 비교
- 가장 discriminative한 차원 확인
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


def train_model():
    data = load_data("data_ko.json")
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

    best_valid_acc, best_state = 0.0, None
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
        if va / vn > best_valid_acc:
            best_valid_acc = va / vn
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_state)
    print(f"학습 완료 — best valid acc: {best_valid_acc:.4f}\n")
    return model, word2idx


@torch.no_grad()
def get_cell_trajectory(model, sentence, word2idx):
    """토큰별 cell state 벡터 시퀀스 반환"""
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
    cells = []

    for e in emb:
        raw    = W_ih @ e + W_hh @ h + b
        i_gate = torch.sigmoid(raw[    : H])
        f_gate = torch.sigmoid(raw[  H:2*H])
        g_gate = torch.tanh(   raw[2*H:3*H])
        o_gate = torch.sigmoid(raw[3*H:4*H])
        c = f_gate * c + i_gate * g_gate
        h = o_gate * torch.tanh(c)
        cells.append(c.clone())

    # 예측
    x      = torch.tensor(encoded, dtype=torch.long).unsqueeze(0)
    lens   = torch.tensor([len(encoded)], dtype=torch.long)
    logits = model(x, lens)
    pred   = "positive" if logits.argmax(1).item() == 1 else "negative"
    conf   = torch.softmax(logits, dim=1)[0][logits.argmax(1).item()].item()

    return tokens, cells, pred, conf


def bar(v, vmin, vmax, width=16):
    """값을 vmin~vmax 기준 ASCII 바로 표현 (음수 포함)"""
    rng = vmax - vmin if vmax != vmin else 1e-6
    frac = (v - vmin) / rng          # 0~1
    mid  = int(-vmin / rng * width)  # 0 위치
    pos  = int(frac * width)
    row  = ["░"] * width
    lo, hi = min(mid, pos), max(mid, pos)
    for i in range(lo, hi):
        row[i] = "█"
    if 0 <= mid < width:
        row[mid] = "│"
    return "".join(row)


def print_cell_trajectory(sentence, tokens, cells, pred, conf):
    print(f"\n{'='*70}")
    print(f"문장  : {sentence}")
    print(f"예측  : {pred}  (confidence {conf:.3f})")
    print(f"{'='*70}")

    # 노름 추이
    norms = [c.norm().item() for c in cells]
    print("\n[cell state 노름 추이]")
    print(f"{'토큰':<14} {'노름':>6}  변화량")
    prev = 0.0
    for tok, n in zip(tokens, norms):
        delta = n - prev
        sign  = "↑" if delta > 0.05 else ("↓" if delta < -0.05 else "─")
        print(f"  {tok:<12} {n:6.3f}  {sign} {delta:+.3f}")
        prev = n

    # 차원별 최종 cell 값 (절댓값 상위 8개)
    final_cell = cells[-1]
    top_idx    = final_cell.abs().topk(8).indices.tolist()
    vals       = final_cell[top_idx].tolist()
    vmin, vmax = min(vals), max(vals)
    print(f"\n[최종 cell state — 활성화 상위 8차원]")
    print(f"{'dim':>4}  {'값':>7}  {'바'}")
    for idx, v in zip(top_idx, vals):
        print(f"  {idx:>3}  {v:+7.3f}  {bar(v, vmin, vmax)}")
    print()


def compare_negation(model, word2idx, pairs):
    """긍정/부정 쌍의 최종 cell state 차이를 비교"""
    print("\n" + "="*70)
    print("[ negation 쌍 — 최종 cell state 코사인 유사도 비교 ]")
    print("="*70)

    for s1, s2 in pairs:
        _, c1, p1, f1 = get_cell_trajectory(model, s1, word2idx)
        _, c2, p2, f2 = get_cell_trajectory(model, s2, word2idx)
        v1, v2  = c1[-1], c2[-1]
        cos_sim = torch.nn.functional.cosine_similarity(v1.unsqueeze(0), v2.unsqueeze(0)).item()
        l2_dist = (v1 - v2).norm().item()
        print(f"\n  A: \"{s1}\"  → {p1} ({f1:.3f})")
        print(f"  B: \"{s2}\"  → {p2} ({f2:.3f})")
        print(f"  최종 cell 코사인 유사도: {cos_sim:.4f}")
        print(f"  최종 cell L2 거리      : {l2_dist:.4f}")


def main():
    model, word2idx = train_model()

    sentences = [
        "이 영화 정말 좋았어",
        "이 영화 정말 별로였어",
        "이 영화 생각보다 좋지 않았어",
        "이 영화 생각보다 나쁘지 않았어",
    ]

    for sent in sentences:
        tokens, cells, pred, conf = get_cell_trajectory(model, sent, word2idx)
        print_cell_trajectory(sent, tokens, cells, pred, conf)

    # negation 쌍 비교
    pairs = [
        ("이 영화 정말 좋았어",       "이 영화 정말 별로였어"),
        ("이 영화 생각보다 좋지 않았어", "이 영화 생각보다 나쁘지 않았어"),
        ("연기가 자연스러웠어",        "연기가 자연스럽지 않았어"),
        ("연기가 어색했어",           "연기가 어색하지 않았어"),
    ]
    compare_negation(model, word2idx, pairs)


if __name__ == "__main__":
    main()
