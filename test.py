import json
import random

import torch
import torch.nn as nn
import torch.optim as optim

from dataset import (
    load_data, preprocess_text,
    train_valid_test_split, build_vocab,
    build_loaders, PAD_TOKEN, UNK_TOKEN,
)
from model import RNNClassifier
from train import train_one_epoch, evaluate, analyze_test_errors
from predict import predict_sentiment, inspect_hidden_states


# =========================================================
# 0. 재현성 고정
# =========================================================
SEED = 42
random.seed(SEED)
torch.manual_seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)


# =========================================================
# 1. 데이터 로드 및 분리
# =========================================================
data = load_data("data.json")
data = [(preprocess_text(s), y) for s, y in data]
random.shuffle(data)

train_data, valid_data, test_data = train_valid_test_split(data)

print(f"train size: {len(train_data)}")
print(f"valid size: {len(valid_data)}")
print(f"test size : {len(test_data)}")


# =========================================================
# 2. vocab 및 DataLoader
# =========================================================
word2idx = build_vocab(data, min_freq=1)
idx2word = {idx: word for word, idx in word2idx.items()}

print("vocab size:", len(word2idx))

train_loader, valid_loader, test_loader = build_loaders(
    train_data, valid_data, test_data, word2idx, batch_size=8
)


# =========================================================
# 3. 모델, 손실함수, 옵티마이저
# =========================================================
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("device:", device)

model = RNNClassifier(
    vocab_size=len(word2idx),
    embed_dim=16,
    hidden_dim=32,
    num_classes=2,
    pad_idx=word2idx[PAD_TOKEN],
    dropout=0.3,
).to(device)

criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=0.005)


# =========================================================
# 4. 학습 루프
# =========================================================
EPOCHS = 20
best_valid_acc = 0.0
best_state = None

for epoch in range(EPOCHS):
    train_loss, train_acc = train_one_epoch(model, train_loader, criterion, optimizer, device)
    valid_loss, valid_acc = evaluate(model, valid_loader, criterion, device)

    if valid_acc > best_valid_acc:
        best_valid_acc = valid_acc
        best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

    print(
        f"Epoch [{epoch+1:02d}/{EPOCHS}] "
        f"train_loss={train_loss:.4f} train_acc={train_acc:.4f} "
        f"valid_loss={valid_loss:.4f} valid_acc={valid_acc:.4f}"
    )

if best_state is not None:
    model.load_state_dict(best_state)

test_loss, test_acc = evaluate(model, test_loader, criterion, device)
print(f"\nFinal Test Loss: {test_loss:.4f}")
print(f"Final Test Acc : {test_acc:.4f}")

analyze_test_errors(model, test_loader, device)


# =========================================================
# 5. 예측 테스트
# =========================================================
with open("data.json") as f:
    test_sentences = json.load(f)["test_sentences"]

print("\n[PREDICTION TEST]")
for sent in test_sentences:
    pred, conf, encoded = predict_sentiment(sent, model, word2idx, device)
    print(f"sentence: {sent}")
    print(f"encoded : {encoded}")
    print(f"pred    : {pred} ({conf:.4f})")
    print()


# =========================================================
# 6. hidden state 분석
# =========================================================
inspect_examples = [
    "this movie is bad",
    "this movie is not bad",
    "i like this movie",
    "i do not like this movie",
    "the cinematography was stunning",
    "the cinematography was bland",
    "i would watch it again",
    "i would not watch it again",
]

for sent in inspect_examples:
    inspect_hidden_states(
        sentence=sent,
        model=model,
        word2idx=word2idx,
        device=device,
        print_full_state=False,
    )
