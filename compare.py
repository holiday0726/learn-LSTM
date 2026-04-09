import json
import random
import argparse

import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import ReduceLROnPlateau

torch.backends.cudnn.enabled = False  # cuDNN 버전 충돌 우회

from dataset import (
    load_data, preprocess_text,
    train_valid_test_split, build_vocab,
    build_loaders, PAD_TOKEN,
)
from model import RNNClassifier
from train import train_one_epoch, evaluate


SEED = 42
EPOCHS = 10
BATCH_SIZE = 256
EMBED_DIM = 64
HIDDEN_DIM = 128
DROPOUT = 0.5

CONFIGS = [
    {"name": "last hidden",           "pooling": "last", "bidirectional": False},
    {"name": "mean pooling",          "pooling": "mean", "bidirectional": False},
    {"name": "mean pooling + bidir",  "pooling": "mean", "bidirectional": True},
]


def reset_seed():
    random.seed(SEED)
    torch.manual_seed(SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(SEED)


def run(config, train_loader, valid_loader, test_loader, word2idx, device):
    model = RNNClassifier(
        vocab_size=len(word2idx),
        embed_dim=EMBED_DIM,
        hidden_dim=HIDDEN_DIM,
        num_classes=2,
        pad_idx=word2idx[PAD_TOKEN],
        dropout=DROPOUT,
        pooling=config["pooling"],
        bidirectional=config["bidirectional"],
    ).to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=0.005)
    scheduler = ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=3)

    best_valid_acc = 0.0
    best_state = None

    print(f"\n{'='*60}")
    print(f"[{config['name']}]")
    print(f"{'='*60}")

    for epoch in range(EPOCHS):
        train_loss, train_acc = train_one_epoch(model, train_loader, criterion, optimizer, device)
        valid_loss, valid_acc = evaluate(model, valid_loader, criterion, device)

        scheduler.step(valid_loss)
        current_lr = optimizer.param_groups[0]["lr"]

        if valid_acc > best_valid_acc:
            best_valid_acc = valid_acc
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

        print(
            f"Epoch [{epoch+1:02d}/{EPOCHS}] "
            f"train_loss={train_loss:.4f} train_acc={train_acc:.4f} | "
            f"valid_loss={valid_loss:.4f} valid_acc={valid_acc:.4f} | "
            f"lr={current_lr:.5f}"
        )

    if best_state is not None:
        model.load_state_dict(best_state)

    test_loss, test_acc = evaluate(model, test_loader, criterion, device)
    return test_loss, test_acc


def apply_tokenizer(data, tokenizer):
    """형태소 분석기 적용 — 결과를 공백으로 join해서 반환"""
    result = []
    for i, (s, y) in enumerate(data):
        tokens = tokenizer(s)
        joined = " ".join(tokens)
        if joined.strip():
            result.append((joined, y))
        if (i + 1) % 1000 == 0:
            print(f"  tokenizing... {i+1}/{len(data)}", end="\r")
    print()
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data.json", help="학습 데이터 파일 경로")
    parser.add_argument("--test-data", default=None, help="별도 테스트 데이터 파일 경로")
    parser.add_argument("--train-size", type=int, default=None, help="학습+검증에 사용할 최대 샘플 수")
    parser.add_argument("--tokenizer", default="space", choices=["space", "okt"],
                        help="토크나이저 선택: space(공백) / okt(형태소)")
    args = parser.parse_args()

    # 형태소 분석기 초기화
    tokenize_fn = None
    if args.tokenizer == "okt":
        from konlpy.tag import Okt
        okt = Okt()
        tokenize_fn = okt.morphs
        print("tokenizer: Okt (형태소 분석)")
    else:
        print("tokenizer: space (공백 분리)")

    reset_seed()

    # 학습/검증 데이터 로드
    data = load_data(args.data)
    print(f"data: {args.data}")
    data = [(preprocess_text(s), y) for s, y in data]
    data = [(s, y) for s, y in data if s.strip()]
    random.shuffle(data)
    if args.train_size:
        data = data[:args.train_size]
    if tokenize_fn:
        print(f"형태소 분석 중 (train+valid {len(data)}개)...")
        data = apply_tokenizer(data, tokenize_fn)

    train_data, valid_data, _ = train_valid_test_split(data, train_ratio=0.82, valid_ratio=0.18)

    # 테스트 데이터 로드 (별도 파일 또는 분할)
    if args.test_data:
        test_data = load_data(args.test_data)
        test_data = [(preprocess_text(s), y) for s, y in test_data]
        test_data = [(s, y) for s, y in test_data if s.strip()]
        random.shuffle(test_data)
        test_data = test_data[:10000]
        if tokenize_fn:
            print(f"형태소 분석 중 (test {len(test_data)}개)...")
            test_data = apply_tokenizer(test_data, tokenize_fn)
        print(f"test data: {args.test_data}")
    else:
        _, _, test_data = train_valid_test_split(data)

    word2idx = build_vocab(data, min_freq=1)
    train_loader, valid_loader, test_loader = build_loaders(
        train_data, valid_data, test_data, word2idx, batch_size=BATCH_SIZE
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device: {device}")
    print(f"train/valid/test: {len(train_data)} / {len(valid_data)} / {len(test_data)}")
    print(f"vocab size: {len(word2idx)}")

    results = []
    for config in CONFIGS:
        reset_seed()
        test_loss, test_acc = run(config, train_loader, valid_loader, test_loader, word2idx, device)
        results.append((config["name"], test_loss, test_acc))

    print(f"\n{'='*60}")
    print(f"{'FINAL COMPARISON':^60}")
    print(f"{'='*60}")
    print(f"{'config':<28} {'test_loss':>10} {'test_acc':>10}")
    print(f"{'-'*60}")
    for name, loss, acc in results:
        print(f"{name:<28} {loss:>10.4f} {acc:>10.4f}")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
