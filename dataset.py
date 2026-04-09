import re
import json
from collections import Counter

import torch
from torch.utils.data import Dataset, DataLoader

PAD_TOKEN = "<PAD>"
UNK_TOKEN = "<UNK>"


def load_data(path="data.json"):
    """JSON 또는 TSV(id\\tdocument\\tlabel) 파일 모두 지원."""
    if path.endswith(".txt") or path.endswith(".tsv"):
        return _load_tsv(path)
    return _load_json(path)


def _load_json(path):
    with open(path, "r") as f:
        raw = json.load(f)

    pos = raw["positive_sentences"]
    neg = raw["negative_sentences"]
    extra_pos = raw.get("extra_positive", [])
    extra_neg = raw.get("extra_negative", [])

    sentences = pos + extra_pos + neg + extra_neg
    labels = (
        [1] * len(pos)
        + [1] * len(extra_pos)
        + [0] * len(neg)
        + [0] * len(extra_neg)
    )
    return list(zip(sentences, labels))


def _load_tsv(path):
    data = []
    with open(path, "r", encoding="utf-8") as f:
        next(f)  # 헤더 skip
        for line in f:
            parts = line.strip().split("\t")
            if len(parts) != 3:
                continue
            _, document, label = parts
            if not document:
                continue
            data.append((document, int(label)))
    return data


def preprocess_text(text: str) -> str:
    text = text.lower().strip()
    text = re.sub(r"[^a-z0-9가-힣\s]", "", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def train_valid_test_split(data, train_ratio=0.7, valid_ratio=0.15):
    n = len(data)
    train_end = int(n * train_ratio)
    valid_end = int(n * (train_ratio + valid_ratio))
    return data[:train_end], data[train_end:valid_end], data[valid_end:]


def build_vocab(train_data, min_freq=1):
    counter = Counter()
    for sentence, _ in train_data:
        counter.update(sentence.split())

    word2idx = {PAD_TOKEN: 0, UNK_TOKEN: 1}
    for word, freq in counter.items():
        if freq >= min_freq:
            word2idx[word] = len(word2idx)

    return word2idx


def encode_sentence(sentence, word2idx):
    return [word2idx.get(token, word2idx[UNK_TOKEN]) for token in sentence.split()]


class SentimentDataset(Dataset):
    def __init__(self, data, word2idx):
        self.samples = [
            (sentence, encode_sentence(sentence, word2idx), label)
            for sentence, label in data
        ]

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        return self.samples[idx]


def make_collate_fn(pad_idx):
    def collate_fn(batch):
        sentences, encoded_list, labels = zip(*batch)

        lengths = [len(seq) for seq in encoded_list]
        max_len = max(lengths)

        padded = [seq + [pad_idx] * (max_len - len(seq)) for seq in encoded_list]

        x = torch.tensor(padded, dtype=torch.long)
        y = torch.tensor(labels, dtype=torch.long)
        lengths = torch.tensor(lengths, dtype=torch.long)

        return sentences, x, lengths, y

    return collate_fn


def build_loaders(train_data, valid_data, test_data, word2idx, batch_size=8):
    collate_fn = make_collate_fn(pad_idx=word2idx[PAD_TOKEN])

    train_dataset = SentimentDataset(train_data, word2idx)
    valid_dataset = SentimentDataset(valid_data, word2idx)
    test_dataset = SentimentDataset(test_data, word2idx)

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, collate_fn=collate_fn)
    valid_loader = DataLoader(valid_dataset, batch_size=batch_size, shuffle=False, collate_fn=collate_fn)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, collate_fn=collate_fn)

    return train_loader, valid_loader, test_loader
