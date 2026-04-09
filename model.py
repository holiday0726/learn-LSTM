import torch
import torch.nn as nn


def mean_pool(output, lengths):
    """
    패딩을 제외한 유효 시점의 hidden state를 평균냄
    output  : (B, T, H)
    lengths : (B,)
    returns : (B, H)
    """
    T = output.size(1)
    mask = torch.arange(T, device=output.device).unsqueeze(0) < lengths.unsqueeze(1)  # (B, T)
    mask = mask.unsqueeze(2).float()                                                    # (B, T, 1)
    return (output * mask).sum(dim=1) / lengths.unsqueeze(1).float()                   # (B, H)


def max_pool(output, lengths):
    """
    패딩을 제외한 유효 시점의 hidden state에서 최댓값을 뽑음
    output  : (B, T, H)
    lengths : (B,)
    returns : (B, H)
    """
    T = output.size(1)
    mask = torch.arange(T, device=output.device).unsqueeze(0) < lengths.unsqueeze(1)  # (B, T)
    mask = mask.unsqueeze(2)                                                            # (B, T, 1)
    output_masked = output.masked_fill(~mask, float("-inf"))
    return output_masked.max(dim=1).values                                              # (B, H)


class RNNClassifier(nn.Module):
    def __init__(
        self,
        vocab_size,
        embed_dim,
        hidden_dim,
        num_classes,
        pad_idx=0,
        dropout=0.3,
        pooling="mean",       # "last" | "mean"
        bidirectional=True,
    ):
        super().__init__()
        self.pooling = pooling
        self.bidirectional = bidirectional

        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=pad_idx)
        self.dropout = nn.Dropout(dropout)
        self.rnn = nn.LSTM(
            input_size=embed_dim,
            hidden_size=hidden_dim,
            batch_first=True,
            bidirectional=bidirectional,
        )
        fc_input_dim = hidden_dim * (2 if bidirectional else 1)
        self.fc = nn.Linear(fc_input_dim, num_classes)

    def _pool(self, output, hidden, lengths):
        if self.pooling == "mean":
            return mean_pool(output, lengths)           # (B, H) or (B, H*2)
        elif self.pooling == "max":
            return max_pool(output, lengths)            # (B, H) or (B, H*2)
        else:  # "last"
            if self.bidirectional:
                # hidden: (2, B, H) — 0: forward 마지막, 1: backward 마지막
                return torch.cat([hidden[0], hidden[1]], dim=1)  # (B, H*2)
            else:
                return hidden[-1]                       # (B, H)

    def forward(self, x, lengths):
        embedded = self.dropout(self.embedding(x))      # (B, T, E)

        packed = nn.utils.rnn.pack_padded_sequence(
            embedded, lengths.cpu(), batch_first=True, enforce_sorted=False
        )
        rnn_out = self.rnn(packed)
        packed_output = rnn_out[0]
        hidden = rnn_out[1][0] if isinstance(self.rnn, nn.LSTM) else rnn_out[1]

        output, _ = nn.utils.rnn.pad_packed_sequence(packed_output, batch_first=True)

        pooled = self.dropout(self._pool(output, hidden, lengths))
        return self.fc(pooled)                          # (B, C)

    def forward_with_states(self, x, lengths):
        """
        분석용 forward — 각 시점의 hidden state와 embedding 반환
        Returns:
            logits   : (B, C)
            output   : (B, T, H*2) if bidirectional else (B, T, H)
            hidden   : (num_layers*2, B, H) if bidirectional else (num_layers, B, H)
            embedded : (B, T, E)
        """
        embedded = self.embedding(x)

        packed = nn.utils.rnn.pack_padded_sequence(
            embedded, lengths.cpu(), batch_first=True, enforce_sorted=False
        )
        rnn_out = self.rnn(packed)
        packed_output = rnn_out[0]
        hidden = rnn_out[1][0] if isinstance(self.rnn, nn.LSTM) else rnn_out[1]

        output, _ = nn.utils.rnn.pad_packed_sequence(packed_output, batch_first=True)

        logits = self.fc(self._pool(output, hidden, lengths))
        return logits, output, hidden, embedded
