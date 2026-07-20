"""
The generative core: a stacked LSTM language model over musical tokens.

Why LSTM over a from-scratch GAN here: symbolic music generation is
fundamentally a *sequence modeling* problem (predict the next event given
the events so far), which is exactly what an autoregressive LSTM is built
for. GANs for symbolic (discrete) sequences need extra machinery (Gumbel-
softmax, policy-gradient tricks) to work around the fact that discrete
sampling isn't differentiable - that complexity would not be pulling its
weight here. The LSTM gives us a stable, well-understood training signal
(cross-entropy on the next token) and is the same approach used by the
well-known Bach chorale generation systems this project is inspired by.
"""
import torch
import torch.nn as nn


class MusicLSTM(nn.Module):
    def __init__(self, vocab_size: int, embedding_dim: int, hidden_dim: int,
                 num_layers: int, dropout: float):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embedding_dim)
        self.lstm = nn.LSTM(
            input_size=embedding_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.dropout = nn.Dropout(dropout)
        self.output_head = nn.Linear(hidden_dim, vocab_size)

    def forward(self, x: torch.Tensor, hidden=None):
        """
        x: (batch, seq_len) token ids
        returns: logits (batch, seq_len, vocab_size), new hidden state
        """
        embedded = self.embedding(x)
        lstm_out, hidden = self.lstm(embedded, hidden)
        lstm_out = self.dropout(lstm_out)
        logits = self.output_head(lstm_out)
        return logits, hidden
