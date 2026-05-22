
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=5000):
        super().__init__()

        pe = torch.zeros(max_len, d_model)

        position = torch.arange(0, max_len).unsqueeze(1)

        div_term = torch.exp(
            torch.arange(0, d_model, 2) *
            (-math.log(10000.0) / d_model)
        )

        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)

        self.register_buffer("pe", pe.unsqueeze(0))

    def forward(self, x):
        return x + self.pe[:, :x.size(1)]

class MultiHeadAttention(nn.Module):
    def __init__(self, d_model, nhead):
        super().__init__()

        self.attn = nn.MultiheadAttention(
            d_model,
            nhead,
            batch_first=True
        )

    def forward(self, x):
        out, _ = self.attn(x, x, x)
        return out

class TransformerDecoder(nn.Module):
    def __init__(self, d_model, nhead):
        super().__init__()

        self.attn = MultiHeadAttention(d_model, nhead)

        self.ff = nn.Sequential(
            nn.Linear(d_model, d_model * 4),
            nn.ReLU(),
            nn.Linear(d_model * 4, d_model)
        )

        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)

    def forward(self, x):
        x = self.norm1(x + self.attn(x))
        x = self.norm2(x + self.ff(x))
        return x

class NeuroTransformer(nn.Module):
    def __init__(self, vocab_size, d_model=128, nhead=4, num_layers=2):
        super().__init__()

        self.embedding = nn.Embedding(vocab_size, d_model)

        self.pos = PositionalEncoding(d_model)

        self.layers = nn.ModuleList([
            TransformerDecoder(d_model, nhead)
            for _ in range(num_layers)
        ])

        self.fc = nn.Linear(d_model, vocab_size)

    def forward(self, x):

        x = self.embedding(x)

        x = self.pos(x)

        for layer in self.layers:
            x = layer(x)

        return self.fc(x)

    def generate(self, x, max_new_tokens=20, temperature=1.0):

        self.eval()

        for _ in range(max_new_tokens):

            logits = self.forward(x)

            logits = logits[:, -1, :] / temperature

            probs = F.softmax(logits, dim=-1)

            next_token = torch.multinomial(probs, num_samples=1)

            x = torch.cat([x, next_token], dim=1)

        return x

    def save(self, path):
        torch.save(self.state_dict(), path)

    def load(self, path):
        self.load_state_dict(
            torch.load(path, map_location="cpu")
        )
