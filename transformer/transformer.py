import math

import torch
import torch.nn as nn


class SelfAttention(nn.Module):
    def __init__(self, embed_size, heads):
        super().__init__()
        if heads <= 0 or embed_size % heads:
            raise ValueError(
                "embed_size must be divisible by a positive number of heads"
            )
        self.embed_size = embed_size
        self.heads = heads
        self.head_dim = embed_size // heads

        self.values = nn.Linear(embed_size, embed_size, bias=False)
        self.keys = nn.Linear(embed_size, embed_size, bias=False)
        self.queries = nn.Linear(embed_size, embed_size, bias=False)
        self.fc_out = nn.Linear(embed_size, embed_size)

    def split_heads(self, x):
        batch, length, _ = x.shape
        return x.reshape(batch, length, self.heads, self.head_dim).transpose(1, 2)

    def forward(self, values, keys, queries, mask=None):
        batch, query_len, _ = queries.shape
        values = self.split_heads(self.values(values))
        keys = self.split_heads(self.keys(keys))
        queries = self.split_heads(self.queries(queries))

        scores = queries @ keys.transpose(-2, -1) / math.sqrt(self.head_dim)
        if mask is not None:
            scores = scores.masked_fill(mask == 0, torch.finfo(scores.dtype).min)

        attention = scores.softmax(dim=-1)
        if mask is not None:
            attention = attention.masked_fill(mask == 0, 0.0)

        out = attention @ values
        out = out.transpose(1, 2).reshape(batch, query_len, self.embed_size)
        return self.fc_out(out)


class TransformerBlock(nn.Module):
    def __init__(self, embed_size, heads, dropout, forward_expansion):
        super().__init__()
        self.attention = SelfAttention(embed_size, heads)
        self.norm1 = nn.LayerNorm(embed_size)
        self.norm2 = nn.LayerNorm(embed_size)

        self.feed_forward = nn.Sequential(
            nn.Linear(embed_size, forward_expansion * embed_size),
            nn.ReLU(),
            nn.Linear(forward_expansion * embed_size, embed_size),
        )
        self.dropout = nn.Dropout(dropout)

    def forward(self, value, key, query, mask):
        attention = self.attention(value, key, query, mask)

        x = self.norm1(query + self.dropout(attention))
        return self.norm2(x + self.dropout(self.feed_forward(x)))


class TokenEmbedding(nn.Module):
    def __init__(self, vocab_size, embed_size, max_length, dropout):
        super().__init__()
        self.word_embedding = nn.Embedding(vocab_size, embed_size)
        nn.init.normal_(self.word_embedding.weight, std=embed_size**-0.5)
        self.scale = math.sqrt(embed_size)
        self.dropout = nn.Dropout(dropout)

        positions = torch.arange(max_length).unsqueeze(1)
        frequencies = 10000.0 ** (-torch.arange(0, embed_size, 2) / embed_size)
        angles = positions * frequencies
        encoding = torch.zeros(max_length, embed_size)
        encoding[:, 0::2] = angles.sin()
        encoding[:, 1::2] = angles[:, : embed_size // 2].cos()
        self.register_buffer("position_encoding", encoding)

    def forward(self, tokens):
        length = tokens.size(1)
        if length > self.position_encoding.size(0):
            raise ValueError("Sequence exceeds max_length")
        embeddings = self.word_embedding(tokens) * self.scale
        return self.dropout(embeddings + self.position_encoding[:length])


class Encoder(nn.Module):
    def __init__(
        self,
        src_vocab_size,
        embed_size,
        num_layers,
        heads,
        forward_expansion,
        dropout,
        max_length,
    ):
        super().__init__()
        self.embedding = TokenEmbedding(src_vocab_size, embed_size, max_length, dropout)
        self.layers = nn.ModuleList(
            [
                TransformerBlock(
                    embed_size,
                    heads,
                    dropout=dropout,
                    forward_expansion=forward_expansion,
                )
                for _ in range(num_layers)
            ]
        )

    def forward(self, x, mask):
        x = self.embedding(x)
        for layer in self.layers:
            x = layer(x, x, x, mask)

        return x


class DecoderBlock(nn.Module):
    def __init__(self, embed_size, heads, forward_expansion, dropout):
        super().__init__()
        self.attention = SelfAttention(embed_size, heads)
        self.norm = nn.LayerNorm(embed_size)
        self.transformer_block = TransformerBlock(
            embed_size, heads, dropout, forward_expansion
        )
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, value, key, src_mask, trg_mask):
        attention = self.attention(x, x, x, trg_mask)
        query = self.norm(x + self.dropout(attention))
        return self.transformer_block(value, key, query, src_mask)


class Decoder(nn.Module):
    def __init__(
        self,
        trg_vocab_size,
        embed_size,
        num_layers,
        heads,
        forward_expansion,
        dropout,
        max_length,
    ):
        super().__init__()
        self.embedding = TokenEmbedding(trg_vocab_size, embed_size, max_length, dropout)
        self.layers = nn.ModuleList(
            [
                DecoderBlock(embed_size, heads, forward_expansion, dropout)
                for _ in range(num_layers)
            ]
        )

        self.fc_out = nn.Linear(embed_size, trg_vocab_size)

    def forward(self, x, enc_out, src_mask, trg_mask):
        x = self.embedding(x)
        for layer in self.layers:
            x = layer(x, enc_out, enc_out, src_mask, trg_mask)

        return self.fc_out(x)


class Transformer(nn.Module):
    def __init__(
        self,
        src_vocab_size,
        trg_vocab_size,
        src_pad_idx,
        trg_pad_idx,
        embed_size=512,
        num_layers=6,
        forward_expansion=4,
        heads=8,
        dropout=0.1,
        device=None,
        max_length=100,
        shared_vocab=False,
    ):
        super().__init__()
        self.encoder = Encoder(
            src_vocab_size,
            embed_size,
            num_layers,
            heads,
            forward_expansion,
            dropout,
            max_length,
        )

        self.decoder = Decoder(
            trg_vocab_size,
            embed_size,
            num_layers,
            heads,
            forward_expansion,
            dropout,
            max_length,
        )

        self.src_pad_idx = src_pad_idx
        self.trg_pad_idx = trg_pad_idx

        self.decoder.fc_out.weight = self.decoder.embedding.word_embedding.weight
        if shared_vocab:
            if src_vocab_size != trg_vocab_size or src_pad_idx != trg_pad_idx:
                raise ValueError(
                    "A shared vocabulary requires matching sizes and padding IDs"
                )
            self.encoder.embedding.word_embedding.weight = self.decoder.fc_out.weight

        if device is not None:
            self.to(device)

    def make_src_mask(self, src):
        return (src != self.src_pad_idx)[:, None, None, :]

    def make_trg_mask(self, trg):
        length = trg.size(1)
        causal = torch.ones(length, length, dtype=torch.bool, device=trg.device).tril()
        valid_keys = (trg != self.trg_pad_idx)[:, None, None, :]
        return causal & valid_keys

    def forward(self, src, trg):
        src_mask = self.make_src_mask(src)
        trg_mask = self.make_trg_mask(trg)
        enc_src = self.encoder(src, src_mask)
        return self.decoder(trg, enc_src, src_mask, trg_mask)
