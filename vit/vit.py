import math

import torch
import torch.nn as nn


class PatchEmbedding(nn.Module):
    def __init__(self, image_size, patch_size, in_channels, embed_size, dropout):
        super().__init__()
        if patch_size <= 0 or image_size <= 0 or image_size % patch_size:
            raise ValueError("image_size must be a positive multiple of patch_size")

        self.image_size = image_size
        num_patches = (image_size // patch_size) ** 2
        self.patch_embedding = nn.Conv2d(
            in_channels, embed_size, kernel_size=patch_size, stride=patch_size
        )
        self.class_token = nn.Parameter(torch.zeros(1, 1, embed_size))
        self.position_embedding = nn.Parameter(
            torch.empty(1, num_patches + 1, embed_size)
        )
        nn.init.normal_(self.position_embedding, std=0.02)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        if x.shape[-2:] != (self.image_size, self.image_size):
            raise ValueError(
                f"Expected images of size {self.image_size} x {self.image_size}"
            )

        patches = self.patch_embedding(x).flatten(2).transpose(1, 2)
        class_token = self.class_token.expand(x.shape[0], -1, -1)
        embeddings = torch.cat((class_token, patches), dim=1)
        return self.dropout(embeddings + self.position_embedding)


class SelfAttention(nn.Module):
    def __init__(self, embed_size, heads, attention_dropout=0.0):
        super().__init__()
        if heads <= 0 or embed_size % heads:
            raise ValueError(
                "embed_size must be divisible by a positive number of heads"
            )
        self.heads = heads
        self.head_dim = embed_size // heads

        self.values = nn.Linear(embed_size, embed_size)
        self.keys = nn.Linear(embed_size, embed_size)
        self.queries = nn.Linear(embed_size, embed_size)
        self.fc_out = nn.Linear(embed_size, embed_size)
        self.dropout = nn.Dropout(attention_dropout)

    def split_heads(self, x):
        batch, length, _ = x.shape
        return x.reshape(batch, length, self.heads, self.head_dim).transpose(1, 2)

    def forward(self, x):
        values = self.split_heads(self.values(x))
        keys = self.split_heads(self.keys(x))
        queries = self.split_heads(self.queries(x))

        scores = queries @ keys.transpose(-2, -1) / math.sqrt(self.head_dim)
        attention = self.dropout(scores.softmax(dim=-1))
        out = attention @ values
        out = out.transpose(1, 2).flatten(2)
        return self.fc_out(out)


class TransformerBlock(nn.Module):
    def __init__(
        self, embed_size, heads, dropout, forward_expansion, attention_dropout=0.0
    ):
        super().__init__()
        self.attention = SelfAttention(embed_size, heads, attention_dropout)
        self.norm1 = nn.LayerNorm(embed_size, eps=1e-6)
        self.norm2 = nn.LayerNorm(embed_size, eps=1e-6)
        self.feed_forward = nn.Sequential(
            nn.Linear(embed_size, forward_expansion * embed_size),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(forward_expansion * embed_size, embed_size),
        )
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        attention = self.attention(self.norm1(x))
        x = x + self.dropout(attention)
        return x + self.dropout(self.feed_forward(self.norm2(x)))


class Encoder(nn.Module):
    def __init__(
        self,
        image_size,
        patch_size,
        in_channels,
        embed_size,
        num_layers,
        heads,
        forward_expansion,
        dropout,
        attention_dropout,
    ):
        super().__init__()
        self.embedding = PatchEmbedding(
            image_size, patch_size, in_channels, embed_size, dropout
        )
        self.layers = nn.ModuleList(
            [
                TransformerBlock(
                    embed_size, heads, dropout, forward_expansion, attention_dropout
                )
                for _ in range(num_layers)
            ]
        )
        self.norm = nn.LayerNorm(embed_size, eps=1e-6)

    def forward(self, x):
        x = self.embedding(x)
        for layer in self.layers:
            x = layer(x)
        return self.norm(x)


class VisionTransformer(nn.Module):
    def __init__(
        self,
        image_size=224,
        patch_size=16,
        in_channels=3,
        num_classes=1000,
        embed_size=768,
        num_layers=12,
        forward_expansion=4,
        heads=12,
        dropout=0.0,
        attention_dropout=0.0,
    ):
        super().__init__()
        self.encoder = Encoder(
            image_size,
            patch_size,
            in_channels,
            embed_size,
            num_layers,
            heads,
            forward_expansion,
            dropout,
            attention_dropout,
        )
        self.fc_out = nn.Linear(embed_size, num_classes)

    def forward(self, x):
        enc_out = self.encoder(x)
        return self.fc_out(enc_out[:, 0])
