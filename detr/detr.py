import math

import torch
import torch.nn as nn

from resnet.resnet import ResNet


class PositionEncoding(nn.Module):
    def __init__(self, embed_size):
        super().__init__()
        if embed_size % 4:
            raise ValueError("embed_size must be divisible by 4")
        axis_size = embed_size // 2
        frequencies = 10000.0 ** (-torch.arange(0, axis_size, 2) / axis_size)
        self.register_buffer("frequencies", frequencies)

    def encode_axis(self, length):
        positions = torch.arange(1, length + 1, device=self.frequencies.device)
        angles = positions[:, None] * (2 * math.pi / length) * self.frequencies
        return torch.stack((angles.sin(), angles.cos()), dim=-1).flatten(1)

    def forward(self, x):
        height, width = x.shape[-2:]
        rows = self.encode_axis(height)[:, None, :].expand(-1, width, -1)
        columns = self.encode_axis(width)[None, :, :].expand(height, -1, -1)
        return torch.cat((rows, columns), dim=-1).flatten(0, 1).to(x.dtype)


class SelfAttention(nn.Module):
    def __init__(self, embed_size, heads, dropout):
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
        self.dropout = nn.Dropout(dropout)

    def split_heads(self, x):
        batch, length, _ = x.shape
        return x.reshape(batch, length, self.heads, self.head_dim).transpose(1, 2)

    def forward(self, values, keys, queries):
        values = self.split_heads(self.values(values))
        keys = self.split_heads(self.keys(keys))
        queries = self.split_heads(self.queries(queries))

        scores = queries @ keys.transpose(-2, -1) / math.sqrt(self.head_dim)
        attention = self.dropout(scores.softmax(dim=-1))
        out = attention @ values
        out = out.transpose(1, 2).flatten(2)
        return self.fc_out(out)


class TransformerBlock(nn.Module):
    def __init__(self, embed_size, heads, dropout, forward_expansion):
        super().__init__()
        self.attention = SelfAttention(embed_size, heads, dropout)
        self.norm1 = nn.LayerNorm(embed_size)
        self.norm2 = nn.LayerNorm(embed_size)
        self.feed_forward = nn.Sequential(
            nn.Linear(embed_size, forward_expansion * embed_size),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(forward_expansion * embed_size, embed_size),
        )
        self.dropout = nn.Dropout(dropout)

    def forward(self, value, key, query, query_position):
        attention = self.attention(value, key, query + query_position)
        x = self.norm1(query + self.dropout(attention))
        return self.norm2(x + self.dropout(self.feed_forward(x)))


class Encoder(nn.Module):
    def __init__(self, embed_size, num_layers, heads, forward_expansion, dropout):
        super().__init__()
        self.layers = nn.ModuleList(
            [
                TransformerBlock(embed_size, heads, dropout, forward_expansion)
                for _ in range(num_layers)
            ]
        )

    def forward(self, x, position_encoding):
        for layer in self.layers:
            x = layer(x, x + position_encoding, x, position_encoding)
        return x


class DecoderBlock(nn.Module):
    def __init__(self, embed_size, heads, forward_expansion, dropout):
        super().__init__()
        self.attention = SelfAttention(embed_size, heads, dropout)
        self.norm = nn.LayerNorm(embed_size)
        self.transformer_block = TransformerBlock(
            embed_size, heads, dropout, forward_expansion
        )
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, enc_out, position_encoding, object_queries):
        query = x + object_queries
        attention = self.attention(x, query, query)
        x = self.norm(x + self.dropout(attention))
        return self.transformer_block(
            enc_out, enc_out + position_encoding, x, object_queries
        )


class Decoder(nn.Module):
    def __init__(
        self, num_queries, embed_size, num_layers, heads, forward_expansion, dropout
    ):
        super().__init__()
        self.query_embedding = nn.Embedding(num_queries, embed_size)
        self.layers = nn.ModuleList(
            [
                DecoderBlock(embed_size, heads, forward_expansion, dropout)
                for _ in range(num_layers)
            ]
        )
        self.norm = nn.LayerNorm(embed_size)

    def forward(self, enc_out, position_encoding):
        object_queries = self.query_embedding.weight.unsqueeze(0).expand(
            enc_out.size(0), -1, -1
        )
        x = torch.zeros_like(object_queries)
        for layer in self.layers:
            x = layer(x, enc_out, position_encoding, object_queries)
        return self.norm(x)


class DETR(nn.Module):
    def __init__(
        self,
        num_classes=91,
        num_queries=100,
        embed_size=256,
        num_layers=6,
        forward_expansion=8,
        heads=8,
        dropout=0.1,
    ):
        super().__init__()
        resnet = ResNet()
        self.backbone = nn.Sequential(
            resnet.stem, resnet.stage1, resnet.stage2, resnet.stage3, resnet.stage4
        )
        self.input_projection = nn.Conv2d(2048, embed_size, kernel_size=1)
        self.position_encoding = PositionEncoding(embed_size)
        self.encoder = Encoder(
            embed_size, num_layers, heads, forward_expansion, dropout
        )
        self.decoder = Decoder(
            num_queries, embed_size, num_layers, heads, forward_expansion, dropout
        )

        self.class_head = nn.Linear(embed_size, num_classes + 1)
        self.box_head = nn.Sequential(
            nn.Linear(embed_size, embed_size),
            nn.ReLU(),
            nn.Linear(embed_size, embed_size),
            nn.ReLU(),
            nn.Linear(embed_size, 4),
            nn.Sigmoid(),
        )

    def forward(self, x):
        x = self.input_projection(self.backbone(x))
        position_encoding = self.position_encoding(x)
        x = x.flatten(2).transpose(1, 2)

        enc_out = self.encoder(x, position_encoding)
        dec_out = self.decoder(enc_out, position_encoding)
        return {
            "pred_logits": self.class_head(dec_out),
            "pred_boxes": self.box_head(dec_out),
        }
