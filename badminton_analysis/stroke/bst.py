"""BST_0 backbone adapted from the official BST repository.

Reference:
https://github.com/Va6lue/BST-Badminton-Stroke-type-Transformer/blob/main/stroke_classification/model/bst.py

The original module depends on ``positional_encodings``, ``torchinfo`` and
``torch.utils.flop_counter``.  Those are only needed for initialisation,
summaries and FLOP counting.  This local copy keeps the exact parameter names
and forward pass of ``BST_0`` while implementing the sinusoidal positional
encoding inline, so it runs on a CPU-only install.
"""

import math

import torch
from torch import Tensor, nn

from .tempose import FeedForward, MLP_Head, TCN, TransformerEncoder


def positional_encoding_1d(x: Tensor) -> Tensor:
    """Return ``x`` plus a 1-D sinusoidal positional encoding.

    Mirrors ``positional_encodings.torch_encodings.PositionalEncoding1D`` for
    tensors shaped ``(batch, sequence, d_model)``.  The checkpoint overwrites
    the learned embedding parameters, so only the shape matters here.
    """
    batch, seq_len, d_model = x.shape
    position = torch.arange(seq_len, dtype=torch.float32, device=x.device).unsqueeze(1)
    div_term = torch.exp(
        torch.arange(0, d_model, 2, dtype=torch.float32, device=x.device)
        * (-math.log(10000.0) / d_model)
    )
    pe = torch.zeros(seq_len, d_model, dtype=torch.float32, device=x.device)
    pe[:, 0::2] = torch.sin(position * div_term)
    if d_model % 2 == 0:
        pe[:, 1::2] = torch.cos(position * div_term)
    else:
        pe[:, 1::2] = torch.cos(position * div_term[:-1])
    return x + pe.unsqueeze(0).expand(batch, -1, -1)


class MultiHeadCrossAttention(nn.Module):
    def __init__(self, d_model, d_head, n_head, drop_p) -> None:
        super().__init__()
        d_cat = d_head * n_head

        self.h = n_head
        self.to_q = nn.Linear(d_model, d_cat, bias=False)
        self.to_kv = nn.Linear(d_model, d_cat * 2, bias=False)
        self.scale = d_head ** -0.5

        self.attend = nn.Sequential(nn.Softmax(dim=-1), nn.Dropout(drop_p))

        self.tail = (
            nn.Sequential(nn.Linear(d_cat, d_model), nn.Dropout(drop_p, inplace=True))
            if n_head != 1 or d_cat != d_model
            else nn.Identity()
        )

    def forward(self, x1: Tensor, x2: Tensor, mask: Tensor = None) -> Tensor:
        # x1, x2: (b, t, d_model)
        q: Tensor = self.to_q(x1)
        kv: Tensor = self.to_kv(x2)
        b, t, _ = q.shape

        q = q.view(b, t, self.h, -1).transpose(1, 2)
        kv = kv.view(b, t, self.h, -1).chunk(2, dim=-1)
        k, v = map(lambda ts: ts.transpose(1, 2), kv)

        dots: Tensor = (q.contiguous() @ k.transpose(-1, -2).contiguous()) * self.scale
        if mask is not None:
            mask = mask.view(b, 1, 1, t)
            dots = dots.masked_fill(mask == 0.0, -torch.inf)

        coef = self.attend(dots)
        attention: Tensor = coef @ v.contiguous()

        out = attention.transpose(1, 2).reshape(b, t, -1)
        out = self.tail(out)
        return out


class CrossTransformerLayer(nn.Module):
    def __init__(self, d_model, d_head, n_head, hd_mlp, drop_p) -> None:
        super().__init__()
        self.layer_norm1_x1 = nn.LayerNorm(d_model)
        self.layer_norm1_x2 = nn.LayerNorm(d_model)
        self.cross_attn = MultiHeadCrossAttention(d_model, d_head, n_head, drop_p)
        self.layer_norm2 = nn.LayerNorm(d_model)
        self.ff = FeedForward(d_model, d_model, hd_mlp, drop_p)

    def forward(self, x1: Tensor, x2: Tensor, mask=None) -> Tensor:
        x1 = self.layer_norm1_x1(x1)
        x2 = self.layer_norm1_x2(x2)
        x = self.cross_attn(x1, x2, mask)
        z = self.layer_norm2(x)
        x = self.ff(z) + x
        return x


class BST_0(nn.Module):
    """BST-backbone used by the 35-class ShuttleSet checkpoint."""

    def __init__(
        self,
        in_dim,
        seq_len,
        n_class=35,
        n_people=2,
        d_model=100,
        d_head=128,
        n_head=6,
        depth_tem=2,
        depth_inter=1,
        drop_p=0.3,
        mlp_d_scale=4,
        tcn_kernel_size=5,
    ):
        super().__init__()
        if n_people > 2:
            raise NotImplementedError

        self.tcn_pose = TCN(in_dim, [d_model, d_model], tcn_kernel_size, drop_p)
        self.tcn_shuttle = TCN(2, [d_model // 2, d_model], tcn_kernel_size, drop_p)

        self.learned_token_tem = nn.Parameter(torch.randn(1, d_model))
        self.embedding_tem = nn.Parameter(torch.empty(1, 1 + seq_len, d_model))
        self.pre_dropout = nn.Dropout(drop_p, inplace=True)
        self.encoder_tem = TransformerEncoder(
            d_model, d_head, n_head, depth_tem, d_model * mlp_d_scale, drop_p
        )

        self.embedding_cross = nn.Parameter(torch.empty(1, seq_len, d_model))
        self.cross_trans = CrossTransformerLayer(
            d_model, d_head, n_head, d_model * mlp_d_scale, drop_p
        )

        self.learned_token_inter = nn.Parameter(torch.randn(1, d_model))
        self.embedding_inter = nn.Parameter(torch.empty(1, 1 + seq_len, d_model))
        self.encoder_inter = TransformerEncoder(
            d_model, d_head, n_head, depth_inter, d_model * mlp_d_scale, drop_p
        )

        self.mlp_head = MLP_Head(d_model * 3, n_class, d_model * mlp_d_scale, drop_p)

        self.d_model = d_model

        self.init_weights()

    @torch.no_grad()
    def init_weights(self):
        self.embedding_tem.copy_(positional_encoding_1d(self.embedding_tem))
        self.embedding_cross.copy_(positional_encoding_1d(self.embedding_cross))
        self.embedding_inter.copy_(positional_encoding_1d(self.embedding_inter))

        nn.init.normal_(self.learned_token_tem, std=0.02)
        nn.init.normal_(self.learned_token_inter, std=0.02)
        self.apply(self.init_weights_recursive)

    @staticmethod
    def init_weights_recursive(m):
        if isinstance(m, nn.Linear):
            nn.init.xavier_uniform_(m.weight)
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.Conv1d):
            nn.init.xavier_normal_(m.weight)

    def forward(
        self,
        JnB: Tensor,
        shuttle: Tensor,
        video_len: Tensor,
    ) -> Tensor:
        b, t, n, in_dim = JnB.shape
        JnB = JnB.permute(0, 2, 3, 1).reshape(b * n, in_dim, t)
        JnB = self.tcn_pose(JnB)
        JnB = JnB.view(b, n, -1, t).transpose(-2, -1)

        shuttle = shuttle.transpose(1, 2).contiguous()
        shuttle = self.tcn_shuttle(shuttle)
        shuttle = shuttle.unsqueeze(1).transpose(-2, -1)

        x = torch.cat((JnB, shuttle), dim=1)
        _, n, _, d = x.shape

        class_token_tem = self.learned_token_tem.view(1, 1, -1).expand(b * n, -1, -1)
        x = x.view(b * n, t, d)
        x = torch.cat((class_token_tem, x), dim=1) + self.embedding_tem

        range_t = torch.arange(0, 1 + t, device=x.device).unsqueeze(0).expand(b, -1)
        video_len = video_len.unsqueeze(-1)
        mask = range_t < (1 + video_len)
        mask_n = mask.repeat_interleave(n, dim=0)

        x: Tensor = self.pre_dropout(x)
        x = self.encoder_tem(x, mask_n)
        x = x.view(b, n, 1 + t, d)

        p1, p2, shuttle = map(lambda ts: ts.squeeze(1), x.chunk(3, dim=1))

        p1_cls, p2_cls, shuttle_cls = (
            p1[:, 0].contiguous(),
            p2[:, 0].contiguous(),
            shuttle[:, 0].contiguous(),
        )

        p1 = p1[:, 1:].contiguous() + self.embedding_cross
        p2 = p2[:, 1:].contiguous() + self.embedding_cross
        shuttle = shuttle[:, 1:].contiguous() + self.embedding_cross

        cross_mask = mask[:, 1:].contiguous()
        p1_shuttle = self.cross_trans(p1, shuttle, cross_mask)
        p2_shuttle = self.cross_trans(p2, shuttle, cross_mask)

        class_token_inter = self.learned_token_inter.view(1, 1, -1).expand(b, -1, -1)
        p1_shuttle = torch.cat((class_token_inter, p1_shuttle), dim=1) + self.embedding_inter
        p2_shuttle = torch.cat((class_token_inter, p2_shuttle), dim=1) + self.embedding_inter

        p1_shuttle: Tensor = self.encoder_inter(p1_shuttle, mask)
        p2_shuttle: Tensor = self.encoder_inter(p2_shuttle, mask)

        p1_shuttle_cls = p1_shuttle[:, 0, :].contiguous()
        p2_shuttle_cls = p2_shuttle[:, 0, :].contiguous()

        p1_conclusion = p1_cls + p1_shuttle_cls
        p2_conclusion = p2_cls + p2_shuttle_cls

        x = torch.cat((p1_conclusion, p2_conclusion, shuttle_cls), dim=1)
        x = self.mlp_head(x)
        return x
