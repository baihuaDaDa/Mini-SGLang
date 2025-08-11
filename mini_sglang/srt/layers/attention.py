"""Attention"""
from __future__ import annotations

from torch import nn

from mini_sglang.srt.managers.batch_info import Batch

class Attention(nn.Module):
    """
    The attention layer implementation.
    """

    def __init__(
        self,
        num_heads: int,
        head_dim: int,
        scaling: float,
        num_kv_heads: int,
        layer_id: int,
        v_head_dim: int = -1,
    ):
        super().__init__()
        self.tp_q_head_num = num_heads
        self.tp_k_head_num = num_kv_heads
        self.tp_v_head_num = num_kv_heads
        self.head_dim = head_dim
        self.qk_head_dim = head_dim
        self.v_head_dim = v_head_dim if v_head_dim != -1 else head_dim
        self.scaling = scaling
        self.layer_id = layer_id

    def forward(
        self,
        q,
        k,
        v,
        batch: Batch,
        save_kv_cache: bool = True,
    ):
        return batch.attn_backend.forward(
            q,
            k,
            v,
            self,
            batch,
            save_kv_cache,
        )
