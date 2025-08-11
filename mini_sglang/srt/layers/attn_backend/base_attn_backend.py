from __future__ import annotations

from abc import ABC, abstractmethod

import torch

from mini_sglang.srt.layers.attention import Attention
from mini_sglang.srt.managers.batch_info import Batch


class AttentionBackend(ABC):
    """The base class of attention backends"""

    @abstractmethod
    def init_forward_metadata(self, batch: Batch):
        """Init the metadata for a forward pass."""
        raise NotImplementedError()

    def forward(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        layer: Attention,
        batch: Batch,
        save_kv_cache: bool = True,
    ):
        """Run forward on an attention layer."""
        if batch.forward_mode.is_idle():
            return q.new_empty(q.shape[0], layer.tp_q_head_num * layer.head_dim)
        elif batch.forward_mode.is_decode():
            return self.forward_decode(
                q,
                k,
                v,
                layer,
                batch,
                save_kv_cache=save_kv_cache,
            )
        else:
            return self.forward_extend(
                q,
                k,
                v,
                layer,
                batch,
                save_kv_cache=save_kv_cache,
            )

    def forward_decode(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        layer: Attention,
        batch: Batch,
        save_kv_cache: bool = True,
    ):
        """Run a forward for decode."""
        raise NotImplementedError()

    def forward_extend(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        layer: Attention,
        batch: Batch,
        save_kv_cache: bool = True,
    ):
        """Run a forward for extend."""
        raise NotImplementedError()
