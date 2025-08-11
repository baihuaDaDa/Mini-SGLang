"""Logits processing."""

import dataclasses
import logging
from typing import Optional

import torch
import torch.distributed as dist
from torch import nn
import torch.nn.functional as F

from mini_sglang.srt.layers.vocab_embedding import ParallelLMHead
from mini_sglang.srt.managers.batch_info import ForwardMode

logger = logging.getLogger(__name__)


@dataclasses.dataclass
class LogitsProcessorOutput:
    # The logits of the next tokens. shape: [#seq, vocab_size]
    next_token_logits: torch.Tensor


class LogitsProcessor(nn.Module):
    def __init__(
        self,
        config,
        skip_all_gather: bool = False,
        logit_scale: Optional[float] = None,
    ):
        super().__init__()
        self.config = config
        self.logit_scale = logit_scale
        self.tp_size = dist.get_world_size()
        self.do_tensor_parallel_all_gather = (
            not skip_all_gather and self.tp_size > 1
        )

    def forward(
        self,
        hidden_states,
        lm_head: ParallelLMHead,
        forward_mode: ForwardMode,
    ) -> LogitsProcessorOutput:
        """
        Process logits with LMHead and forward to the sampler
        
        Args:
            hidden_states:
                Hidden states [batch_size, hidden_dim](Decode) or [batch_size, seq_len, hidden_dim](Extend)
            lm_head: LM head (weights and bias)
            forward_mode: Forward mode (DECODE, EXTEND, etc.)

        Returns:
            LogitsProcessorOutput: Output containing next_token_logits
        """
        # If forward_mode is EXTEND (input is 3D tensor), take the last position (for next token generation)
        if forward_mode.is_extend():
            # [batch_size, seq_len, hidden_dim] -> [batch_size, hidden_dim]
            hidden_states = hidden_states[:, -1, :]
        
        # lm_head forward
        if lm_head.bias is not None:
            logits = F.linear(hidden_states, lm_head.weight, lm_head.bias)
        else:
            logits = F.linear(hidden_states, lm_head.weight)

        # Apply logit scaling if configured
        if self.logit_scale is not None:
            logits = logits * self.logit_scale
        
        # Perform tensor parallel all_gather if needed
        if self.do_tensor_parallel_all_gather:
            logits = self._all_gather_logits(logits)
        
        # Ensure we only keep valid vocabulary size
        if logits.size(-1) > self.config.vocab_size:
            logits = logits[:, :self.config.vocab_size]
        
        return LogitsProcessorOutput(
            next_token_logits=logits
        )
    
    def _all_gather_logits(self, logits: torch.Tensor) -> torch.Tensor:
        """Perform tensor parallel all_gather operation"""
        if not dist.is_initialized():
            return logits
        
        # Gather logits from all ranks
        gathered_logits = [torch.zeros_like(logits) for _ in range(self.tp_size)]
        dist.all_gather(gathered_logits, logits)
        
        # Concatenate along vocabulary dimension
        full_logits = torch.cat(gathered_logits, dim=-1)
        return full_logits
