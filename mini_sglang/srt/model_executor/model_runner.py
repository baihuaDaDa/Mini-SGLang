"""Simplified ModelRunner for Mini-SGLang.

This is a simplified version of the original ModelRunner that removes:
- Distributed training (TP/PP/DP) 
- Speculative decoding
- LoRA adapters
- Complex attention backends
- CUDA graphs
- Detailed profiling and metrics
- CPU offloading
- Multi-modal inputs

For production use, you would need to:
1. Implement actual model loading using transformers or custom model classes
2. Replace placeholder forward implementations with real model.forward() calls
3. Add proper error handling and validation
4. Implement actual sampling strategies beyond greedy sampling
5. Add support for batched inference optimizations
"""

import logging
from typing import Optional

import torch

from mini_sglang.srt.configs.model_config import ModelConfig
from mini_sglang.srt.layers.attn_backend.torch_native_backend import TorchNativeAttnBackend
from mini_sglang.srt.layers.logits_processor import LogitsProcessorOutput
from mini_sglang.srt.layers.sampler import Sampler
from mini_sglang.srt.mem_cache.allocator import (
    BaseTokenToKVPoolAllocator,
    TokenToKVPoolAllocator,
    PagedTokenToKVPoolAllocator,
)
from mini_sglang.srt.mem_cache.memory_pool import (
    ReqToTokenPool,
    KVCache,
    MHATokenToKVPool,
)
from mini_sglang.srt.managers.batch_info import Batch
from mini_sglang.srt.model_executor.model_loader import DefaultModelLoader
from mini_sglang.srt.sampling.sampling_batch_info import SamplingBatchInfo
from mini_sglang.srt.server_args import ServerArgs

logger = logging.getLogger(__name__)


class ModelRunner:
    """ModelRunner runs the forward passes of the models."""

    def __init__(
        self,
        model_config: ModelConfig,
        gpu_id: int,
        tp_rank: int,
        tp_size: int,
        server_args: ServerArgs,
        req_to_token_pool: Optional[ReqToTokenPool] = None,
        kv_cache_pool: Optional[KVCache] = None,
        token_to_kv_pool_allocator: Optional[BaseTokenToKVPoolAllocator] = None,
    ):
        # Basic configuration
        self.device = server_args.device or "cuda"
        self.gpu_id = gpu_id
        self.tp_rank = tp_rank
        self.tp_size = tp_size
        self.model_config = model_config
        self.server_args = server_args
        self.page_size = server_args.page_size or 1  # Default page size for mini implementation
        
        # Memory pools
        self.req_to_token_pool = req_to_token_pool
        self.kv_cache_pool = kv_cache_pool
        self.token_to_kv_pool_allocator = token_to_kv_pool_allocator
        
        # Model and sampling
        self.model = DefaultModelLoader.load_model(model_config)
        self.sampler = Sampler()
        
        # Simple initialization
        self.initialize()

    def initialize(self):
        """Initialize the model runner."""

        # Initialize attention backend
        self.init_attention_backend()

        # Initialize memory pools if not provided
        self.init_memory_pool()
        
        logger.info("ModelRunner initialized successfully")

    def init_attention_backend(self):
        """Init attention kernel backend."""
        self.attn_backend = TorchNativeAttnBackend()

    def init_memory_pool(
        self,
        max_running_requests,
        max_total_tokens,
    ):
        """Initialize memory pools."""
        if self.req_to_token_pool is None:
            self.req_to_token_pool = ReqToTokenPool(
                size=max_running_requests,
                max_context_len=max_total_tokens,
                device=self.device,
            )

        if self.token_to_kv_pool_allocator is None:
            if self.kv_cache_pool is None:
                # Create KV cache
                self.kv_cache_pool = MHATokenToKVPool(
                    size=max_total_tokens,
                    page_size=self.page_size,
                    dtype=torch.float16,  # Default dtype
                    head_num=self.model_config.num_heads,
                    head_dim=self.model_config.head_dim,
                    layer_num=self.model_config.num_hidden_layers,
                    device=self.device,
                )
            
            # Create allocator
            self.token_to_kv_pool_allocator = TokenToKVPoolAllocator(
                size=max_total_tokens,
                dtype=torch.int64,
                device=self.device,
                kvcache=self.kv_cache_pool,
                need_sort=False,
            )

        logger.info("Memory pools initialized")

    def forward_decode(self, batch: Batch) -> LogitsProcessorOutput:
        """Forward pass for decode phase."""
        assert batch.forward_mode.is_decode()
        batch.attn_backend = self.attn_backend

        return self.model.forward(batch.input_ids, batch.positions, batch)

    def forward_extend(self, batch: Batch) -> LogitsProcessorOutput:
        """Forward pass for extend/prefill phase."""
        assert batch.forward_mode.is_extend()
        batch.attn_backend = self.attn_backend

        return self.model.forward(batch.input_ids, batch.positions, batch)

    def forward(self, batch: Batch) -> LogitsProcessorOutput:
        """Main forward pass."""
        if batch.forward_mode.is_decode():
            return self.forward_decode(batch)
        elif batch.forward_mode.is_extend():
            return self.forward_extend(batch)
        else:
            raise ValueError(f"Unsupported forward mode: {batch.forward_mode}")


    def sample(
        self,
        logits_output: LogitsProcessorOutput,
        batch: Batch,
    ) -> torch.Tensor:
        """Sample and compute logprobs and update logits_output.

        Args:
            logits_output: The logits output from the model forward
            forward_batch: The forward batch that generates logits_output

        Returns:
            A list of next_token_ids
        """
        
        batch.sampling_info.apply_logits_bias(logits_output.next_token_logits)

        # Sample the next tokensbatch
        next_token_ids = self.sampler(
            logits_output,
            batch.sampling_info,
        )

        # Store results in req_info
        for i, req in enumerate(batch.reqs):
            req.output_ids = next_token_ids[i].tolist()
            req.fill_ids = req.origin_input_ids + req.output_ids
            req.prefix_indices = self.req_to_token_pool.req_to_token[req.req_pool_idx][:len(req.fill_ids)-1]
            req.extend_input_len = len(req.fill_ids) - len(req.prefix_indices)

        return next_token_ids
