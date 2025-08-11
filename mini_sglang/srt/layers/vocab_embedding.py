import torch
from torch import nn
import torch.distributed as dist
from torch.nn.parameter import Parameter
from typing import Optional

DEFAULT_VOCAB_PADDING_SIZE = 64


class VocabParallelEmbedding(nn.Module):
    """Vocabulary embedding layer with TP

    Args:
        vocab_size: Size of the vocabulary.
        embedding_dim: Dimension of the embedding vectors.
        tp_rank: Rank of the current GPU in the tensor parallel group.
        tp_size: Total number of GPUs in the tensor parallel group.
        padding_size: Padding size for the vocabulary.
        params_dtype: Data type of the parameters.
    """
    
    def __init__(
        self,
        vocab_size: int,
        embedding_dim: int,
        padding_size: int = DEFAULT_VOCAB_PADDING_SIZE,
        params_dtype: Optional[torch.dtype] = None,
    ):
        super().__init__()
        self.vocab_size = vocab_size
        self.embedding_dim = embedding_dim
        self.tp_rank = dist.get_rank()
        self.tp_size = dist.get_world_size()
        self.padding_size = padding_size
        
        if params_dtype is None:
            params_dtype = torch.get_default_dtype()
            
        # Calculate padded vocab size to ensure divisibility by tp_size
        self.vocab_size_padded = self._pad_vocab_size(vocab_size, padding_size)
        
        # Calculate embedding count per partition
        assert self.vocab_size_padded % self.tp_size == 0, \
            f"Padded vocab size {self.vocab_size_padded} must be divisible by tp_size {self.tp_size}"
        
        self.vocab_size_per_partition = self.vocab_size_padded // self.tp_size
        
        # Calculate vocab range for current partition
        self.vocab_start_index = self.tp_rank * self.vocab_size_per_partition
        self.vocab_end_index = (self.tp_rank + 1) * self.vocab_size_per_partition
        
        # Create embedding layer weights
        self.weight = Parameter(
            torch.empty(
                self.vocab_size_per_partition, 
                embedding_dim, 
                dtype=params_dtype
            )
        )
        
        # Initialize weights
        self._init_weights()
        
    def _pad_vocab_size(self, vocab_size: int, padding_size: int) -> int:
        """Pad vocab size to multiple of padding_size"""
        return ((vocab_size + padding_size - 1) // padding_size) * padding_size
    
    def _init_weights(self):
        """Initialize weights"""
        nn.init.normal_(self.weight, mean=0.0, std=0.02)
        
    def weight_loader(self, param: Parameter, loaded_weight: torch.Tensor):
        """Weight loader function for loading from checkpoints"""
        # Calculate weight slice that current partition should load
        start_idx = self.vocab_start_index
        end_idx = min(self.vocab_end_index, self.vocab_size)
        
        if start_idx < self.vocab_size:
            # Only load if current partition contains valid vocabulary
            shard_size = end_idx - start_idx
            if shard_size > 0:
                # Extract weights for current partition from full weights
                weight_slice = loaded_weight[start_idx:end_idx]
                param.data[:shard_size].copy_(weight_slice)
                
                # Fill remaining part with zeros
                if shard_size < param.size(0):
                    param.data[shard_size:].fill_(0)
            else:
                # If no valid vocabulary, fill all with zeros
                param.data.fill_(0)
        else:
            # If current partition exceeds vocab range, fill all with zeros
            param.data.fill_(0)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        """Forward pass"""
        if self.tp_size == 1:
            return nn.functional.embedding(input_ids, self.weight)
        
        # Tensor parallel case
        # Create mask to identify which tokens belong to current partition
        input_mask = (input_ids >= self.vocab_start_index) & (input_ids < self.vocab_end_index)
        
        # Map input tokens to local indices for current partition
        local_input_ids = input_ids - self.vocab_start_index
        local_input_ids = local_input_ids.clamp(0, self.vocab_size_per_partition - 1)
        
        # Perform embedding lookup
        output = torch.nn.functional.embedding(local_input_ids, self.weight)
        
        # Zero out outputs for tokens not belonging to current partition
        output = output * input_mask.unsqueeze(-1).float()
        
        # All-reduce across all partitions to aggregate results
        if hasattr(torch.distributed, 'is_initialized') and torch.distributed.is_initialized():
            torch.distributed.all_reduce(output, op=torch.distributed.ReduceOp.SUM)
        
        return output
        
    def extra_repr(self) -> str:
        """Additional representation info"""
        return (f'vocab_size={self.vocab_size}, embedding_dim={self.embedding_dim}, '
                f'tp_rank={self.tp_rank}, tp_size={self.tp_size}, '
                f'vocab_size_per_partition={self.vocab_size_per_partition}')
    

class ParallelLMHead(VocabParallelEmbedding):
    """Parallelized LM head.

    Output logits weight matrices used in the Sampler. The weight and bias
    tensors are padded to make sure they are divisible by the number of
    model parallel GPUs.

    Args:
        num_embeddings: vocabulary size.
        embedding_dim: size of hidden state.
        bias: whether to include a bias term.
        params_dtype: type of the parameters.
        padding_size: padding size for the vocabulary.
    """

    def __init__(
        self,
        vocab_size: int,
        embedding_dim: int,
        bias: bool = False,
        padding_size: int = DEFAULT_VOCAB_PADDING_SIZE,
        params_dtype: Optional[torch.dtype] = None,
    ):
        super().__init__(
            vocab_size,
            embedding_dim,
            padding_size=padding_size,
            params_dtype=params_dtype,
        )
        
        if params_dtype is None:
            params_dtype = torch.get_default_dtype()
        
        # Create bias parameter if needed
        if bias:
            self.bias = Parameter(
                torch.empty(self.vocab_size_per_partition, dtype=params_dtype)
            )
            # Initialize bias to zero
            nn.init.zeros_(self.bias)
        else:
            self.register_parameter("bias", None)

    def tie_weights(self, embed_tokens: VocabParallelEmbedding):
        """Tie the weights with word embeddings."""
        self.weight = embed_tokens.weight
        return self

    def forward(self, input_ids: torch.Tensor):
        del input_ids
        raise RuntimeError("LMHead forward should not be called directly. LMHead's weights should be used in the sampler.")
