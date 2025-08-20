import glob
import logging
import os
from abc import ABC, abstractmethod

import torch
from torch import nn
from safetensors import safe_open

from mini_sglang.srt.configs.model_config import ModelConfig
from mini_sglang.srt.models.qwen3 import Qwen3ForCausalLM

logger = logging.getLogger(__name__)


class BaseModelLoader(ABC):
    """Base class for model loaders."""

    def __init__(self):
        return

    @abstractmethod
    def download_model(self, model_config: ModelConfig) -> None:
        """Download a model so that it can be immediately loaded."""
        raise NotImplementedError

    @abstractmethod
    def load_model(self, model_config: ModelConfig) -> nn.Module:
        """Load a model with the given configurations."""
        raise NotImplementedError


class DefaultModelLoader(BaseModelLoader):
    """Default model loader for loading weights from local disk."""

    def __init__(self):
        super().__init__()

    def download_model(self, model_config: ModelConfig) -> None:
        """No-op for local loading."""
        pass

    def load_model(self, model_config: ModelConfig) -> nn.Module:
        """Load a model with weights from local path."""
        model = Qwen3ForCausalLM(model_config.hf_config)

        model_path = model_config.model_path
        logger.info(f"Loading model from {model_path}")
        if not os.path.isdir(model_path):
            raise RuntimeError(f"Model path {model_path} is not a directory")

        weight_files = glob.glob(os.path.join(model_path, "*.safetensors"))
        if weight_files:
            weight_files = weight_files
        else:
            raise RuntimeError(f"No weight files found in {model_path}")
        weight_files = sorted(weight_files)

        for weight_file in weight_files:
            logger.info(f"Loading weights from {weight_file}")
            with safe_open(weight_file, framework="pt", device="cpu") as f:
                weights = []
                for key in f.keys():
                    weights.append((key, f.get_tensor(key)))
                model.load_weights(weights)
        return model
