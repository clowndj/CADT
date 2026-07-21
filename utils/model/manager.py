"""ModelManager"""

import os
from typing import Optional

import torch
from flwr.app import ArrayRecord

from .models import cnn, resnet


class ModelManager:
    """轻量化模型管理器：只负责模型创建和功能调度"""

    def __init__(self):
        self.model = None
        self.ema = None

    def set_model(self, external_model):
        """直接接收并设置外部模型实例"""
        if not isinstance(external_model, torch.nn.Module):
            raise TypeError("[ModelManager] external_model 必须是 torch.nn.Module 类型")
        
        self.model = external_model
        print(f"[ModelManager] 已接收外部模型: {external_model.__class__.__name__}")
        return self.model

    def create_model(self, model_name, num_input, num_classes, n_blocks=5):

        if model_name == "CNN":
            self.model = cnn.CNN(num_input, num_classes)
        elif model_name == "ResNet8":
            self.model = resnet.customized_resnet8(num_classes=num_classes)
        elif model_name == "ResNet18":
            self.model = resnet.customized_resnet18(num_classes=num_classes)  
        else:
            raise ValueError(f"[ModelManager] Unknown model name: {model_name}")
        
        return self.model
    
    def get_model(self):
        if self.model is None:
            raise ValueError("[ModelManager] Model not created.")
        return self.model
    
    def save(self, path):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        torch.save(self.model.state_dict(), path)
        print(f"[ModelManager] Saved to {path}")


def load_model(
    model_name: str,
    num_classes: int,
    arrays: Optional[ArrayRecord] = None,
    device: torch.device = "cpu",
) -> torch.nn.Module:
    """创建并返回指定模型, 若提供 arrays 则加载其参数到模型中"""

    model_manager = ModelManager()
    model = model_manager.create_model(model_name, 3, num_classes)

    if arrays is not None:
        state_dict = arrays.to_torch_state_dict()
        missing, unexpected = model.load_state_dict(state_dict, strict=False)

    model.to(device)
    return model