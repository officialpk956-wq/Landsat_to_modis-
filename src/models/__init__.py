import torch.nn as nn
from .srcnn import SRCNN
from .unet import UNet

class DummyModel(nn.Module):
    """Temporary dummy model for smoke-testing the training driver."""
    def __init__(self):
        super().__init__()
        self.conv = nn.Conv2d(1, 1, kernel_size=3, padding=1)
        
    def forward(self, x):
        return self.conv(x)

_REGISTRY = {
    'dummy': DummyModel,
    'srcnn': SRCNN,
    'unet': UNet
}

def get_model(name, **kwargs):
    if name not in _REGISTRY:
        raise ValueError(f"Model {name} not found in registry. Available: {list(_REGISTRY.keys())}")
    return _REGISTRY[name](**kwargs)
