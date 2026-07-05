import torch
import torch.nn as nn

class PatchDiscriminator(nn.Module):
    def __init__(self, in_channels=2, base_width=32):
        super().__init__()
        # Input: concatenated (MODIS, Landsat/Pred) -> in_channels=2
        # 4 conv layers (stride 2, no pooling), doubling width
        # 32 -> 64 -> 128 -> 256
        # End in a Conv2d down to a single-channel output map
        
        self.model = nn.Sequential(
            nn.Conv2d(in_channels, base_width, kernel_size=4, stride=2, padding=1),
            nn.LeakyReLU(0.2, inplace=True),
            
            nn.Conv2d(base_width, base_width * 2, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(base_width * 2),
            nn.LeakyReLU(0.2, inplace=True),
            
            nn.Conv2d(base_width * 2, base_width * 4, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(base_width * 4),
            nn.LeakyReLU(0.2, inplace=True),
            
            nn.Conv2d(base_width * 4, base_width * 8, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(base_width * 8),
            nn.LeakyReLU(0.2, inplace=True),
            
            # Single-channel output map
            nn.Conv2d(base_width * 8, 1, kernel_size=4, stride=1, padding=1)
        )
        
    def forward(self, modis, target):
        # Channel-concatenate MODIS input and Landsat/Pred target
        x = torch.cat([modis, target], dim=1)
        return self.model(x)
