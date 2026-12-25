"""A small CNN with (optionally) depthwise-separable convolutions.

The final configuration (separable, width 16, 4 blocks, 128x128 input) has
36,794 trainable parameters, the same as the Keras model of the thesis.
"""

import torch
from torch import nn

# Keras BatchNormalization defaults: momentum 0.99 (PyTorch counts the other
# way, 1 - 0.99) and epsilon 1e-3 (PyTorch default is 1e-5)
BN_MOMENTUM = 0.01
BN_EPS = 1e-3


class SeparableConv2d(nn.Sequential):
    """Depthwise 3x3 convolution followed by a pointwise 1x1, no bias --
    the same as Keras' SeparableConv2D with depth_multiplier=1."""

    def __init__(self, in_channels, out_channels, kernel_size=3):
        super().__init__(
            nn.Conv2d(in_channels, in_channels, kernel_size, padding=kernel_size // 2,
                      groups=in_channels, bias=False),
            nn.Conv2d(in_channels, out_channels, 1, bias=False))


def conv_block(in_channels, out_channels, separable, spatial_dropout):
    layers = []
    for index in range(2):
        channels_in = in_channels if index == 0 else out_channels
        if separable:
            layers.append(SeparableConv2d(channels_in, out_channels))
        else:
            layers.append(nn.Conv2d(channels_in, out_channels, 3, padding=1, bias=False))
        layers += [nn.BatchNorm2d(out_channels, eps=BN_EPS, momentum=BN_MOMENTUM),
                   nn.ReLU(inplace=True)]
    if spatial_dropout > 0:
        # drops whole feature maps; plain dropout drops single pixels, but
        # neighbouring pixels are correlated, so the network compensates
        layers.append(nn.Dropout2d(spatial_dropout))
    layers.append(nn.MaxPool2d(2))
    return nn.Sequential(*layers)


class UltrasoundCNN(nn.Module):
    def __init__(self, width=16, num_blocks=4, separable=True, dropout=0.4,
                 spatial_dropout=0.0, in_channels=1):
        super().__init__()
        blocks = []
        channels = in_channels
        for block_index in range(num_blocks):
            out_channels = width * 2 ** block_index
            blocks.append(conv_block(channels, out_channels, separable, spatial_dropout))
            channels = out_channels
        self.features = nn.Sequential(*blocks)
        self.dropout = nn.Dropout(dropout)
        self.head = nn.Linear(channels, 1)
        self.reset_parameters()

    def reset_parameters(self):
        """Glorot-uniform weights and zero biases, like Keras, instead of
        PyTorch's Kaiming-uniform default."""
        for module in self.modules():
            if isinstance(module, (nn.Conv2d, nn.Linear)):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)

    def forward(self, x):
        x = self.features(x)
        # global average pooling as a mean: AdaptiveAvgPool2d has no
        # deterministic CUDA backward
        x = x.mean(dim=(2, 3))
        x = self.dropout(x)
        # the logit is computed in full precision: under float16 autocast the
        # scores would be rounded and the AUC slightly wrong
        with torch.autocast(device_type=x.device.type, enabled=False):
            return self.head(x.float()).squeeze(1)


def build_model(config):
    return UltrasoundCNN(width=config["width"], num_blocks=config.get("num_blocks", 4),
                         separable=config["separable"], dropout=config["dropout"],
                         spatial_dropout=config["spatial_dropout"])


def count_parameters(model):
    """Trainable parameters plus BatchNorm running statistics -- the number
    Keras' count_params() reports, so results tables stay comparable."""
    weights = sum(p.numel() for p in model.parameters())
    stats = sum(b.numel() for name, b in model.named_buffers()
                if name.endswith(("running_mean", "running_var")))
    return weights + stats
