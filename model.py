import math

import torch.nn as nn


class Network(nn.Module):
    """Swish MLP or ResNet with nTh - 1 hidden layers."""

    def __init__(self, args):
        super().__init__()

        if args.nTh < 2:
            raise ValueError(f"args.nTh must be >= 2, got {args.nTh}")
        if args.network_type not in ("mlp", "resnet"):
            raise ValueError(f"Unknown network type: {args.network_type}")

        modules = [nn.Linear(args.d, args.dim_h), nn.SiLU()]
        for _ in range(args.nTh - 2):
            if args.network_type == "resnet":
                modules.append(ResidualLayer(args.dim_h))
            else:
                modules.extend([nn.Linear(args.dim_h, args.dim_h), nn.SiLU()])
        modules.append(nn.Linear(args.dim_h, args.d))
        self.net = nn.Sequential(*modules)
        
        # Apply the section 5.1 hidden-layer rule to the readout as in the example code.
        for m in self.net.modules():
            if isinstance(m, nn.Linear):
                nn.init.trunc_normal_(m.weight, mean=0.0, std=math.sqrt(1.0 / m.in_features))
                nn.init.zeros_(m.bias)

    def forward(self, x):
        return self.net(x)


class ResidualLayer(nn.Module):
    """Single-layer residual update used in section 5.4."""

    def __init__(self, dim_h):
        super().__init__()
        self.layer = nn.Linear(dim_h, dim_h)

    def forward(self, x):
        return x + nn.functional.silu(self.layer(x))
