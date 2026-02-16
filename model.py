import numpy as np
import torch.nn as nn

class MLP(nn.Module):
    def __init__(self, args):
        super().__init__()

        if args.nTh < 2:
            raise ValueError(f"args.nTh must be >= 2, got {args.nTh}")

        act = nn.SiLU()

        if args.network == 'mlp':
            print('use plain MLP')
            modules = [nn.Linear(args.i_dim, args.h_dim), act]
            for _ in range(args.nTh - 2):
                modules += [nn.Linear(args.h_dim, args.h_dim), act]
            modules += [nn.Linear(args.h_dim, args.o_dim)]
            self.net = nn.Sequential(*modules)

        elif args.network == 'resnet':
            print('use ResNet')
            modules = [nn.Linear(args.i_dim, args.h_dim), act]
            for _ in range(args.nTh - 2):
                modules += [ResBlock(args.h_dim, act)]
            modules += [nn.Linear(args.h_dim, args.o_dim)]
            self.net = nn.Sequential(*modules)

        self._init_params()

    def _init_params(self):
        for m in self.net.modules():
            if isinstance(m, nn.Linear):
                fan_in = nn.init._calculate_correct_fan(m.weight, mode="fan_in")
                nn.init.trunc_normal_(m.weight, mean=0.0, std=float(np.sqrt(1.0 / fan_in)))
                nn.init.constant_(m.bias, 0.0)

    def forward(self, x):
        return self.net(x)

    
class ResBlock(nn.Module):
    def __init__(self, h_dim, act):
        super().__init__()
        self.act = act
        self.fc1 = nn.Linear(h_dim, h_dim)
        self.fc2 = nn.Linear(h_dim, h_dim)

    def forward(self, x):
        y = self.act(self.fc1(x))
        y = self.fc2(y)
        return self.act(x + y)