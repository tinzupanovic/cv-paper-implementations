import torch
import torch.nn as nn


class ScaledTanh(nn.Module):
    def forward(self, x):
        return 1.7159 * ((2 / 3) * x).tanh()


class LeNet(nn.Module):
    def __init__(self):
        super(LeNet, self).__init__()
        self.tanh = ScaledTanh()
        self.pool = nn.AvgPool2d(kernel_size=(2, 2), stride=(2, 2))
        self.conv1 = nn.Conv2d(in_channels=1, out_channels=6, kernel_size=(5, 5))
        self.conv2 = nn.Conv2d(in_channels=6, out_channels=16, kernel_size=(5, 5))
        self.conv3 = nn.Conv2d(in_channels=16, out_channels=120, kernel_size=(5, 5))

        self.linear1 = nn.Linear(120, 84)
        self.linear2 = nn.Linear(84, 10)

    def forward(self, x):
        x = self.tanh(self.conv1(x))
        x = self.pool(x)
        x = self.tanh(self.conv2(x))
        x = self.pool(x)
        x = self.tanh(self.conv3(x))
        x = torch.flatten(x, start_dim=1)
        x = self.tanh(self.linear1(x))
        x = self.linear2(x)

        return x
