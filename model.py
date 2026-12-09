import torch.nn as nn


class ZeffirusSon(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels=3,
                               out_channels=16,
                               kernel_size=7,
                               stride=1,
                               padding=3)
        self.relu1 = nn.ReLU()
        self.conv3 = nn.Conv2d(in_channels=16,
                               out_channels=16,
                               kernel_size=7,
                               stride=1,
                               padding=3)
        self.relu2 = nn.ReLU()
        self.conv5 = nn.Conv2d(in_channels=16,
                               out_channels=16,
                               kernel_size=7,
                               stride=1,
                               padding=3)
        self.relu3 = nn.ReLU()
        self.conv_end = nn.Conv2d(in_channels=16, out_channels=1, kernel_size=3, stride=1, padding=1)


    def forward(self, x):
        x = self.conv1(x)
        x = self.relu1(x)
        x = self.conv3(x)
        x = self.relu2(x)
        x = self.conv5(x)
        x = self.relu3(x)
        x = self.conv_end(x)
        return x


