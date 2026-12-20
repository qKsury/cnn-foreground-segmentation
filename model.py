import torch.nn as nn
import torch
import torch.nn.functional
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





class ZeffirusSonsBrotherVGG16BN(nn.Module):
    def __init__(self):
        super().__init__()
        self.block1 = nn.Sequential(
            nn.Conv2d(in_channels=3, out_channels=64, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(num_features=64),
            nn.ReLU(),
            nn.Conv2d(in_channels=64, out_channels=64, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(num_features=64),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2),
        )
        self.block2 = nn.Sequential(
            nn.Conv2d(in_channels=64, out_channels=128, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(num_features=128),
            nn.ReLU(),
            nn.Conv2d(in_channels=128, out_channels=128, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(num_features=128),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2),
        )

        self.block3 = nn.Sequential(
            nn.Conv2d(in_channels=128, out_channels=256, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(num_features=256),
            nn.ReLU(),
            nn.Conv2d(in_channels=256, out_channels=256, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(num_features=256),
            nn.ReLU(),
            nn.Conv2d(in_channels=256, out_channels=256, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(num_features=256),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2),
        )

        self.block4 = nn.Sequential(
            nn.Conv2d(in_channels=256, out_channels=512, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(num_features=512),
            nn.ReLU(),
            nn.Conv2d(in_channels=512, out_channels=512, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(num_features=512),
            nn.ReLU(),
            nn.Conv2d(in_channels=512, out_channels=512, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(num_features=512),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2),
        )

        self.block5 = nn.Sequential(
            nn.Conv2d(in_channels=512, out_channels=512, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(num_features=512),
            nn.ReLU(),
            nn.Conv2d(in_channels=512, out_channels=512, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(num_features=512),
            nn.ReLU(),
            nn.Conv2d(in_channels=512, out_channels=512, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(num_features=512),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2),
        )
        self.encoder1x = nn.Conv2d(
            in_channels=512,
            out_channels=64,
            kernel_size=1,
            stride=1,
        )
        self.encoder4_out = nn.Conv2d(
            in_channels=512,
            out_channels=64,
            kernel_size=1,
            stride=1,
        )
        self.encoder2x = nn.Conv2d(
            in_channels=64,
            out_channels=64,
            kernel_size=3,
            padding=1,
        )
        self.encoder3_out = nn.Conv2d(
            in_channels=256,
            out_channels=64,
            kernel_size=1,
            stride=1,
        )
        self.encoder3x = nn.Conv2d(
            in_channels=64,
            out_channels=64,
            kernel_size=3,
            padding=1,
        )
        self.encoder2_out = nn.Conv2d(
            in_channels=128,
            out_channels=64,
            kernel_size=1,

        )
        self.encoder4x = nn.Conv2d(
            in_channels=64,
            out_channels=64,
            kernel_size=3,
            padding=1,
        )
        self.encoder5x = nn.Conv2d(
            in_channels=64,
            out_channels=64,
            kernel_size=3,
            padding=1,
        )

        self.start_img_conv = nn.Conv2d(
            in_channels=3,
            out_channels=64,
            kernel_size=3,
            stride=1,
            padding=1)


        self.last_conv = nn.Conv2d(
            in_channels=64,
            out_channels=1,
            kernel_size=1,
            stride=1,
        )

    def forward(self, x):
        start_img = x
        x = self.block1(x)
        block1_out = x
        x = self.block2(x)
        block2_out = x
        x = self.block3(x)
        block3_out = x
        x = self.block4(x)
        block4_out = x
        x = self.block5(x)
        block5_out = x



        x = self.encoder1x(x)
        x = torch.nn.functional.interpolate(x, size=block4_out.shape[-2:], mode="bilinear", align_corners=False)
        block4_out = self.encoder4_out(block4_out)
        x = x + block4_out
        x = self.encoder2x(x)
        x = nn.ReLU()(x)


        x = torch.nn.functional.interpolate(x, size=block3_out.shape[-2:], mode="bilinear", align_corners=False)
        block3_out = self.encoder3_out(block3_out)
        x = x + block3_out
        x = self.encoder3x(x)
        x = nn.ReLU()(x)


        x = torch.nn.functional.interpolate(x, size=block2_out.shape[-2:], mode="bilinear", align_corners=False)
        block2_out = self.encoder2_out(block2_out)
        x = x + block2_out
        x = self.encoder4x(x)
        x = nn.ReLU()(x)


        x = torch.nn.functional.interpolate(x, size=block1_out.shape[-2:], mode="bilinear", align_corners=False)
        x = x + block1_out
        x = self.encoder5x(x)
        x = nn.ReLU()(x)

        x = torch.nn.functional.interpolate(x, size=start_img.shape[-2:], mode="bilinear", align_corners=False)
        start_img = self.start_img_conv(start_img)
        x = x + start_img
        x = self.last_conv(x)



        return x


