import torch.nn as nn
import torch
import torch.nn.functional




# Первая модель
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


#--------------------------------------------------------------------------------------------------------------------------------------
# вторая модель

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


#--------------------------------------------------------------------------------------------------------------------------------------
# 3-я модель

class REBNCONV(nn.Module):
    def __init__(self, in_channels, out_channels, delation =1):
        super().__init__()

        self.conv = nn.Sequential(
            nn.Conv2d(in_channels=in_channels, out_channels=out_channels, kernel_size=3,  padding= delation, dilation=delation),
            nn.BatchNorm2d(num_features=out_channels),
            nn.ReLU()
        )
    def forward(self, x):
        return self.conv(x)


class RSU(nn.Module):
    def __init__(self, depth, in_channels, mid_channels, out_channels):
        super().__init__()

        self.depth = depth
        self.input_conv = REBNCONV(in_channels, out_channels)




        self.encoder = nn.ModuleList()
        self.encoder.append(REBNCONV(out_channels, mid_channels))

        for _ in range(depth - 2):
            self.encoder.append(REBNCONV(mid_channels, mid_channels))




        self.pool = nn.MaxPool2d(kernel_size=2, stride=2, ceil_mode=True)

        self.bottleneck = REBNCONV(mid_channels, mid_channels, delation = 2)





        self.decoder = nn.ModuleList()

        for _ in range(depth - 2):
            self.decoder.append(
                REBNCONV(2 * mid_channels, mid_channels)
            )

        self.decoder.append(
            REBNCONV(2 * mid_channels, out_channels)
        )




    def forward(self, x):
        x = self.input_conv(x)
        out_1  = x

        outs = []

        kstl = 0
        for layer in self.encoder:
            x = layer(x)
            outs.append(x)
            if kstl == self.depth - 2:
                break
            kstl +=1
            x = self.pool(x)

        x = self.bottleneck(x)

        for i, out in enumerate(outs[::-1]):
            x = torch.nn.functional.interpolate(x, size=out.shape[-2:], mode="bilinear", align_corners=False)
            x = torch.cat((out, x), dim=1)
            x = self.decoder[i](x)


        return x + out_1






class RSU4F(nn.Module):
    def __init__(self, in_channels, mid_channels, out_channels):
        super().__init__()

        self.input_conv = REBNCONV(in_channels, out_channels)

        self.encoder = nn.ModuleList([
            REBNCONV(out_channels, mid_channels, 1),
            REBNCONV(mid_channels, mid_channels, 2),
            REBNCONV(mid_channels, mid_channels, 4)
        ])

        self.bottleneck = REBNCONV(mid_channels, mid_channels, 8)

        self.decoder = nn.ModuleList([
            REBNCONV(2 * mid_channels, mid_channels, 4),
            REBNCONV(2 * mid_channels, mid_channels, 2),
            REBNCONV(2 * mid_channels, out_channels, 1)
        ])

    def forward(self, x):
        x = self.input_conv(x)
        out_1 = x

        outs = []

        for layer in self.encoder:
            x = layer(x)
            outs.append(x)

        x = self.bottleneck(x)

        for i, out in enumerate(outs[::-1]):
            x = torch.cat((x, out), dim=1)
            x = self.decoder[i](x)

        return x + out_1


class ZeffirusSisterU2Net(nn.Module):
    def __init__(self, in_channels=3, out_channels=1):
        super().__init__()

        self.encoder = nn.ModuleList([
            RSU(7, in_channels, 32, 64),
            RSU(6, 64, 32, 128),
            RSU(5, 128, 64, 256),
            RSU(4, 256, 128, 512),
            RSU4F(512, 256, 512),
            RSU4F(512, 256, 512)
        ])

        self.pool = nn.MaxPool2d(
            kernel_size=2,
            stride=2,
            ceil_mode=True
        )

        self.decoder = nn.ModuleList([
            RSU4F(1024, 256, 512),
            RSU(4, 1024, 128, 256),
            RSU(5, 512, 64, 128),
            RSU(6, 256, 32, 64),
            RSU(7, 128, 16, 64)
        ])

        self.side = nn.ModuleList([
            nn.Conv2d(channels, out_channels, 3, padding=1)
            for channels in [64, 64, 128, 256, 512, 512]
        ])

        self.fusion = nn.Conv2d(
            6 * out_channels,
            out_channels,
            kernel_size=1
        )

    def forward(self, x, return_side_outputs=False):
        input_size = x.shape[-2:]

        encoder_outs = []

        for i, layer in enumerate(self.encoder):
            x = layer(x)
            encoder_outs.append(x)

            if i != len(self.encoder) - 1:
                x = self.pool(x)

        decoder_outs = []

        for i, out in enumerate(encoder_outs[:-1][::-1]):
            x = torch.nn.functional.interpolate(
                x,
                size=out.shape[-2:],
                mode="bilinear",
                align_corners=False
            )

            x = torch.cat((x, out), dim=1)
            x = self.decoder[i](x)
            decoder_outs.append(x)

        features = decoder_outs[::-1] + [encoder_outs[-1]]
        side_outs = []

        for i, feature in enumerate(features):
            out = self.side[i](feature)

            out = torch.nn.functional.interpolate(
                out,
                size=input_size,
                mode="bilinear",
                align_corners=False
            )

            side_outs.append(out)

        x = torch.cat(side_outs, dim=1)
        x = self.fusion(x)

        if return_side_outputs:
            return (x, *side_outs)

        return x