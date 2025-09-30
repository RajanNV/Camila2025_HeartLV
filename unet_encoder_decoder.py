import torch
import torch.nn as nn
import nibabel as nib
import numpy as np
from skimage.transform import resize

# Double Convolution Block
def double_conv(in_channels, out_channels):
    return nn.Sequential(
        nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1),
        nn.BatchNorm2d(out_channels),
        nn.ReLU(inplace=True),
        nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1),
        nn.BatchNorm2d(out_channels),
        nn.ReLU(inplace=True)
    )

# Downsampling Block (Convolution + MaxPooling)
class DownBlock(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)
        self.conv = double_conv(in_channels, out_channels)

    def forward(self, x):
        pooled_conv = self.pool(x)
        conv_output = self.conv(pooled_conv)
        return conv_output

# Upsampling Block (ConvTranspose + Concatenate + Double Convolution)
class UpBlock(nn.Module):
    def __init__(self, in_channels, out_channels, padding=0):
        super().__init__()
        self.up = nn.ConvTranspose2d(in_channels, out_channels, kernel_size=2, stride=2, padding=padding)
        self.conv = double_conv(in_channels, out_channels)

    def forward(self, x1, x2):
        x1 = self.up(x1)
        # Concatenate along the channel axis
        x = torch.cat([x2, x1], dim=1)
        return self.conv(x)

# Full U-Net model
class UNet(nn.Module):
    def __init__(self, in_channels=1, out_channels=1, init_features=8):
        super(UNet, self).__init__()
        features = init_features
        # Encoder path
        self.down1 = double_conv(in_channels, features)
        self.down2 = DownBlock(features, features * 2)
        self.down3 = DownBlock(features * 2, features * 4)
        self.down4 = DownBlock(features * 4, features * 8)

        # Bottleneck
        self.bottleneck = DownBlock(features * 8, features * 16) #Bottleneck(features * 4,features * 8, features * 16)

        # Upsampling path
        self.up4 = UpBlock(features * 16, features * 8)
        self.up3 = UpBlock(features * 8, features * 4)
        self.up2 = UpBlock(features * 4, features * 2)
        self.up1 = UpBlock(features * 2, features)

        # To make sure the output is binary
        self.final_conv = nn.Conv2d(features, out_channels, kernel_size=1)

    def forward(self, x):
        # Downsampling
        conv1 = self.down1(x)
        conv2 = self.down2(conv1)
        conv3 = self.down3(conv2)
        conv4 = self.down4(conv3)

        # Bottleneck
        bottleneck = self.bottleneck(conv4)

        # Upsampling
        up4 = self.up4(bottleneck, conv4)
        up3 = self.up3(up4, conv3)
        up2 = self.up2(up3, conv2)
        up1 = self.up1(up2, conv1)

        return self.final_conv(up1)