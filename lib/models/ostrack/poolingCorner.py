import torch
import torch.nn as nn

class Cornerpooling(nn.Module):
    def __init__(self, embed_dims=[64, 256, 768], inplanes=3, downsamping=4, **kwargs):
        super().__init__()
        self.embed_dims = embed_dims
        self.conv0_0 = nn.Conv2d(in_channels=inplanes, out_channels=embed_dims[0], kernel_size=1, stride=1, padding=0)
        self.conv0_1 = nn.Conv2d(in_channels=embed_dims[0], out_channels=embed_dims[0], kernel_size=1, stride=1, padding=0)


        self.max_pool0_0 = nn.MaxPool2d(kernel_size=int(downsamping/2), stride=int(downsamping/2))
        self.avg_pool0_0 = nn.AvgPool2d(kernel_size=int(downsamping/2), stride=int(downsamping/2))

        self.conv1_0 = nn.Conv2d(in_channels=embed_dims[0], out_channels=embed_dims[1], kernel_size=2, stride=2, padding=0)
        self.conv1_1 = nn.Conv2d(in_channels=embed_dims[1], out_channels=embed_dims[2], kernel_size=1, stride=1, padding=0)


        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):

        # stage 1
        x = self.relu(self.conv0_0(x))
        x = self.max_pool0_0(x)
        x = self.relu(self.conv0_1(x))
        x_avg = self.avg_pool0_0(x)
        x_max = self.max_pool0_0(x)
        x = x_max + x_avg
        x=self.relu(self.conv1_0(x))
        x_avg = self.avg_pool0_0(x)
        x_max = self.max_pool0_0(x)
        x = x_max + x_avg
        x = self.relu(self.conv1_1(x))
        return x