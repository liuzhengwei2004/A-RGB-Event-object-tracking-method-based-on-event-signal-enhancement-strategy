import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.nn.init as init
from timm.models.layers import DropPath, Mlp

class Enhance(nn.Module):

    '''
    #fusion1
    def __init__(self,in_channel=1536,**kwargs):
        super().__init__()
        self.gap = nn.AdaptiveAvgPool2d((1, 1))  # 全局平均池化层
        # conv2_1/B_fc1: 1x1卷积层
        self.conv1 = nn.Conv2d(in_channels=in_channel, out_channels=768, kernel_size=1, stride=1, bias=False)
        self.bn1 = nn.BatchNorm2d(768, momentum=0.95, eps=1e-5)  # 对应CuDNNBatchNorm
        # conv2_1/B_fc2: 1x1卷积层
        self.conv2 = nn.Conv2d(in_channels=768, out_channels=1536, kernel_size=1, stride=1, bias=False)

        self.relu = nn.ReLU(inplace=True)
        nn.init.normal_(self.conv1.weight, mean=0.0, std=0.01)
        nn.init.normal_(self.conv2.weight, mean=0.0, std=0.01)

    def forward(self, x):
        #x = self.gap(x)
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)  # conv2_1/B_fc1/relu

        # conv2_1/B_fc2
        x = self.conv2(x)
        batch_size, channels, height, width = x.size()
        #x = x.view(batch_size, 2, -1, height * width // 2)
        x = F.softmax(x, dim=1)
        return x
    '''


    '''
    #fusion2
    def __init__(self,in_channel=1536,**kwargs):
        super().__init__()
        self.flatten = nn.Flatten(start_dim=1)
        self.gap = nn.AdaptiveAvgPool2d((1, 1))  # 全局平均池化层
        self.fc_1 = nn.Linear(in_features=1536, out_features=2)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        x = self.gap(x)
        x = self.flatten(x)
        x = self.fc_1(x)
        x = F.softmax(x)
        return x

    '''

    '''
    #fusion3
    def __init__(self,in_channel=1536,**kwargs):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels=1536, out_channels=512, kernel_size=3, stride=1, padding=0)
        self.conv2 = nn.Conv2d(in_channels=512, out_channels=512, kernel_size=3, stride=1, padding=0)
        self.conv3 = nn.Conv2d(in_channels=512, out_channels=512, kernel_size=3, stride=1, padding=0)
        self.flatten = nn.Flatten(start_dim=1)
        self.gap = nn.AdaptiveAvgPool2d((1, 1))  # 全局平均池化层
        self.fc_1 = nn.Linear(in_features=512, out_features=2)
        self.sigmoid = nn.Sigmoid()
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        x = self.relu(self.conv1(x))
        x = self.relu(self.conv2(x))
        x = self.relu(self.conv3(x))
        x = self.gap(x)
        x = self.flatten(x)
        x = self.fc_1(x)
        x = self.relu(x)
        x = F.softmax(x)
        return x
    '''


    #fusion4
    def __init__(self, in_channel=1536, **kwargs):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels=1536, out_channels=512, kernel_size=3, stride=1, padding=0)
        self.conv2 = nn.Conv2d(in_channels=512, out_channels=512, kernel_size=3, stride=1, padding=0)
        self.conv3 = nn.Conv2d(in_channels=512, out_channels=512, kernel_size=3, stride=1, padding=0)
        self.flatten = nn.Flatten(start_dim=1)
        self.gap = nn.AdaptiveAvgPool2d((1, 1))  # 全局平均池化层
        self.mlp = Mlp(in_features=512, hidden_features=256,out_features=2)
        self.relu = nn.ReLU(inplace=True)
        self.normbatch = nn.BatchNorm1d(num_features=512)

    def forward(self, x):
        x = self.relu(self.conv1(x))
        x = self.relu(self.conv2(x))
        x = self.relu(self.conv3(x))
        x = self.gap(x)
        x = self.flatten(x)
        x = self.normbatch(x)
        x = self.mlp(x)
        x = F.softmax(x)
        return x
    '''


    #fusion5
    def __init__(self,in_channel=1536,**kwargs):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels=1536, out_channels=1024, kernel_size=3, stride=1, padding=0)
        self.conv2 = nn.Conv2d(in_channels=1024, out_channels=1024, kernel_size=3, stride=1, padding=0)
        self.conv3 = nn.Conv2d(in_channels=1024, out_channels=1024, kernel_size=3, stride=1, padding=0)
        self.flatten = nn.Flatten(start_dim=1)
        self.gap = nn.AdaptiveAvgPool2d((1, 1))  # 全局平均池化层
        self.fc_1 = nn.Linear(in_features=1024, out_features=256)
        self.fc_2 = nn.Linear(in_features=256, out_features=256)
        self.fc_3 = nn.Linear(in_features=256, out_features=2)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        x = self.relu(self.conv1(x))
        x = self.relu(self.conv2(x))
        x = self.relu(self.conv3(x))
        x = self.gap(x)
        x = self.flatten(x)
        x = self.fc_1(x)
        x = self.relu(x)
        x = self.fc_2(x)
        x = self.relu(x)
        x = self.fc_3(x)
        x = F.softmax(x)
        return x
    '''

    '''


    #fusion6 配合futuretotoken使用配合
    def __init__(self,in_channel=1536,**kwargs):
        super().__init__()
        self.conv1 = nn.Conv1d(in_channels=1536, out_channels=256, kernel_size=3, stride=1,padding=1)
        self.conv2 = nn.Conv1d(in_channels=256, out_channels=2, kernel_size=3, stride=1, padding=1)
        self.normbatch = nn.BatchNorm1d(num_features=256)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        x = x.permute(0,2,1)
        x = self.relu(self.normbatch(self.conv1(x)))
        x = self.relu(self.conv2(x))
        x = x.mean(dim=2)
        x = F.softmax(x)
        return x
    '''










