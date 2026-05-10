import math
import torch
from torch import nn


def ConvBNReLU(in_channels, out_channels, kernel_size, stride):
    """
    自定义包括BN ReLU的卷积层，输入(N,in_channels,in_Length)
    输出(N, out_channels, out_Length)，卷积后进行批归一化，
    然后进行RELU激活。
    :param in_channels: 输入张量的通道数
    :param out_channels: 输出张量的通道数
    :param kernel_size: 卷积核尺寸
    :param stride: 卷积核滑动步长
    :return: BN RELU后的卷积输出
    """
    return nn.Sequential(
        nn.Conv1d(in_channels=in_channels, out_channels=out_channels, kernel_size=kernel_size, stride=stride),
        # nn.LayerNorm(out_channels),
        nn.CELU()  # 采用CELU激活函数
    )

class ECALayer(nn.Module):
    def __init__(self, channels, gamma=2, b=1):
        super(ECALayer, self).__init__()
        t = int(abs((math.log(channels, 2) + b) / gamma))  #channel越大t越大
        k = t if t % 2 else t - 1      #即k越大

        self.avg_pool = nn.AdaptiveAvgPool1d(1)
        self.conv = nn.Conv1d(channels, channels, kernel_size=k, padding=int(k / 2), bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        b, c, t = x.size()
        y = self.avg_pool(x)
        y = self.conv(y).view(b, c, 1)
        y = self.sigmoid(y)
        return x * y

'''
i:时间
freq:频率
L:长度 31
'''
def get_ld_dct(t, freq, L):
    result = math.cos(math.pi * freq * (t + 0.5) / L) / math.sqrt(L)
    if freq == 0:
        return result
    else:
        return result * math.sqrt(2)

#                  length=31, fidx=[1]
def get_dct_weights(length, fidx):
    #创建一个空矩阵
    dct_weights = torch.zeros(1, 1, length)
    # split channel for multi-spectral attention
    # c_part = length // len(fidx)
    #i是下标，u是值
    #fidx=[1]
    #i=0
    #u=1
    for i, u in enumerate(fidx):
        for t in range(length):
            val = get_ld_dct(t, u, length)
            dct_weights[0, 0, t] += val/len(fidx)#1
    #返回一个1，1，31的权重矩阵
    return dct_weights

class FecaLayer(nn.Module):
    def __init__(self, channels, gamma=2, b=1):
        super(FecaLayer, self).__init__()
        self.register_buffer("pre_computed_dct_weights",
                             get_dct_weights(length=31, fidx=[1]))  # provide the length of input data here
        t = int(abs((math.log(channels, 2) + b) / gamma))
        k = t if t % 2 else t - 1
        self.conv = nn.Conv1d(channels, channels, kernel_size=k, padding=int(k / 2), bias=False)
        self.sigmoid = nn.Sigmoid()
        self.avg_pool = nn.AdaptiveAvgPool1d(1)

    def forward(self, x):
        n, c, _ = x.size()  # Assuming input shape is (n, c) for n examples and c channels/features
        dot = x * self.pre_computed_dct_weights
        y = torch.sum(dot, dim=2, keepdim=True)  # Calculate dot product between each feature and DCT weights
        # y = self.conv(y).view(n, c, 1)
        y =self.conv(y)
        y = self.sigmoid(y)
        return x * y.expand_as(x)

"######################################################################################################################"

"""Filter3系列，频域注意力机制"""
class Filter3_1(nn.Module):

    def __init__(self):
        super(Filter3_1, self).__init__()
        self.conv1 = ConvBNReLU(in_channels=1, out_channels=25, kernel_size=2, stride=2)
        self.maxpool1 = nn.MaxPool1d(kernel_size=2, stride=2)
        self.conv2 = ConvBNReLU(in_channels=25, out_channels=100, kernel_size=2, stride=2)
        self.maxpool2 = nn.MaxPool1d(kernel_size=2, stride=2)
        self.conv3 = ConvBNReLU(in_channels=100, out_channels=200, kernel_size=2, stride=2)
        self.maxpool3 = nn.MaxPool1d(kernel_size=2, stride=2)
        self.fa = FecaLayer(channels=200)
        self.fc1 = nn.Linear(in_features=6200, out_features=2000)

    def forward(self, x):
       # print(f"输入维度: {x.shape}")  # 调试完记得删掉，否则会刷屏
        #输入维度: torch.Size([2, 1, 2000])
        # 无论输入是 (N, 2000) 还是 (N, 1, 2000)，都统一调整为 (N, 1, 2000)
        if x.dim() == 2:
            x = x.unsqueeze(1) #升维
        elif x.dim() == 4:
            x = x.squeeze(2)  # 把第3维 多出来的那个 1 压掉
        # x = x.unsqueeze(1)
        x = self.conv1(x)
        x = self.maxpool1(x)
        x = self.conv2(x)
        x = self.maxpool2(x)
        x = self.conv3(x)
        x = self.maxpool3(x)
        x = self.fa(x)
        # x = x.view(-1, self.flatten_features(x))
        x = torch.flatten(x, start_dim=1)
        x = self.fc1(x)
        x = torch.celu(x)
        return x

    # @staticmethod
    # def flatten_features(x):
    #     size = x.size()[1:]
    #     num_features = 1
    #     for s in size:
    #         num_features *= s
    #     return num_features
