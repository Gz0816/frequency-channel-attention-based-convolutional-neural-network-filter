import torch
import torch.nn as nn
import torch.nn.functional as F
import math


# =========================================================================
# Part 1: KAN 基础组件 (保持你原有的逻辑，稍微封装以便调用)
# =========================================================================
class KANLinear(nn.Module):
    def __init__(
            self,
            in_features,
            out_features,
            grid_size=5,
            spline_order=3,
            scale_noise=0.1,
            scale_base=1.0,
            scale_spline=1.0,
            enable_standalone_scale_spline=True,
            base_activation=torch.nn.SiLU,
            grid_range=[-1, 1],
    ):
        super(KANLinear, self).__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.grid_size = grid_size
        self.spline_order = spline_order

        h = (grid_range[1] - grid_range[0]) / grid_size
        grid = (
            (
                    torch.arange(-spline_order, grid_size + spline_order + 1) * h
                    + grid_range[0]
            )
            .expand(in_features, -1)
            .contiguous()
        )
        self.register_buffer("grid", grid)

        self.base_weight = nn.Parameter(torch.Tensor(out_features, in_features))
        self.spline_weight = nn.Parameter(
            torch.Tensor(out_features, in_features, grid_size + spline_order)
        )
        if enable_standalone_scale_spline:
            self.spline_scaler = nn.Parameter(
                torch.Tensor(out_features, in_features)
            )
        else:
            self.spline_scaler = None

        self.scale_noise = scale_noise
        self.scale_base = scale_base
        self.scale_spline = scale_spline
        self.enable_standalone_scale_spline = enable_standalone_scale_spline
        self.base_activation = base_activation()
        self.grid_range = grid_range

        self.reset_parameters()

    def b_splines(self, x: torch.Tensor):
        assert x.dim() == 2 and x.size(1) == self.in_features
        grid: torch.Tensor = self.grid
        x = x.unsqueeze(-1)
        bases = ((x >= grid[:, :-1]) & (x < grid[:, 1:])).to(x.dtype)
        for k in range(1, self.spline_order + 1):
            bases = (
                            (x - grid[:, : -(k + 1)])
                            / (grid[:, k:-1] - grid[:, : -(k + 1)])
                            * bases[:, :, :-1]
                    ) + (
                            (grid[:, k + 1:] - x)
                            / (grid[:, k + 1:] - grid[:, 1:-k])
                            * bases[:, :, 1:]
                    )
        return bases.contiguous()

    def curve2coeff(self, x: torch.Tensor, y: torch.Tensor):
        A = self.b_splines(x).transpose(0, 1)
        B = y.transpose(0, 1)
        solution = torch.linalg.lstsq(A, B).solution
        result = solution.permute(2, 0, 1)
        return result.contiguous()

    def reset_parameters(self):
        torch.nn.init.kaiming_uniform_(self.base_weight, a=math.sqrt(5) * self.scale_base)
        with torch.no_grad():
            x_samples = self.grid.T[self.spline_order: -self.spline_order]
            num_samples = x_samples.size(0)
            noise = (
                    (torch.rand(num_samples, self.in_features, self.out_features, device=self.base_weight.device) - 0.5)
                    * self.scale_noise / self.grid_size
            )
            coeffs = self.curve2coeff(x_samples, noise)
            self.spline_weight.data.copy_(
                (self.scale_spline if not self.enable_standalone_scale_spline else 1.0) * coeffs
            )
            if self.enable_standalone_scale_spline:
                torch.nn.init.kaiming_uniform_(self.spline_scaler, a=math.sqrt(5) * self.scale_spline)

    @property
    def scaled_spline_weight(self):
        return self.spline_weight * (
            self.spline_scaler.unsqueeze(-1)
            if self.enable_standalone_scale_spline
            else 1.0
        )

    def forward(self, x: torch.Tensor):
        base_output = F.linear(self.base_activation(x), self.base_weight)
        spline_output = F.linear(
            self.b_splines(x).view(x.size(0), -1),
            self.scaled_spline_weight.view(self.out_features, -1),
        )
        return base_output + spline_output


# =========================================================================
# Part 2: 核心创新模块 - Wavelet-KAN Attention
# =========================================================================
class WaveletKANAttention(nn.Module):
    def __init__(self, in_channels, reduction=4):
        super(WaveletKANAttention, self).__init__()

        # 1. 小波卷积核 (Haar Wavelet)
        # Haar小波非常适合检测阶跃信号（如气体浓度突变）
        # High Pass (Details): [-1, 1]
        # Low Pass (Approx):   [1, 1]

        # 定义固定的小波权重，不需要训练
        self.in_channels = in_channels
        self.register_buffer('haar_high', torch.tensor([[-1.0, 1.0]]).view(1, 1, 2).repeat(in_channels, 1, 1))
        self.register_buffer('haar_low', torch.tensor([[1.0, 1.0]]).view(1, 1, 2).repeat(in_channels, 1, 1))

        mid_channels = max(4, in_channels // reduction)

        # 2. KAN 瓶颈层 (Bottleneck)
        # 传统 SE-Net 这里用的是 Linear -> ReLU -> Linear
        # 我们用 KANLinear -> LayerNorm -> KANLinear
        # 创新点：KAN 能更好地拟合 "频域能量" 到 "通道权重" 的非线性关系

        # 注意：这里输入维度是 in_channels * 2 (因为拼接了高频和低频能量)
        self.kan_fc1 = KANLinear(in_channels * 2, mid_channels, grid_size=3)
        self.norm = nn.LayerNorm(mid_channels)
        self.kan_fc2 = KANLinear(mid_channels, in_channels, grid_size=3)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        # x: [Batch, Channels, Length]
        b, c, l = x.size()

        # Padding 为了保持卷积后长度一致 (可选，但在 GlobalPool 前影响不大)
        x_pad = F.pad(x, (0, 1), mode='replicate')

        # 1. 小波分解 (Depthwise Conv)
        # groups=c 保证每个通道独立计算，不混合通道信息
        high_freq = F.conv1d(x_pad, self.haar_high, groups=c)  # 提取边缘/噪声
        low_freq = F.conv1d(x_pad, self.haar_low, groups=c)  # 提取平滑背景

        # 截取有效部分，保持维度对齐
        high_freq = high_freq[:, :, :l]
        low_freq = low_freq[:, :, :l]

        # 2. 全局特征描述符 (Global Descriptor)
        # 既看平均能量(Avg)，也看最强突变(Max) - 这一点比师兄的强
        # 这里为了简化，我们取绝对值的平均，代表该频段的总能量
        h_pool = F.adaptive_avg_pool1d(torch.abs(high_freq), 1).view(b, c)
        l_pool = F.adaptive_avg_pool1d(torch.abs(low_freq), 1).view(b, c)

        # 融合特征: [Batch, 2*C]
        freq_features = torch.cat([h_pool, l_pool], dim=1)

        # 3. KAN 激励 (Excitation)
        # 学习不同频段能量的重要性
        y = self.kan_fc1(freq_features)
        y = self.norm(y)  # KAN 对输入范围敏感，加个 Norm 更稳
        y = self.kan_fc2(y)
        weights = self.sigmoid(y).view(b, c, 1)

        # 4. 重加权
        return x * weights


# =========================================================================
# Part 3: 整体模型 - WavKANNet
# =========================================================================
class WavKANNet(nn.Module):
    def __init__(self, input_len=2000, output_len=2000):
        super(WavKANNet, self).__init__()

        # --- 卷积特征提取器 (Feature Extractor) ---
        # 保持了你师兄 Filter3 的骨架，因为这部分卷积对提取时序特征很有效
        # Conv1: 2000 -> 1000
        self.conv1 = nn.Sequential(
            nn.Conv1d(1, 25, kernel_size=2, stride=2),
            nn.BatchNorm1d(25),  # 用 BN 替代 InstanceNorm，保留幅度信息
            nn.CELU()
        )
        self.pool1 = nn.MaxPool1d(kernel_size=2, stride=2)  # -> 500

        # Conv2: 500 -> 250
        self.conv2 = nn.Sequential(
            nn.Conv1d(25, 100, kernel_size=2, stride=2),
            nn.BatchNorm1d(100),
            nn.CELU()
        )
        self.pool2 = nn.MaxPool1d(kernel_size=2, stride=2)  # -> 125

        # Conv3: 125 -> 62
        self.conv3 = nn.Sequential(
            nn.Conv1d(100, 200, kernel_size=2, stride=2),
            nn.BatchNorm1d(200),
            nn.CELU()
        )
        self.pool3 = nn.MaxPool1d(kernel_size=2, stride=2)  # -> 31

        # --- 核心创新点 1: 小波 KAN 注意力 ---
        self.wavelet_attention = WaveletKANAttention(in_channels=200)

        # --- 核心创新点 2: KAN 回归器 (Regressor) ---
        # 计算 Flatten 后的维度: 200 channels * 31 length = 6200
        self.flatten_dim = 200 * 31

        # 用 KAN 替代最后的 Linear 层
        # 结构: 6200 -> 3000 -> 2000
        self.kan_regressor = nn.Sequential(
            KANLinear(self.flatten_dim, 3000, grid_size=5),
            nn.LayerNorm(3000),
            nn.SiLU(),
            KANLinear(3000, output_len, grid_size=5)  # 输出层
        )

    def forward(self, x):
        # 输入形状标准化
        if x.dim() == 2:
            x = x.unsqueeze(1)  # (N, 2000) -> (N, 1, 2000)

        # 1. 卷积特征提取
        x = self.conv1(x)
        x = self.pool1(x)

        x = self.conv2(x)
        x = self.pool2(x)

        x = self.conv3(x)
        x = self.pool3(x)

        # 2. 小波 KAN 注意力校准
        # 这里会根据信号的高频突变和低频背景，自动调整每个通道的权重
        x = self.wavelet_attention(x)

        # 3. 展平
        x = x.view(x.size(0), -1)  # (N, 6200)

        # 4. KAN 回归输出
        x = self.kan_regressor(x)

        return x
