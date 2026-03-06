# Ultralytics 🚀 AGPL-3.0 License - https://ultralytics.com/license
"""Convolution modules."""

import math
from typing import List
import torch.nn.functional as F
import numpy as np
import torch
import torch.nn as nn

__all__ = (
    "Conv",
    "Conv2",
    "LightConv",
    "DWConv",
    "DWConvTranspose2d",
    "ConvTranspose",
    "Focus",
    "GhostConv",
    "ChannelAttention",
    "SpatialAttention",
    "CBAM",
    "Concat",
    "RepConv",
    "Index",
    "Slice",
    "CBAMFusion",
    "DepthGuidedFusion",
    "GeoMemoryProjector",
    "SobelDualExtract",
    "DecoupledDilatedFusion",
    "CMAFusion",

)


def autopad(k, p=None, d=1):  # kernel, padding, dilation
    """Pad to 'same' shape outputs."""
    if d > 1:
        k = d * (k - 1) + 1 if isinstance(k, int) else [d * (x - 1) + 1 for x in k]  # actual kernel-size
    if p is None:
        p = k // 2 if isinstance(k, int) else [x // 2 for x in k]  # auto-pad
    return p


class Conv(nn.Module):
    """
    Standard convolution module with batch normalization and activation.

    Attributes:
        conv (nn.Conv2d): Convolutional layer.
        bn (nn.BatchNorm2d): Batch normalization layer.
        act (nn.Module): Activation function layer.
        default_act (nn.Module): Default activation function (SiLU).
    """

    default_act = nn.SiLU()  # default activation

    def __init__(self, c1, c2, k=1, s=1, p=None, g=1, d=1, act=True):
        """
        Initialize Conv layer with given parameters.

        Args:
            c1 (int): Number of input channels.
            c2 (int): Number of output channels.
            k (int): Kernel size.
            s (int): Stride.
            p (int, optional): Padding.
            g (int): Groups.
            d (int): Dilation.
            act (bool | nn.Module): Activation function.
        """
        super().__init__()
        self.conv = nn.Conv2d(c1, c2, k, s, autopad(k, p, d), groups=g, dilation=d, bias=False)
        self.bn = nn.BatchNorm2d(c2)
        self.act = self.default_act if act is True else act if isinstance(act, nn.Module) else nn.Identity()

    def forward(self, x):
        """
        Apply convolution, batch normalization and activation to input tensor.

        Args:
            x (torch.Tensor): Input tensor.

        Returns:
            (torch.Tensor): Output tensor.
        """
        return self.act(self.bn(self.conv(x)))

    def forward_fuse(self, x):
        """
        Apply convolution and activation without batch normalization.

        Args:
            x (torch.Tensor): Input tensor.

        Returns:
            (torch.Tensor): Output tensor.
        """
        return self.act(self.conv(x))


class Conv2(Conv):
    """
    Simplified RepConv module with Conv fusing.

    Attributes:
        conv (nn.Conv2d): Main 3x3 convolutional layer.
        cv2 (nn.Conv2d): Additional 1x1 convolutional layer.
        bn (nn.BatchNorm2d): Batch normalization layer.
        act (nn.Module): Activation function layer.
    """

    def __init__(self, c1, c2, k=3, s=1, p=None, g=1, d=1, act=True):
        """
        Initialize Conv2 layer with given parameters.

        Args:
            c1 (int): Number of input channels.
            c2 (int): Number of output channels.
            k (int): Kernel size.
            s (int): Stride.
            p (int, optional): Padding.
            g (int): Groups.
            d (int): Dilation.
            act (bool | nn.Module): Activation function.
        """
        super().__init__(c1, c2, k, s, p, g=g, d=d, act=act)
        self.cv2 = nn.Conv2d(c1, c2, 1, s, autopad(1, p, d), groups=g, dilation=d, bias=False)  # add 1x1 conv

    def forward(self, x):
        """
        Apply convolution, batch normalization and activation to input tensor.

        Args:
            x (torch.Tensor): Input tensor.

        Returns:
            (torch.Tensor): Output tensor.
        """
        return self.act(self.bn(self.conv(x) + self.cv2(x)))

    def forward_fuse(self, x):
        """
        Apply fused convolution, batch normalization and activation to input tensor.

        Args:
            x (torch.Tensor): Input tensor.

        Returns:
            (torch.Tensor): Output tensor.
        """
        return self.act(self.bn(self.conv(x)))

    def fuse_convs(self):
        """Fuse parallel convolutions."""
        w = torch.zeros_like(self.conv.weight.data)
        i = [x // 2 for x in w.shape[2:]]
        w[:, :, i[0] : i[0] + 1, i[1] : i[1] + 1] = self.cv2.weight.data.clone()
        self.conv.weight.data += w
        self.__delattr__("cv2")
        self.forward = self.forward_fuse


class LightConv(nn.Module):
    """
    Light convolution module with 1x1 and depthwise convolutions.

    This implementation is based on the PaddleDetection HGNetV2 backbone.

    Attributes:
        conv1 (Conv): 1x1 convolution layer.
        conv2 (DWConv): Depthwise convolution layer.
    """

    def __init__(self, c1, c2, k=1, act=nn.ReLU()):
        """
        Initialize LightConv layer with given parameters.

        Args:
            c1 (int): Number of input channels.
            c2 (int): Number of output channels.
            k (int): Kernel size for depthwise convolution.
            act (nn.Module): Activation function.
        """
        super().__init__()
        self.conv1 = Conv(c1, c2, 1, act=False)
        self.conv2 = DWConv(c2, c2, k, act=act)

    def forward(self, x):
        """
        Apply 2 convolutions to input tensor.

        Args:
            x (torch.Tensor): Input tensor.

        Returns:
            (torch.Tensor): Output tensor.
        """
        return self.conv2(self.conv1(x))


class DWConv(Conv):
    """Depth-wise convolution module."""

    def __init__(self, c1, c2, k=1, s=1, d=1, act=True):
        """
        Initialize depth-wise convolution with given parameters.

        Args:
            c1 (int): Number of input channels.
            c2 (int): Number of output channels.
            k (int): Kernel size.
            s (int): Stride.
            d (int): Dilation.
            act (bool | nn.Module): Activation function.
        """
        super().__init__(c1, c2, k, s, g=math.gcd(c1, c2), d=d, act=act)


class DWConvTranspose2d(nn.ConvTranspose2d):
    """Depth-wise transpose convolution module."""

    def __init__(self, c1, c2, k=1, s=1, p1=0, p2=0):
        """
        Initialize depth-wise transpose convolution with given parameters.

        Args:
            c1 (int): Number of input channels.
            c2 (int): Number of output channels.
            k (int): Kernel size.
            s (int): Stride.
            p1 (int): Padding.
            p2 (int): Output padding.
        """
        super().__init__(c1, c2, k, s, p1, p2, groups=math.gcd(c1, c2))


class ConvTranspose(nn.Module):
    """
    Convolution transpose module with optional batch normalization and activation.

    Attributes:
        conv_transpose (nn.ConvTranspose2d): Transposed convolution layer.
        bn (nn.BatchNorm2d | nn.Identity): Batch normalization layer.
        act (nn.Module): Activation function layer.
        default_act (nn.Module): Default activation function (SiLU).
    """

    default_act = nn.SiLU()  # default activation

    def __init__(self, c1, c2, k=2, s=2, p=0, bn=True, act=True):
        """
        Initialize ConvTranspose layer with given parameters.

        Args:
            c1 (int): Number of input channels.
            c2 (int): Number of output channels.
            k (int): Kernel size.
            s (int): Stride.
            p (int): Padding.
            bn (bool): Use batch normalization.
            act (bool | nn.Module): Activation function.
        """
        super().__init__()
        self.conv_transpose = nn.ConvTranspose2d(c1, c2, k, s, p, bias=not bn)
        self.bn = nn.BatchNorm2d(c2) if bn else nn.Identity()
        self.act = self.default_act if act is True else act if isinstance(act, nn.Module) else nn.Identity()

    def forward(self, x):
        """
        Apply transposed convolution, batch normalization and activation to input.

        Args:
            x (torch.Tensor): Input tensor.

        Returns:
            (torch.Tensor): Output tensor.
        """
        return self.act(self.bn(self.conv_transpose(x)))

    def forward_fuse(self, x):
        """
        Apply activation and convolution transpose operation to input.

        Args:
            x (torch.Tensor): Input tensor.

        Returns:
            (torch.Tensor): Output tensor.
        """
        return self.act(self.conv_transpose(x))


class Focus(nn.Module):
    """
    Focus module for concentrating feature information.

    Slices input tensor into 4 parts and concatenates them in the channel dimension.

    Attributes:
        conv (Conv): Convolution layer.
    """

    def __init__(self, c1, c2, k=1, s=1, p=None, g=1, act=True):
        """
        Initialize Focus module with given parameters.

        Args:
            c1 (int): Number of input channels.
            c2 (int): Number of output channels.
            k (int): Kernel size.
            s (int): Stride.
            p (int, optional): Padding.
            g (int): Groups.
            act (bool | nn.Module): Activation function.
        """
        super().__init__()
        self.conv = Conv(c1 * 4, c2, k, s, p, g, act=act)
        # self.contract = Contract(gain=2)

    def forward(self, x):
        """
        Apply Focus operation and convolution to input tensor.

        Input shape is (B, C, W, H) and output shape is (B, 4C, W/2, H/2).

        Args:
            x (torch.Tensor): Input tensor.

        Returns:
            (torch.Tensor): Output tensor.
        """
        return self.conv(torch.cat((x[..., ::2, ::2], x[..., 1::2, ::2], x[..., ::2, 1::2], x[..., 1::2, 1::2]), 1))
        # return self.conv(self.contract(x))


class GhostConv(nn.Module):
    """
    Ghost Convolution module.

    Generates more features with fewer parameters by using cheap operations.

    Attributes:
        cv1 (Conv): Primary convolution.
        cv2 (Conv): Cheap operation convolution.

    References:
        https://github.com/huawei-noah/Efficient-AI-Backbones
    """

    def __init__(self, c1, c2, k=1, s=1, g=1, act=True):
        """
        Initialize Ghost Convolution module with given parameters.

        Args:
            c1 (int): Number of input channels.
            c2 (int): Number of output channels.
            k (int): Kernel size.
            s (int): Stride.
            g (int): Groups.
            act (bool | nn.Module): Activation function.
        """
        super().__init__()
        c_ = c2 // 2  # hidden channels
        self.cv1 = Conv(c1, c_, k, s, None, g, act=act)
        self.cv2 = Conv(c_, c_, 5, 1, None, c_, act=act)

    def forward(self, x):
        """
        Apply Ghost Convolution to input tensor.

        Args:
            x (torch.Tensor): Input tensor.

        Returns:
            (torch.Tensor): Output tensor with concatenated features.
        """
        y = self.cv1(x)
        return torch.cat((y, self.cv2(y)), 1)


class RepConv(nn.Module):
    """
    RepConv module with training and deploy modes.

    This module is used in RT-DETR and can fuse convolutions during inference for efficiency.

    Attributes:
        conv1 (Conv): 3x3 convolution.
        conv2 (Conv): 1x1 convolution.
        bn (nn.BatchNorm2d, optional): Batch normalization for identity branch.
        act (nn.Module): Activation function.
        default_act (nn.Module): Default activation function (SiLU).

    References:
        https://github.com/DingXiaoH/RepVGG/blob/main/repvgg.py
    """

    default_act = nn.SiLU()  # default activation

    def __init__(self, c1, c2, k=3, s=1, p=1, g=1, d=1, act=True, bn=False, deploy=False):
        """
        Initialize RepConv module with given parameters.

        Args:
            c1 (int): Number of input channels.
            c2 (int): Number of output channels.
            k (int): Kernel size.
            s (int): Stride.
            p (int): Padding.
            g (int): Groups.
            d (int): Dilation.
            act (bool | nn.Module): Activation function.
            bn (bool): Use batch normalization for identity branch.
            deploy (bool): Deploy mode for inference.
        """
        super().__init__()
        assert k == 3 and p == 1
        self.g = g
        self.c1 = c1
        self.c2 = c2
        self.act = self.default_act if act is True else act if isinstance(act, nn.Module) else nn.Identity()

        self.bn = nn.BatchNorm2d(num_features=c1) if bn and c2 == c1 and s == 1 else None
        self.conv1 = Conv(c1, c2, k, s, p=p, g=g, act=False)
        self.conv2 = Conv(c1, c2, 1, s, p=(p - k // 2), g=g, act=False)

    def forward_fuse(self, x):
        """
        Forward pass for deploy mode.

        Args:
            x (torch.Tensor): Input tensor.

        Returns:
            (torch.Tensor): Output tensor.
        """
        return self.act(self.conv(x))

    def forward(self, x):
        """
        Forward pass for training mode.

        Args:
            x (torch.Tensor): Input tensor.

        Returns:
            (torch.Tensor): Output tensor.
        """
        id_out = 0 if self.bn is None else self.bn(x)
        return self.act(self.conv1(x) + self.conv2(x) + id_out)

    def get_equivalent_kernel_bias(self):
        """
        Calculate equivalent kernel and bias by fusing convolutions.

        Returns:
            (torch.Tensor): Equivalent kernel
            (torch.Tensor): Equivalent bias
        """
        kernel3x3, bias3x3 = self._fuse_bn_tensor(self.conv1)
        kernel1x1, bias1x1 = self._fuse_bn_tensor(self.conv2)
        kernelid, biasid = self._fuse_bn_tensor(self.bn)
        return kernel3x3 + self._pad_1x1_to_3x3_tensor(kernel1x1) + kernelid, bias3x3 + bias1x1 + biasid

    @staticmethod
    def _pad_1x1_to_3x3_tensor(kernel1x1):
        """
        Pad a 1x1 kernel to 3x3 size.

        Args:
            kernel1x1 (torch.Tensor): 1x1 convolution kernel.

        Returns:
            (torch.Tensor): Padded 3x3 kernel.
        """
        if kernel1x1 is None:
            return 0
        else:
            return torch.nn.functional.pad(kernel1x1, [1, 1, 1, 1])

    def _fuse_bn_tensor(self, branch):
        """
        Fuse batch normalization with convolution weights.

        Args:
            branch (Conv | nn.BatchNorm2d | None): Branch to fuse.

        Returns:
            kernel (torch.Tensor): Fused kernel.
            bias (torch.Tensor): Fused bias.
        """
        if branch is None:
            return 0, 0
        if isinstance(branch, Conv):
            kernel = branch.conv.weight
            running_mean = branch.bn.running_mean
            running_var = branch.bn.running_var
            gamma = branch.bn.weight
            beta = branch.bn.bias
            eps = branch.bn.eps
        elif isinstance(branch, nn.BatchNorm2d):
            if not hasattr(self, "id_tensor"):
                input_dim = self.c1 // self.g
                kernel_value = np.zeros((self.c1, input_dim, 3, 3), dtype=np.float32)
                for i in range(self.c1):
                    kernel_value[i, i % input_dim, 1, 1] = 1
                self.id_tensor = torch.from_numpy(kernel_value).to(branch.weight.device)
            kernel = self.id_tensor
            running_mean = branch.running_mean
            running_var = branch.running_var
            gamma = branch.weight
            beta = branch.bias
            eps = branch.eps
        std = (running_var + eps).sqrt()
        t = (gamma / std).reshape(-1, 1, 1, 1)
        return kernel * t, beta - running_mean * gamma / std

    def fuse_convs(self):
        """Fuse convolutions for inference by creating a single equivalent convolution."""
        if hasattr(self, "conv"):
            return
        kernel, bias = self.get_equivalent_kernel_bias()
        self.conv = nn.Conv2d(
            in_channels=self.conv1.conv.in_channels,
            out_channels=self.conv1.conv.out_channels,
            kernel_size=self.conv1.conv.kernel_size,
            stride=self.conv1.conv.stride,
            padding=self.conv1.conv.padding,
            dilation=self.conv1.conv.dilation,
            groups=self.conv1.conv.groups,
            bias=True,
        ).requires_grad_(False)
        self.conv.weight.data = kernel
        self.conv.bias.data = bias
        for para in self.parameters():
            para.detach_()
        self.__delattr__("conv1")
        self.__delattr__("conv2")
        if hasattr(self, "nm"):
            self.__delattr__("nm")
        if hasattr(self, "bn"):
            self.__delattr__("bn")
        if hasattr(self, "id_tensor"):
            self.__delattr__("id_tensor")


# class ChannelAttention(nn.Module):
#     """
#     Channel-attention module for feature recalibration.

#     Applies attention weights to channels based on global average pooling.

#     Attributes:
#         pool (nn.AdaptiveAvgPool2d): Global average pooling.
#         fc (nn.Conv2d): Fully connected layer implemented as 1x1 convolution.
#         act (nn.Sigmoid): Sigmoid activation for attention weights.

#     References:
#         https://github.com/open-mmlab/mmdetection/tree/v3.0.0rc1/configs/rtmdet
#     """

#     def __init__(self, channels: int) -> None:
#         """
#         Initialize Channel-attention module.

#         Args:
#             channels (int): Number of input channels.
#         """
#         super().__init__()
#         self.pool = nn.AdaptiveAvgPool2d(1)
#         self.fc = nn.Conv2d(channels, channels, 1, 1, 0, bias=True)
#         self.act = nn.Sigmoid()

#     def forward(self, x: torch.Tensor) -> torch.Tensor:
#         """
#         Apply channel attention to input tensor.

#         Args:
#             x (torch.Tensor): Input tensor.

#         Returns:
#             (torch.Tensor): Channel-attended output tensor.
#         """
#         return x * self.act(self.fc(self.pool(x)))


# class SpatialAttention(nn.Module):
#     """
#     Spatial-attention module for feature recalibration.

#     Applies attention weights to spatial dimensions based on channel statistics.

#     Attributes:
#         cv1 (nn.Conv2d): Convolution layer for spatial attention.
#         act (nn.Sigmoid): Sigmoid activation for attention weights.
#     """

#     def __init__(self, kernel_size=7):
#         """
#         Initialize Spatial-attention module.

#         Args:
#             kernel_size (int): Size of the convolutional kernel (3 or 7).
#         """
#         super().__init__()
#         assert kernel_size in {3, 7}, "kernel size must be 3 or 7"
#         padding = 3 if kernel_size == 7 else 1
#         self.cv1 = nn.Conv2d(2, 1, kernel_size, padding=padding, bias=False)
#         self.act = nn.Sigmoid()

#     def forward(self, x):
#         """
#         Apply spatial attention to input tensor.

#         Args:
#             x (torch.Tensor): Input tensor.

#         Returns:
#             (torch.Tensor): Spatial-attended output tensor.
#         """
#         return x * self.act(self.cv1(torch.cat([torch.mean(x, 1, keepdim=True), torch.max(x, 1, keepdim=True)[0]], 1)))


class CBAM(nn.Module):
    """
    Convolutional Block Attention Module.

    Combines channel and spatial attention mechanisms for comprehensive feature refinement.

    Attributes:
        channel_attention (ChannelAttention): Channel attention module.
        spatial_attention (SpatialAttention): Spatial attention module.
    """

    def __init__(self, c1, kernel_size=7):
        """
        Initialize CBAM with given parameters.

        Args:
            c1 (int): Number of input channels.
            kernel_size (int): Size of the convolutional kernel for spatial attention.
        """
        super().__init__()
        self.channel_attention = ChannelAttention(c1)
        self.spatial_attention = SpatialAttention(kernel_size)

    def forward(self, x):
        """
        Apply channel and spatial attention sequentially to input tensor.

        Args:
            x (torch.Tensor): Input tensor.

        Returns:
            (torch.Tensor): Attended output tensor.
        """
        return self.spatial_attention(self.channel_attention(x))


class Concat(nn.Module):
    """
    Concatenate a list of tensors along specified dimension.

    Attributes:
        d (int): Dimension along which to concatenate tensors.
    """

    def __init__(self, dimension=1):
        """
        Initialize Concat module.

        Args:
            dimension (int): Dimension along which to concatenate tensors.
        """
        super().__init__()
        self.d = dimension

    def forward(self, x: List[torch.Tensor]):
        """
        Concatenate input tensors along specified dimension.

        Args:
            x (List[torch.Tensor]): List of input tensors.

        Returns:
            (torch.Tensor): Concatenated tensor.
        """
        return torch.cat(x, self.d)


class Index(nn.Module):
    """
    Returns a particular index of the input.

    Attributes:
        index (int): Index to select from input.
    """

    def __init__(self, index=0):
        """
        Initialize Index module.

        Args:
            index (int): Index to select from input.
        """
        super().__init__()
        self.index = index

    def forward(self, x: List[torch.Tensor]):
        """
        Select and return a particular index from input.

        Args:
            x (List[torch.Tensor]): List of input tensors.

        Returns:
            (torch.Tensor): Selected tensor.
        """
        return x[self.index]
    
class Slice(nn.Module):
    """Slice input tensor along a dimension."""
    def __init__(self, slice_idx):
        super().__init__()
        # slice_idx 格式: [start, end, dim] 或 [start, end] (默认 dim=1)
        self.idx = slice_idx 

    def forward(self, x):
        # 假设 x 是 [Batch, Channel, Height, Width]
        if len(self.idx) == 2:
            start, end = self.idx
            dim = 1
        else:
            start, end, dim = self.idx
        
        # 保护边界
        return x.narrow(dim, start, end - start)

# 2. CBAM Components (用于注意力机制)
class ChannelAttention(nn.Module):
    """Channel-attention module."""
    def __init__(self, channels, ratio=16):
        super().__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        self.fc = nn.Sequential(
            nn.Conv2d(channels, channels // ratio, 1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels // ratio, channels, 1, bias=False)
        )
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        avg_out = self.fc(self.avg_pool(x))
        max_out = self.fc(self.max_pool(x))
        out = avg_out + max_out
        return self.sigmoid(out)

class SpatialAttention(nn.Module):
    """Spatial-attention module."""
    def __init__(self, kernel_size=7):
        super().__init__()
        assert kernel_size in (3, 7), 'kernel size must be 3 or 7'
        padding = 3 if kernel_size == 7 else 1
        self.conv = nn.Conv2d(2, 1, kernel_size, padding=padding, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        avg_out = torch.mean(x, dim=1, keepdim=True)
        max_out, _ = torch.max(x, dim=1, keepdim=True)
        x = torch.cat([avg_out, max_out], dim=1)
        x = self.conv(x)
        return self.sigmoid(x)

# 3. CBAMFusion Main Module (用于特征融合)
class CBAMFusion(nn.Module):
    """
    CBAM Fusion Module for RGB-D.
    流程: Concat -> Channel Attention -> Spatial Attention -> 1x1 Conv Reduce
    """
    def __init__(self, c1, c2, k=7, ratio=16):
        super().__init__()
        self.channel_attention = ChannelAttention(c1, ratio=ratio)
        self.spatial_attention = SpatialAttention(kernel_size=k)
        self.fusion_conv = nn.Sequential(
            nn.Conv2d(c1, c2, 1, stride=1, bias=False),
            nn.BatchNorm2d(c2),
            nn.SiLU()
        )

    def forward(self, x):
        # x is a list [rgb, depth]
        x_cat = torch.cat(x, dim=1)
        out = x_cat * self.channel_attention(x_cat)
        out = out * self.spatial_attention(out)
        return self.fusion_conv(out)
class SobelDualExtract(nn.Module):
    """
    双向 Sobel 梯度提取模块 (Sobel Dual-Direction Extractor)
    逻辑: Input -> Sobel(X, Y) -> Abs -> Concat -> Learnable Projection
    作用: 强制深度分支只关注"几何边缘"，忽略绝对深度值的噪声。
    """
    def __init__(self, c1, c2, k=3, s=1):
        super().__init__()
        # 定义标准的 3x3 Sobel 核 (固定参数，不可学习)
        # X 方向: 检测垂直边缘
        kx = torch.tensor([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=torch.float32).view(1, 1, 3, 3)
        # Y 方向: 检测水平边缘
        ky = torch.tensor([[-1, -2, -1], [0, 0, 0], [1, 2, 1]], dtype=torch.float32).view(1, 1, 3, 3)
        
        # 注册为 buffer (不作为模型参数更新，但会随模型保存)
        self.register_buffer('kx', kx)
        self.register_buffer('ky', ky)
        
        self.stride = s
        
        # 投影层: 将 2通道的梯度图 (Gx, Gy) 映射到目标通道 c2
        # 这是为了适配后续网络的通道数 (如 Nano 的 16 或 32)
        self.proj = Conv(2, c2, 1, 1)

    def forward(self, x):
        # x: [Batch, 1, H, W] (Depth Input)
        # 如果输入不是 1 通道 (防御性编程)，取均值
        if x.shape[1] != 1:
            x = x.mean(dim=1, keepdim=True)
            
        # 1. 应用 Sobel 卷积 (功能等同于 cv2.Sobel)
        gx = F.conv2d(x, self.kx, padding=1, stride=self.stride)
        gy = F.conv2d(x, self.ky, padding=1, stride=self.stride)
        
        # 2. 取绝对值 (功能等同于 cv2.convertScaleAbs 的数学部分)
        # 3. 拼接 (保留两个方向的信息，比直接加和更灵活)
        g_feat = torch.cat([torch.abs(gx), torch.abs(gy)], dim=1)
        
        # 4. 投影到特征空间
        return self.proj(g_feat)



class DepthGuidedFusion(nn.Module):
    """
    功能: 深度引导门控 + 残差保护 (Depth Gating + Residual)
    理论: 利用深度图的几何边缘生成 Mask，过滤 RGB 背景噪声；
          保留残差连接以防止生成式深度图(Depth Anything)的伪影干扰。
    公式: F_out = F_rgb + (F_rgb * Sigmoid(Conv(F_depth)))
    """
    def __init__(self, c1, c2):
        super().__init__()
        # c1: 输入通道总和 (RGB + Depth)
        # c2: 输出通道
        
        # 1. 维度对齐与特征混合
        self.cv_mix = Conv(c1, c2, 1, 1) 
        
        # 2. 几何门控生成器 (Geometric Gate)
        self.gate_generator = nn.Sequential(
            nn.Conv2d(c2, c2, kernel_size=3, padding=1, groups=c2, bias=False), # Depthwise 提取局部几何
            nn.BatchNorm2d(c2),
            nn.Conv2d(c2, 1, kernel_size=1, bias=True), # 压缩为空间 Attention Map
            nn.Sigmoid()
        )
        
        # 3. 输出层
        self.cv_out = Conv(c2, c2, 3, 1)

    def forward(self, x):
        # x: [rgb_feat, depth_feat]
        x_cat = torch.cat(x, dim=1)
        f_mixed = self.cv_mix(x_cat)
        
        # 生成门控掩码
        mask = self.gate_generator(f_mixed)
        
        # 增强与残差保护
        f_enhanced = f_mixed + (f_mixed * mask)
        
        return self.cv_out(f_enhanced)
    
class DecoupledDilatedFusion(nn.Module):
    """
    GD-YOLO 核心融合模块: 解耦 + 多尺度膨胀
    
    优势:
    1. 纯净性: 门控信号仅由 Depth 分支触发，完全免疫 RGB 背景纹理干扰。
    2. 鲁棒性: 利用多尺度膨胀卷积，解决伪深度图边缘过细或微小不对齐的问题。
    3. 稀疏适配: 采用 MaxPool 专门提取 Sobel 的高亮边缘信号。
    """
    def __init__(self, c1, c2):
        super().__init__()
        # c1: 输入通道总和 (RGB + Depth)
        # c2: 输出通道
        
        # 1. 基础特征融合投影
        self.cv_mix = nn.Sequential(
            nn.Conv2d(c1, c2, 1, 1, bias=False),
            nn.BatchNorm2d(c2),
            nn.SiLU()
        )
        
        # 2. 多尺度几何感知分支 (输入通道固定为1, 来自 Depth MaxPool)
        c_gate = c2 // 4  # 轻量级中间通道
        
        # 分支1: 精细几何 (Small Field) - 捕捉精准轮廓
        self.branch_fine = nn.Sequential(
            nn.Conv2d(1, c_gate, 3, padding=1, dilation=1, bias=False),
            nn.BatchNorm2d(c_gate),
            nn.ReLU()
        )
        
        # 分支2: 上下文感知 (Large Field) - 捕捉宽容度轮廓
        self.branch_coarse = nn.Sequential(
            nn.Conv2d(1, c_gate, 3, padding=3, dilation=3, bias=False),
            nn.BatchNorm2d(c_gate),
            nn.ReLU()
        )
        
        # 3. 掩膜生成器
        self.mask_gen = nn.Sequential(
            nn.Conv2d(c_gate * 2, 1, 1, bias=True),
            nn.Sigmoid()
        )

        # 4. 最终输出投影
        self.cv_out = nn.Sequential(
            nn.Conv2d(c2, c2, 3, 1, padding=1, bias=False),
            nn.BatchNorm2d(c2),
            nn.SiLU()
        )

    def forward(self, x):
        # x[0]: RGB Feature, x[1]: Depth Feature
        
        # 1. 混合特征 (Base)
        f_mixed = self.cv_mix(torch.cat(x, dim=1))
        
        # 2. 提取纯几何先验 (Pure Geometric Prior)
        d_feat = x[1]
        # MaxPool 提取 Sobel 的高亮稀疏边缘
        d_max = torch.max(d_feat, dim=1, keepdim=True)[0] 
        
        # 3. 多尺度门控生成
        b_fine = self.branch_fine(d_max)
        b_coarse = self.branch_coarse(d_max)
        
        # 拼接不同尺度的几何特征 -> 生成 Mask
        feat_geo = torch.cat([b_fine, b_coarse], dim=1)
        mask = self.mask_gen(feat_geo)
        
        # 4. 残差增强 (Residual Enhancement)
        # 仅在几何边缘清晰区域(mask->1)增强 RGB 特征
        f_out = f_mixed + (f_mixed * mask)
        
        return self.cv_out(f_out)

class GeoMemoryProjector(nn.Module):
    """
    功能: 几何记忆投影 (Geometric Memory Projector)
    理论: 将 Backbone 深处的原始深度特征降维，注入到 FPN 检测头。
          解决 FPN 上采样过程中几何细节(定位信息)稀释的问题。
    """
    def __init__(self, c1, c2):
        super().__init__()
        # c1: Depth Backbone 通道
        # c2: 投影后通道 (通常设为较小值，如 128/256，减少计算量)
        self.proj = nn.Sequential(
            nn.Conv2d(c1, c2, 1, 1, bias=False),
            nn.BatchNorm2d(c2),
            nn.SiLU()
        )

    def forward(self, x):
        return self.proj(x)
    


class CMAFusion(nn.Module):
    """
    Cross-Modal Attention Fusion (CMAFusion)
    将深度特征作为 Query (Q)，RGB特征作为 Key (K) 和 Value (V)。
    模拟人眼利用空间几何先验主动筛选细节纹理的过程。
    """
    def __init__(self, c1, c2):  # c1 为输入通道列表 [c_rgb, c_depth], c2 为输出通道
        super().__init__()
        # 假设 c1 是一个包含两个通道数的列表: [ch_rgb, ch_depth]
        ch_rgb, ch_depth = c1[0], c1[1]
        
        self.q_conv = nn.Conv2d(ch_depth, ch_rgb, 1) # 深度特征投影为 Query
        self.k_conv = nn.Conv2d(ch_rgb, ch_rgb, 1)   # RGB特征投影为 Key
        self.v_conv = nn.Conv2d(ch_rgb, ch_rgb, 1)   # RGB特征投影为 Value
        
        self.softmax = nn.Softmax(dim=-1)
        self.out_conv = nn.Sequential(
            nn.Conv2d(ch_rgb, c2, 1),
            nn.BatchNorm2d(c2),
            nn.SiLU()
        )
        self.gamma = nn.Parameter(torch.zeros(1)) # 可学习的残差权重

    def forward(self, x):
        # x 是来自两个分支的特征列表 [F_rgb, F_depth]
        f_rgb, f_depth = x[0], x[1]
        b, c, h, w = f_rgb.shape
        
        # 1. 生成 Q, K, V
        query = self.q_conv(f_depth).view(b, c, -1) # [B, C, H*W]
        key = self.k_conv(f_rgb).view(b, c, -1)     # [B, C, H*W]
        value = self.v_conv(f_rgb).view(b, c, -1)   # [B, C, H*W]
        
        # 2. 计算深度引导的空间注意力矩阵 (Spatial Attention Map)
        # 这里的注意力矩阵代表了深度信息（几何结构）对纹理特征的“筛选准则”
        attention = self.softmax(torch.bmm(query.transpose(1, 2), key)) # [B, H*W, H*W]
        
        # 3. 几何引导纹理精炼
        out = torch.bmm(value, attention.transpose(1, 2)) # [B, C, H*W]
        out = out.view(b, c, h, w)
        
        # 4. 残差连接与通道映射
        # 模拟“粗看(RGB) + 精看(Depth Attention)”的过程
        return self.out_conv(f_rgb + self.gamma * out)
    

    

