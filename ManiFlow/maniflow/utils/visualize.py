import torch
import torch.nn.functional as F
from PIL import Image
import numpy as np
import matplotlib.pyplot as plt
from typing import Optional, Tuple

def overlay_heatmap(
    image_path: str,
    heatmap_tensor: torch.Tensor,
    normalize: bool = False,                # 是否对热力图进行归一化（0~1）
    color_bar: bool = True,                    # 是否显示颜色条
    alpha: float = 0.6,                    # 热力图透明度（0~1）
    cmap: str = 'jet',                     # 颜色映射（'jet', 'viridis', 'plasma', 'hot' 等）
    save_path: Optional[str] = None,       # 若提供路径则保存图片
    figsize: Tuple[int, int] = (10, 10),
) -> None:
    """
    根据图片路径和 PyTorch Tensor 热力图，实现热力图叠加可视化。
    - 自动处理 tensor 与图片长宽不一致的情况（使用双线性插值缩放）
    - 支持 GPU tensor
    - 显示关键区域（高值区域颜色更亮）
    """
    
    # ==================== 1. 加载原始图片 ====================
    img_pil = Image.open(image_path).convert('RGB')
    img_width, img_height = img_pil.size
    img_np = np.array(img_pil)                     # shape: (H, W, 3)
    
    # ==================== 2. 处理热力图 Tensor ====================
    # 支持常见形状: [H, W]
    tensor = heatmap_tensor.detach().cpu()         # 确保在 CPU
    
    
    # 转成 [1, 1, H', W'] 以使用 interpolate
    heatmap = tensor.unsqueeze(0).unsqueeze(0).float()
    
    # ==================== 3. 插值缩放到图片原始大小 ====================
    # 使用 bilinear 双线性插值（适合热力图平滑过渡）
    heatmap_resized = F.interpolate(
        heatmap,
        size=(img_height, img_width),      # 目标尺寸 = 图片真实尺寸
        mode='bilinear',
        align_corners=False
    ).squeeze().numpy()                    # 最终形状: (H, W)
    
    # ==================== 4. 归一化到 [0, 1] ====================
    if normalize:
        heatmap_min = heatmap_resized.min()
        heatmap_max = heatmap_resized.max()
        if heatmap_max - heatmap_min < 1e-8:
            heatmap_norm = np.zeros_like(heatmap_resized)
        else:
            heatmap_norm = (heatmap_resized - heatmap_min) / (heatmap_max - heatmap_min)
    else:
        heatmap_norm = heatmap_resized
    
    # ==================== 5. 可视化叠加 ====================
    plt.figure(figsize=figsize)
    plt.imshow(img_np)                         # 显示原始图片
    # 叠加热力图
    im = plt.imshow(
        heatmap_norm,
        cmap=cmap,
        alpha=alpha,                           # 透明度
        interpolation='nearest'
    )
    
    plt.axis('off')
    
    # 添加颜色条（显示强度）
    if color_bar:
        cbar = plt.colorbar(im, fraction=0.046, pad=0.04)
    
    plt.tight_layout()
    
    # 保存或显示
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"✅ 热力图已保存至: {save_path}")
    else:
        plt.show()


if __name__ == "__main__":
    # 示例用法
    image_path = "/home/maox/Figure_1.png"  # 替换为你的图片路径
    heatmap_tensor = torch.rand(16, 16)  # 示例热力图 Tensor，形状为 (H', W')
    
    overlay_heatmap(
        image_path=image_path,
        heatmap_tensor=heatmap_tensor,
        normalize=False,
        alpha=0.7,
        cmap='jet',
        save_path="/home/maox/text.png",  # 设置保存路径或保持 None 以显示
        figsize=(8, 8)
    )