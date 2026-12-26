# 模型参数目录说明

本目录按使用场景拆分为两套模型组合（并保留上游原始仓库 `gazelle-dinov3\`）：

## 1. `实时演示组合\`（供跨端网页演示与桌面实时 GUI 调用）
- **调用脚本**：
  - `web跨端实时演示子项目\pipeline.py`（`启动演示.bat`）
  - `web跨端实时演示子项目\roi_segmenter.py`
  - `业务统计层\showModel.py`
- **包含权重**：
  - `deimv2_dinov3_s_wholebody34_1750query_n_batch_640x640.onnx`（DEIMv2-S，DINOv3 骨干，40.5 MB）
  - `gazelle_dinov3_vit_tinyplus_1x3x640x640_1xNx4.onnx`（Gazelle-M，DINOv3 ViT-Tiny+，52.1 MB）
  - `mobile_sam.pt`（MobileSAM，TinyViT，38.8 MB，动态 ROI 物体掩码分割）

## 2. `离线高精组合\`（供离线批处理生成高精报表与演示样片调用）
- **调用脚本**：
  - `业务统计层\attention_run.py`
- **包含权重**：
  - `deimv2_dinov3_x_wholebody34_1750query_640x640.onnx`（DEIMv2-X，DINOv3 骨干，206.4 MB）
  - `gazelle_dinov3_vits16plus_1x3x640x640_1xNx4.onnx`（Gazelle-X，DINOv3 ViT-S/16+，128.3 MB，全系列最高精度）
  - `mobile_sam.pt`（MobileSAM，TinyViT，38.8 MB，离线目标跟踪与物体掩码分割）

> 所有脚本均支持通过 `--detector <路径>` 和 `--gazelle <路径>` 参数手动临时指定任意组合；若新目录缺失文件，会自动回退到 `gazelle-dinov3\` 下的原始 Pico 权重。
