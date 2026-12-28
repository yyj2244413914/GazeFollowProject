# 模型参数目录说明

本目录按使用场景拆分为两套 **DINOv3 ViT + MobileSAM** 模型组合，并保留上游原始仓库 `gazelle-dinov3\`（含推理封装脚本与早期超轻量 `HGNetv2-Pico` 兜底权重）。

> **路径无关说明**：项目内所有推理脚本均基于相对路径自动定位本目录权重，移动项目文件夹无需修改权重路径；所有权重文件（`.onnx` / `.pt`）已在 `.gitignore` 中忽略，重新部署时请按对应文件名放回各子目录（下载来源与论文溯源见 [`../汇报文档/模型底层与应用层公式说明.md`](../汇报文档/模型底层与应用层公式说明.md)）。

---

## 双档位组合对比

| 参数档位 | 适用入口 | 检测模型（DEIMv2-Wholebody34） | 视线模型（Gaze-LLE-DINOv3） | 分割模型 | RTX 4060 实测纯推理 |
|---|---|---|---|---|---|
| **1. `实时演示组合\`** | 跨端网页 `pipeline.py`<br>桌面 GUI `showModel.py` | `deimv2_dinov3_s_wholebody34_1750query_n_batch_640x640.onnx`<br>（DINOv3-S，40.5 MB） | `gazelle_dinov3_vit_tinyplus_1x3x640x640_1xNx4.onnx`<br>（M 档 ViT-Tiny+，AUC 0.9564，52.1 MB） | `mobile_sam.pt`<br>（TinyViT，38.8 MB） | ~95 ms / 帧（约 10.5 fps） |
| **2. `离线高精组合\`** | 离线批处理 `attention_run.py` | `deimv2_dinov3_x_wholebody34_1750query_640x640.onnx`<br>（DINOv3-X，206.4 MB） | `gazelle_dinov3_vits16plus_1x3x640x640_1xNx4.onnx`<br>（X 档 ViT-S/16+，AUC 0.9604，128.3 MB） | `mobile_sam.pt`<br>（TinyViT，38.8 MB） | ~214 ms / 帧（约 4.7 fps） |

---

## 1. `实时演示组合\`（供跨端网页演示与桌面实时 GUI 调用）
- **调用脚本**：
  - `web跨端实时演示子项目\pipeline.py`（`启动演示.bat` / `server.py`）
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

## 3. `gazelle-dinov3\`（上游推理模块与兜底权重）
- 提供 `demo_deimv2_onnx_wholebody34_with_edges.py`（封装 `DEIMv2`、`GazelleHeatmapONNX`、`SimpleSortTracker` 及绘制工具），被离线层、桌面 GUI 与跨端服务共同导入；
- 保留早期超轻量 `HGNetv2-Pico` 权重作为兜底：当目标组合目录缺失对应 `.onnx` 时，脚本会自动回退到此处权重。

---

## 使用注意事项

- **手动切换权重**：`attention_run.py`、`showModel.py`、`server.py` 均支持通过 `--detector <路径>` 和 `--gazelle <路径>` 临时指定任意组合；
- **人头分批上限**：视线模型单批输入人头数 `N ≥ 5` 时显存与耗时会激增约 30 倍，所有脚本默认已按 `--gaze-batch 4` 分块推理，请勿随意调大；
- **GPU 强校验**：默认 `--ep cuda` 会通过 `业务统计层\gpu_guard.py` 校验是否真正运行在 GPU 上，若确需在无独显机器上测试，请显式传入 `--ep cpu`。
