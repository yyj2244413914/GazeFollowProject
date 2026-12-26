# GazeFollow —— 多人视线焦点可视化与分析系统

基于普通摄像头与单张本地消费级 GPU，实现**多人、非接触、实时**的群体视线估计、**动态 ROI 物体掩码分割跟踪**与**量化注意力评分分析**（提供离线高精批处理、桌面多窗口实时 GUI 与手机跨端实时网页演示三种形态）。

---

## 核心特性

- **统一 DINOv3 ViT + MobileSAM 架构，双档位算力适配**：
  - **实时演示组合（S + M + MobileSAM）**：`DEIMv2-S` + `Gaze-LLE-DINOv3 (M, AUC 0.9564)` + `MobileSAM`，RTX 4060 纯推理 ~95 ms/帧（10.5 fps），用于桌面 GUI 与跨端网页演示；
  - **离线高精组合（X + X + MobileSAM）**：`DEIMv2-X` + `Gaze-LLE-DINOv3 (X, AUC 0.9604)` + `MobileSAM`，用于后台批处理导出最高精度样片与报表。
- **全端动态物体分割掩码计分**：以用户 ROI 框为提示词，逐帧视觉跟踪 + `MobileSAM` 抠出精确前景掩码（物体移动掩码跟随，离开画面掩码消失且当帧计 0，回画自动找回；离线缺权重回落 OpenCV GrabCut）。
- **运行前自动按 ROI 数量切换多窗口同步视图**：
  - **0 个 ROI**：自动定位当前画面注意力最集中点与核心聚焦区（2 个同步窗口 + `hotspots.csv`）；
  - **1 个 ROI**：课堂注意力评估，另开独立实时折线窗口（3 个同步窗口）；
  - **≥ 2 个 ROI**：展馆多目标排行，另开独立多色折线窗口 + 独立累计注意力排名窗口（4 个同步窗口，支持滚轮/方向键翻页）。
- **时间戳专属归档 + 全窗口独立 MP4 录制**：每次离线/桌面运行自动在 `结果输出文件夹\YYYYMMDD_HHMMSS\` 下保存全部活动窗口的独立同步 `.mp4`（`original.mp4`、`video_<mode>.mp4`、`live_curve.mp4`、`attention_ranking.mp4`），以及 `得分.xlsx`、`得分曲线.png`、`gaze_log.csv`、`heatmaps.npy` 与累积热力图。
- **跨端实时网页演示**：手机扫码即成无线摄像头，电脑 GPU 实时推理，左右双栏按 `frame_id` 严格同帧同步展示，支持在线框选 ROI、多色折线与排行榜实时联动、一键导出 CSV 与截图。

---

## 目录结构

```
GazeFollow\
├── 模型参数\                         ← 权重目录（.onnx / .pt 已忽略，下载链接见其内 README.md）
│   ├── 实时演示组合\                 DEIMv2-S + Gazelle-M + MobileSAM
│   ├── 离线高精组合\                 DEIMv2-X + Gazelle-X + MobileSAM
│   └── gazelle-dinov3\               上游推理脚本（第三方仓库，单独管理）
├── 业务统计层\                       ← 核心推理、打分与多窗口可视化
│   ├── attention_run.py              离线高精批处理（默认 离线高精组合）
│   ├── showModel.py                  桌面多窗口实时 GUI（默认 实时演示组合）
│   ├── viz_windows.py                公共多窗口同步排版、热点定位、折线/排行画布与多路 MP4 录像
│   ├── calculate.py                  注意力打分引擎 AttentionScorer（动态掩码占比 + 无人帧跳过）
│   ├── run.py                        ROI 弹窗标定（--mark）与离线文本报表
│   └── gpu_guard.py                  GPU 后端强制校验（防静默回落 CPU）
├── web跨端实时演示子项目\            ← 手机摄像头 → 电脑 GPU 实时网页演示（见其内 README.md）
│   ├── server.py / pipeline.py       HTTPS + WebSocket 服务与单帧实时管线
│   ├── roi_segmenter.py              动态目标跟踪 + MobileSAM 实时分割掩码模块（全端共用）
│   ├── web\                          前端界面（同帧双栏、动态掩码、折线与排行榜、CSV/PNG 导出）
│   └── 启动演示.bat                  一键启动脚本
├── 汇报文档\                         ← 配套项目汇报稿与底层原理公式说明
│   ├── 项目汇报稿.md                 背景—市场调研—应用场景—模型原理—现场演示五节汇报稿
│   └── 模型底层与应用层公式说明.md   模型溯源、数据集、论文文献、权重链接与完整公式推导
└── 结果输出文件夹\ / 结果保存文件夹\ 运行归档与历史样片报表
```

---

## 快速开始

> 首次部署请先按 [`模型参数/README.md`](./模型参数/README.md) 下载对应组合的 `.onnx` 与 `mobile_sam.pt` 权重放入指定目录，并确保 `模型参数\gazelle-dinov3\` 中存在上游推理脚本。

### 路线 A：离线高精批处理（`离线高精组合` X + X + MobileSAM）

```powershell
cd 业务统计层
python run.py --mark --clear                  # 可选：标定 ROI（1 个=课堂，≥2 个=展馆；不标则自动聚焦热点）
python attention_run.py --video-mode mix      # 同步显示 2~4 个窗口并归档全部窗口 MP4 + 报表
python attention_run.py --no-roi --video-mode overlay   # 强制进入无 ROI 注意力热点定位模式
python attention_run.py --video-mode mix --no-show      # 后台无窗口运行（仍录制全部窗口 MP4）
```

### 路线 B：桌面多窗口实时 GUI（`实时演示组合` S + M + MobileSAM）

```powershell
cd 业务统计层
python showModel.py --right-mode mix          # 默认跑 sample.mp4
python showModel.py --video 0 --mark          # 接本机摄像头并先弹窗标定 ROI
```

### 路线 C：跨端实时网页演示（手机扫码 + 电脑 CUDA 推理）

进入 `web跨端实时演示子项目\`，直接双击 `启动演示.bat`（详细说明见 [`web跨端实时演示子项目/README.md`](./web跨端实时演示子项目/README.md)）。

---

## GPU 后端与环境说明

- 默认使用 `--ep cuda`（可选 `tensorrt` / `cpu`），内置 `gpu_guard.py` 自动校验 ONNX Runtime 是否真正运行在 GPU 上，避免因缺失 `onnxruntime-gpu` 或 cuDNN 静默回落 CPU。
- 详见 [`汇报文档/模型底层与应用层公式说明.md`](./汇报文档/模型底层与应用层公式说明.md) 与 [`汇报文档/项目汇报稿.md`](./汇报文档/项目汇报稿.md)。
