# GazeFollow —— 多人场景视线焦点可视化与分析系统

> **Attention Is All You Need（群体视觉注意力分析）**：基于普通单目摄像头与单张本地消费级 GPU（如 RTX 4060 8 GB），实现**多人、非接触、匿名、实时**的群体视线焦点估计、**动态 ROI 物体掩码分割跟踪**与**量化注意力评分分析**。

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![ONNX Runtime](https://img.shields.io/badge/ONNX%20Runtime-CUDA%20%2F%20TensorRT-005CED)](https://onnxruntime.ai/)
[![Backbone](https://img.shields.io/badge/Backbone-DINOv3%20ViT%20%2B%20MobileSAM-0D9488)](#开源仓库与模型依赖声明)
[![Privacy](https://img.shields.io/badge/Privacy-本地离线%20·%20不识人脸%20·%20不评情绪-16A34A)](#隐私安全与合规声明)

![系统四大核心应用场景实测渲染效果总览](./报告撰写文件夹/assets/fig02_four_scenarios_showcase.png)

---

## 目录

- [项目简介与核心特性](#项目简介与核心特性)
- [原创工作与上游复用边界声明](#原创工作与上游复用边界声明)
- [系统架构与双档位模型配置](#系统架构与双档位模型配置)
- [目录结构与子文档导航](#目录结构与子文档导航)
- [环境配置与权重获取](#环境配置与权重获取)
- [快速开始（PowerShell）](#快速开始powershell)
- [实测性能与实验结果](#实测性能与实验结果)
- [开源仓库与模型依赖声明](#开源仓库与模型依赖声明)
- [学术参考文献与 BibTeX 引用](#学术参考文献与-bibtex-引用)
- [隐私安全与合规声明](#隐私安全与合规声明)
- [许可证与第三方协议说明](#许可证与第三方协议说明)

---

## 项目简介与核心特性

本系统覆盖**文博展馆、智慧课堂、商超货架零售与体育赛事导播**四大真实多人线下场景，提供**离线高精批处理**、**桌面多窗口实时 GUI** 与 **Web 跨端实时演示（手机扫码即无线摄像头）**三种完整形态：

- **统一 DINOv3 ViT + MobileSAM 架构，双档位算力适配**：
  - **实时演示组合（S + M + MobileSAM）**：`DEIMv2-DINOv3-S` + `Gaze-LLE-DINOv3 (M, AUC 0.9564)` + `MobileSAM`，RTX 4060 纯推理 ~95 ms/帧（~10.5 fps），服务跨端网页演示与桌面实时 GUI；
  - **离线高精组合（X + X + MobileSAM）**：`DEIMv2-DINOv3-X` + `Gaze-LLE-DINOv3 (X, AUC 0.9604)` + `MobileSAM`，服务后台高精批处理与报表导出。
- **动态 ROI 物体掩码分割与闭环跟踪（`roi_segmenter.py`）**：以用户矩形框作为 Box Prompt，结合**带掩码归一化互相关（NCC）+ 同掩码 HSV 直方图校验 + ORB/等比缩放全图重检 + 锚点防漂移在线更新 + MobileSAM 批量前景分割**，目标移动掩码紧随，目标离画/遮挡掩码立即清空且当帧计 `0`，目标回画自动找回（缺权重无缝回落 OpenCV GrabCut）。
- **按视频同名独立 ROI 管理**：标注结果按视频名自动独立保存于 `视频素材/ROI标记/<视频名>.json`，各视频互不覆盖；推理时仅需传入视频名即可自动匹配对应标注，未标注视频自动进入无 ROI 聚焦热点模式。
- **三模式自动切换与统一打分口径**：
  - **0 个 ROI（自动聚焦热点模式）**：定位全场最高能聚集区轮廓与加权质心十字准星（适用体育赛事导播 / 无标注探索）；
  - **1 个 ROI（单目标评估模式）**：实时计算 $Score_k$ 与整段均值 $Score_{class}$，另开独立折线窗（适用智慧课堂）；
  - **≥ 2 个 ROI（多目标排行模式）**：实时计算各目标均值 $Score_j'$ 与归一化份额 $Score_j$，另开多色折线窗 + 可滚动排行窗（适用文博展馆 / 商超货架）。
- **Web 跨端实时演示**：一键启动自签名 HTTPS + WebRTC 信令 + 二进制 `F1`/`F2` WebSocket 服务，手机浏览器扫码零 App 推流，电脑端按 `frame_id` 严格同帧双栏同步展示，依托单槽最新帧丢帧队列防止延迟积压，支持在线标框、实时掩码开关、无 ROI 热点与一键导出 CSV / PNG。
- **全路径无关与 GPU 强校验**：所有脚本均基于 `__file__` 相对路径动态定位根目录与权重，移动项目文件夹无需改代码；内置 `gpu_guard.py` 强制验证 CUDA/TensorRT 实际生效，杜绝静默回落 CPU。

---

## 原创工作与上游复用边界声明

为恪守学术与开源规范，本仓库明确界定**上游预训练模型复用部分**与**本团队自主工程研发部分**：

1. **上游开源模型与推理基座（未重新训练权重）**：
   - 人体/头部检测器 `DEIMv2-Wholebody34`、多人视线热力模型 `Gaze-LLE-DINOv3` 的 ONNX 预训练权重及其基础封装脚本 `demo_deimv2_onnx_wholebody34_with_edges.py` 均复用于开源仓库 [`PINTO0309/gazelle-dinov3`](https://github.com/PINTO0309/gazelle-dinov3) 与 [`PINTO0309/PINTO_model_zoo`](https://github.com/PINTO0309/PINTO_model_zoo/tree/main/472_DEIMv2-Wholebody34)；
   - 提示分割模型 `MobileSAM` 权重及推理接口复用于 [`ChaoningZhang/MobileSAM`](https://github.com/ChaoningZhang/MobileSAM) 与 [`ultralytics/ultralytics`](https://github.com/ultralytics/ultralytics)。
2. **本团队自主设计与实现的工程与应用层工作**：
   - 统一双档位三阶段流水线集成与 `gaze_batch = 4` 分批推理优化（规避 ONNX 在 $N \ge 5$ 时的耗时悬崖）；
   - 全端共用的动态 ROI 视觉跟踪 + `MobileSAM` 批量分割闭环引擎（`web跨端实时演示子项目/roi_segmenter.py`）；
   - 应用统计层量化打分引擎（`业务统计层/calculate.py`：严掩码计分、离画计 `0`、无人帧跳过、归一化多目标排名）与按视频独立 ROI 管理系统；
   - 多窗口同步渲染、无 ROI 峰区质心热点定位、多路同帧率独立 MP4 录制与时间戳归档引擎（`业务统计层/viz_windows.py`、`attention_run.py`、`showModel.py`、`run.py`、`gpu_guard.py`）；
   - 局域网跨端实时 Web 演示系统（`web跨端实时演示子项目/server.py`、`pipeline.py`、`gen_cert.py`、`web/`、`本地视频模拟手机.py`：自签名 HTTPS、WebRTC 手机扫码推流、二进制 `F1`/`F2` 帧协议、单槽最新帧丢帧队列与 `frame_id` 同帧双栏同步）。

---

## 系统架构与双档位模型配置

![系统总体分层架构图](./报告撰写文件夹/assets/fig03_system_architecture.png)

| 参数档位 | 默认入口 | 检测模型（DEIMv2-Wholebody34） | 视线模型（Gaze-LLE-DINOv3） | 分割模型 | GazeFollow AUC | RTX 4060 纯推理（4 人基准） |
|---|---|---|---|---|---:|---|
| **实时演示组合（S + M）** | `web跨端实时演示子项目/pipeline.py`<br>`业务统计层/showModel.py` | `deimv2_dinov3_s_wholebody34_1750query_n_batch_640x640.onnx` (40.5 MB) | `gazelle_dinov3_vit_tinyplus_1x3x640x640_1xNx4.onnx` (12.37M, 52.1 MB) | `mobile_sam.pt` (9.66M, 38.8 MB) | **0.9564** | ~95 ms / 帧 (~10.5 fps) |
| **离线高精组合（X + X）** | `业务统计层/attention_run.py` | `deimv2_dinov3_x_wholebody34_1750query_640x640.onnx` (206.4 MB) | `gazelle_dinov3_vits16plus_1x3x640x640_1xNx4.onnx` (31.43M, 128.3 MB) | `mobile_sam.pt` (9.66M, 38.8 MB) | **0.9604** | ~214 ms / 帧 (~4.7 fps) |

> 完整的需求分析与系统设计文档（含模型原理详解、公式推导与实测图表）请查阅 **[`报告撰写文件夹/项目报告.md`](./报告撰写文件夹/项目报告.md)**。

---

## 目录结构与子文档导航

```text
GazeFollow/
├── README.md                              ← 项目总览、快速开始与学术规范声明（本文件）
├── 报告撰写文件夹/                         ← 完整《需求分析与系统设计报告》及配图资源
│   ├── 项目报告.md                        需求文档 + 设计文档完整报告
│   └── assets/                            架构图、论文原理图、行业数据、Web 前端实拍与连续帧演进图（16 张）
├── 模型参数/                               ← 双档位权重目录（.onnx/.pt 已忽略，详见其内 README.md）
│   ├── 实时演示组合/                       DEIMv2-S + Gazelle-M + MobileSAM
│   ├── 离线高精组合/                       DEIMv2-X + Gazelle-X + MobileSAM
│   └── gazelle-dinov3/                    上游推理脚本（第三方仓库，按 .gitignore 独立管理）
├── 业务统计层/                             ← 离线高精推理、ROI 标定、量化打分与桌面实时 GUI
│   ├── attention_run.py                   离线高精批处理与统一 render_frame() 渲染接口
│   ├── showModel.py                       桌面多窗口实时 GUI（支持本机摄像头 --video 0）
│   ├── calculate.py                       AttentionScorer 打分引擎 & 按视频独立 ROI 路径解析
│   ├── run.py                             ROI 弹窗标定（--mark）与离线中文文本报表
│   ├── viz_windows.py                     2~4 窗口同步排版、无 ROI 热点定位、多路 MP4 录像与 Excel 导出
│   ├── gpu_guard.py                       ONNX Runtime GPU 后端强校验守卫
│   └── readme.md                          业务统计层完整操作手册与参数速查
├── web跨端实时演示子项目/                  ← 手机扫码无线摄像头 + 本地 GPU 跨端实时网页演示
│   ├── server.py / pipeline.py            HTTPS/WSS 一体化服务与单槽丢帧 CUDA 推理管线
│   ├── roi_segmenter.py                   动态目标跟踪 + MobileSAM 实时掩码分割模块（全端共用）
│   ├── gen_cert.py                        局域网 SAN 自签名 X.509 证书自动生成
│   ├── 本地视频模拟手机.py                 命令行模拟手机推流压测/排练工具
│   ├── web/                               前端交互界面（index.html / app.js / style.css）
│   ├── 启动演示.bat / 调试模式.bat         Windows 一键启动与本机 HTTP 调试脚本
│   └── README.md                          跨端演示详细配置、排障与协议说明
├── 视频素材/                               ← 测试素材与按视频独立存储的 ROI 标注库
│   ├── 视频源/                            测试视频（.mp4 已忽略，详见 视频素材/readme.md）
│   ├── ROI标记/                           各视频专属 <视频名>.json（已内置示例标注）
│   └── readme.md                          视频素材清单与同名 ROI 自动存取说明
└── 汇报文档/                               ← 配套项目汇报稿与底层公式溯源详稿
```

子目录说明导航：
- 完整需求与设计报告：[`报告撰写文件夹/项目报告.md`](./报告撰写文件夹/项目报告.md)
- 离线推理、ROI 标注与打分公式：[`业务统计层/readme.md`](./业务统计层/readme.md)
- 模型权重下载与组合说明：[`模型参数/README.md`](./模型参数/README.md)
- Web 跨端实时演示手册：[`web跨端实时演示子项目/README.md`](./web跨端实时演示子项目/README.md)
- 视频素材与独立 ROI 说明：[`视频素材/readme.md`](./视频素材/readme.md)

---

## 环境配置与权重获取

### 1. 硬件与基础依赖
- **推荐硬件**：Windows 10/11 + NVIDIA GPU（CUDA 12.x + cuDNN 9.x，≥ 8 GB 显存，如 RTX 4060 Laptop）；无独显机器可显式传 `--ep cpu` 运行功能测试。
- **核心 Python 依赖（Python 3.10+）**：
  ```powershell
  pip install onnxruntime-gpu opencv-python numpy pillow openpyxl
  pip install torch torchvision ultralytics              # 启用 MobileSAM GPU 掩码分割（缺此项将自动回落 GrabCut）
  pip install -r web跨端实时演示子项目\requirements.txt  # Web 跨端演示依赖（websockets / qrcode / cryptography / pillow）
  ```
  > 请勿同时安装 CPU 版 `onnxruntime` 与 `onnxruntime-gpu`；若冲突请先 `pip uninstall -y onnxruntime` 再装 `onnxruntime-gpu`。

### 2. 获取上游代码与预训练权重（大文件已从 Git 忽略）
1. 克隆上游推理脚本仓库到 `模型参数/gazelle-dinov3/`：
   ```powershell
   git clone https://github.com/PINTO0309/gazelle-dinov3.git 模型参数\gazelle-dinov3
   ```
2. 按 [`模型参数/README.md`](./模型参数/README.md) 从以下官方地址下载对应权重并放入 `模型参数\实时演示组合\` 与 `模型参数\离线高精组合\`：
   - **Gaze-LLE-DINOv3 权重 Releases**：https://github.com/PINTO0309/gazelle-dinov3/releases/tag/weights
   - **DEIMv2-Wholebody34 权重**：https://github.com/PINTO0309/PINTO_model_zoo/tree/main/472_DEIMv2-Wholebody34
   - **MobileSAM 权重（`mobile_sam.pt`）**：首次运行 `ultralytics.SAM` 时自动下载，或手动下载自 https://github.com/ChaoningZhang/MobileSAM

---

## 快速开始（PowerShell）

### 路线 A：离线高精批处理（`离线高精组合` X + X + MobileSAM）

```powershell
# 1. 进入业务统计层（项目路径无关，按实际存放目录进入即可）
cd 业务统计层

# 2. （可选）弹窗标注 ROI：按视频名自动保存至 视频素材\ROI标记\<视频名>.json，各视频互不覆盖
#    交互操作：鼠标左键拖框 → Enter/Space 确认 → 回终端输中文名 → 全部标完在图片窗口按 Esc 结束
python run.py --mark --clear --video "课堂素材_3.mp4"

# 3. 执行离线高精推理（自动读取同名 ROI；未标过视频自动进入无 ROI 聚焦热点模式）
python attention_run.py --video "课堂素材_3.mp4" --video-mode mix
python attention_run.py --video "博物馆监控素材_3.mp4" --video-mode mix

# 其他常用指令：
python attention_run.py --video "NBA素材_3.mp4" --no-roi --video-mode overlay   # 强制无 ROI 聚焦热点模式
python attention_run.py --video "课堂素材_1.mp4" --video-mode mix --no-show      # 后台静默批处理（仍录全部 MP4 + 报表）
python attention_run.py --video "课堂素材_3.mp4" --video-mode mix --max-frames 150
```

> 每次运行产物自动归档至 `结果输出文件夹\YYYYMMDD_HHMMSS\`（含 `original.mp4`、`video_<模式>.mp4`、`live_curve.mp4`、`attention_ranking.mp4`、`得分.xlsx`、`得分曲线.png` / `hotspots.csv`、`gaze_log.csv`、`heatmaps.npy` 及累积热力图 PNG）。

### 路线 B：桌面多窗口实时 GUI（`实时演示组合` S + M + MobileSAM）

```powershell
cd 业务统计层
python showModel.py --video "课堂素材_3.mp4" --right-mode mix
python showModel.py --video "博物馆监控素材_1.mp4" --mark --clear   # 启动前先标定专属 ROI
python showModel.py --video 0 --mark                                # 接本机摄像头实时演示
```

### 路线 C：Web 跨端实时演示（手机扫码 + 电脑 CUDA 推理）

1. 双击 `web跨端实时演示子项目\启动演示.bat`（或在目录内运行 `python server.py`）；
2. 电脑浏览器打开页面后放行一次自签名证书；手机连同一 WiFi（或手机开热点给电脑连），用系统相机扫描页面右下角二维码即可无线推流；
3. 无手机排练可直接切换网页右侧 **「画面源 → 本地视频测试」**，或运行 `python 本地视频模拟手机.py --video "课堂素材_3.mp4" --roi "课堂素材_3.json"`。

---

## 实测性能与实验结果

在单卡 **NVIDIA GeForce RTX 4060 Laptop GPU（8 GB）** 上完成多场景验证与 Web 跨端压测：

- **四大应用场景实测**：
  - **文博展馆（15 件展品，252 帧）**：15 件展品全程无一丢失，`画作 5`（20.4%）、`画作 11`（15.9%）、`画作 1`（13.8%）位居前三；
  - **智慧课堂（动态移动教师，572 帧，均 15.0 人）**：572/572 帧稳定贴合动态教师轮廓，`Score_class = 0.2436`（峰值 `0.3979`，低谷 `0.1778`）；
  - **商超货架（梨子 vs 苹果，172 帧，均 9.4 人）**：梨子 `51.8%` vs 苹果 `48.2%`，顾客遮挡期间掩码自动清空计 `0`、遮挡结束自动恢复；
  - **体育赛事（NBA 观众席，109 帧，均 207.9 人/帧）**：累计 22,657 条个人视线记录，无 ROI 自动精准锁定持球与篮筐焦点。
- **Web 跨端实时推流实测（10 秒 30fps 模拟手机推流，`课堂素材_3.mp4` 均 15 人 + MobileSAM 掩码）**：
  - 300 帧输入经单槽丢帧队列处理返回 38 帧（稳定 **3.80 fps**），GPU 纯推理平均 **258.5 ms**，端到端延迟平均 **278.9 ms**，无延迟积压；
  - 实测 `gaze_batch = 4` 为工程黄金值（平均 257.3 ms），而 `gaze_batch = 16 / 32` 耗时将分别暴涨至 `2,234 ms / 8,310 ms`。

![智慧课堂动态掩码横排连续帧](./报告撰写文件夹/assets/fig14_filmstrip_classroom_tracking.png)
![NBA赛事200人热点追踪横排连续帧](./报告撰写文件夹/assets/fig16_filmstrip_nba_hotspot.png)

---

## 开源仓库与模型依赖声明

本项目高度尊重开源社区贡献，完整声明所有直接与间接使用的开源仓库、预训练模型及数据集如下：

### 1. 直接调用与间接依赖的开源模型仓库

| 仓库名称 | 作者 / 机构 | 开源协议 | 在本项目中的用途 | 仓库地址 |
|---|---|---|---|---|
| **gazelle-dinov3** | Katsuya Hyodo (`PINTO0309`) | MIT | 提供 `Gaze-LLE-DINOv3` ONNX 权重（M / X / Pico 蒸馏档）及上游推理封装脚本 `demo_deimv2_onnx_wholebody34_with_edges.py` | https://github.com/PINTO0309/gazelle-dinov3 |
| **PINTO_model_zoo (`472_DEIMv2-Wholebody34`)** | Katsuya Hyodo (`PINTO0309`) | MIT（权重与子模型遵循各自上游协议） | 提供 34 类人体部位检测器 `DEIMv2-Wholebody34`（S / X 档）ONNX 权重 | https://github.com/PINTO0309/PINTO_model_zoo/tree/main/472_DEIMv2-Wholebody34 |
| **Gaze-LLE (`gazelle`)** | Fiona Ryan et al. (Georgia Tech) | MIT | 视线目标估计单编码器 + 头提示架构原版论文与官方实现 | https://github.com/fkryan/gazelle |
| **DINOv3** | Meta AI Research | DINOv3 License | 检测模型与视线估计模型共享的自监督 ViT 视觉骨干 | https://github.com/facebookresearch/dinov3 |
| **DEIMv2** | Intellindust AI Lab | Apache-2.0 | 实时端到端目标检测架构（结合 D-FINE 与 DINOv3） | https://github.com/Intellindust-AI-Lab/DEIMv2 |
| **MobileSAM** | Chaoning Zhang et al. | Apache-2.0 | 轻量化 TinyViT 提示分割模型（`mobile_sam.pt`），用于动态 ROI 物体掩码提取 | https://github.com/ChaoningZhang/MobileSAM |
| **Segment Anything (SAM)** | Meta AI Research | Apache-2.0 | MobileSAM 蒸馏来源基座与 Prompt/Mask Decoder 架构 | https://github.com/facebookresearch/segment-anything |
| **Ultralytics** | Ultralytics Inc. | AGPL-3.0 / Enterprise | 提供 `ultralytics.SAM` Python 推理接口调用 `mobile_sam.pt` | https://github.com/ultralytics/ultralytics |

### 2. 底层预训练权重涉及的数据集溯源

| 数据集 | 说明 | 对应上游模型 |
|---|---|---|
| **GazeFollow** | Recasens 等（NeurIPS 2015），130,339 人 / 122,143 张自然场景图 | `Gaze-LLE-DINOv3` |
| **VideoAttentionTarget** | Chong 等（CVPR 2020），1,331 段视频 / 164k 标注（上游 `_inout` 变体使用，本项目未启用） | `Gaze-LLE` 上游变体 |
| **Wholebody34 自标集** | PINTO0309 基于 COCO-Hand / CD-COCO 全量重标 1,034,735 个人体部位框 | `DEIMv2-Wholebody34` |
| **LVD-1689M** | Meta AI 精选的 16.89 亿张自监督网络图像 | `DINOv3` |
| **SA-1B** | Meta AI 1,100 万图像 / 10 亿+ 掩码（MobileSAM 仅用其中 0.1% 蒸馏） | `SAM` / `MobileSAM` |

### 3. 核心开源基础库

`ONNX Runtime (onnxruntime-gpu)` · `PyTorch` · `OpenCV (cv2)` · `NumPy` · `Pillow` · `openpyxl` · `websockets` · `cryptography` · `qrcode` · `Matplotlib`（用于报告可视化图表生成）。

---

## 学术参考文献与 BibTeX 引用

若您在学术报告、论文或课程设计中参考了本系统及其底层模型链，请务必规范引用相关原始学术论文与开源权重作者：

```bibtex
@inproceedings{ryan2025gazelle,
  title     = {Gaze-LLE: Gaze Target Estimation via Large-Scale Learned Encoders},
  author    = {Ryan, Fiona and Bati, Ajay and Lee, Sangmin and Bolya, Daniel and Hoffman, Judy and Rehg, James M.},
  booktitle = {Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)},
  year      = {2025},
  note      = {Highlight, arXiv:2412.09586}
}

@software{hyodo2025gazelle_dinov3,
  author    = {Hyodo, Katsuya},
  title     = {gazelle-dinov3: Gaze-LLE-DINOv3},
  year      = {2025},
  publisher = {Zenodo},
  version   = {v1.0.0},
  doi       = {10.5281/zenodo.17413165},
  url       = {https://github.com/PINTO0309/gazelle-dinov3}
}

@article{simeoni2025dinov3,
  title     = {DINOv3},
  author    = {Sim{\'e}oni, Oriane and others},
  journal   = {arXiv preprint arXiv:2508.10104},
  year      = {2025}
}

@article{huang2025deimv2,
  title     = {Real-Time Object Detection Meets DINOv3},
  author    = {Huang, Shihua and Hou, Yongjie and Liu, Longfei and Yu, Xuanlong and Shen, Xi},
  journal   = {arXiv preprint arXiv:2509.20787},
  year      = {2025}
}

@software{hyodo2025deimv2_wholebody34,
  author    = {Hyodo, Katsuya},
  title     = {DEIMv2-Wholebody34 (PINTO\_model\_zoo \#472)},
  year      = {2025},
  publisher = {Zenodo},
  doi       = {10.5281/zenodo.10229410},
  url       = {https://github.com/PINTO0309/PINTO_model_zoo/tree/main/472_DEIMv2-Wholebody34}
}

@article{zhang2023mobilesam,
  title     = {Faster Segment Anything: Towards Lightweight SAM for Mobile Applications},
  author    = {Zhang, Chaoning and Han, Dongshen and Qiao, Yu and Kim, Jung Uk and Bae, Sung-Ho and Lee, Seungkyu and Hong, Choong Seon},
  journal   = {arXiv preprint arXiv:2306.14289},
  year      = {2023}
}

@inproceedings{kirillov2023sam,
  title     = {Segment Anything},
  author    = {Kirillov, Alexander and Mintun, Eric and Ravi, Nikhila and Mao, Hanzi and Rolland, Chloe and Gustafson, Laura and Xiao, Tete and Whitehead, Spencer and Berg, Alexander C. and Lo, Wan-Yen and Doll{\'a}r, Piotr and Girshick, Ross},
  booktitle = {Proceedings of the IEEE/CVF International Conference on Computer Vision (ICCV)},
  year      = {2023}
}

@inproceedings{dosovitskiy2021vit,
  title     = {An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale},
  author    = {Dosovitskiy, Alexey and Beyer, Lucas and Kolesnikov, Alexander and others},
  booktitle = {International Conference on Learning Representations (ICLR)},
  year      = {2021}
}

@inproceedings{recasens2015gazefollow,
  title     = {Where are they looking?},
  author    = {Recasens, Adri{\`a} and Khosla, Aditya and Vondrick, Carl and Torralba, Antonio},
  booktitle = {Advances in Neural Information Processing Systems (NeurIPS)},
  year      = {2015}
}
```

---

## 隐私安全与合规声明

本项目严格遵循《中华人民共和国个人信息保护法》、《未成年人网络保护条例》以及国家网信办、公安部第 19 号令《人脸识别技术应用安全管理办法》（2025 年 6 月 1 日施行），并参考欧盟 AI Act 关于教育与工作场所禁用情绪识别的伦理规范，在架构设计层面坚守**“三不一只”底线**：

1. **不做人脸身份识别**：仅利用匿名头部坐标框与会话内临时 `track_id`，不提取人脸特征向量，不关联任何个人身份信息；
2. **不建立个人画像档案**：不针对个体学生、观众或顾客做个人排名或长期跟踪留档；
3. **不做情绪/微表情识别**：不基于面部表情对个体做主观情绪评判；
4. **只做本地离线匿名群体统计**：全流程在本地设备/局域网 GPU 运行，原始视频不上传第三方云端。

> **免责声明**：本系统仅供教学研究、技术展示与合法授权场景下的匿名群体注意力分析使用；任何机构在实际物理场所部署前，应依法履行告知提示与场所合规审查义务。

---

## 许可证与第三方协议说明

- 本项目自研业务统计层、可视化与 Web 跨端演示代码仅供学术交流与学习参考使用。
- 本项目依赖的各上游模型、权重与第三方库分别受其各自原始开源许可协议约束（包括但不限于 `MIT`、`Apache-2.0`、`DINOv3 License` 及 `Ultralytics AGPL-3.0`）；如需进行商业化或二次分发，请务必完整核查并遵守各上游仓库的许可证要求。
