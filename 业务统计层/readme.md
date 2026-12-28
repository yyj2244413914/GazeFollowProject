# 业务统计层

业务统计层覆盖于底层模型层之上，基于 `DEIMv2 + Gaze-LLE-DINOv3 + MobileSAM` 架构，实现**ROI 标注、离线高精批处理、桌面多窗口实时 GUI、课堂注意力评估、展馆艺术品注意力排行与无 ROI 自动热点定位**。

> **路径说明**：本目录下所有脚本均通过 `__file__` 动态定位项目根目录、`模型参数\`、`结果输出文件夹\` 及默认 `sample.mp4`。即使移动整个项目路径，也无需改动代码；下文 PowerShell 示例以 `E:\GazeFollow` 为例，若项目在其他位置只需替换 `cd` 路径即可。

---

## 一、标准离线推理流程（PowerShell）

### 第 1 步：进入 `业务统计层` 目录

```powershell
cd E:\GazeFollow\业务统计层
```

### 第 2 步：标注 ROI（按视频独立保存，互不覆盖）

运行 `run.py --mark` 对视频首帧弹窗拖框，标注结果按视频同名以归一化坐标自动保存到 **`视频素材\ROI标记\<视频名>.json`**（例如 `课堂素材_3.mp4` → `视频素材\ROI标记\课堂素材_3.json`）。**每个视频独立存一份，切换视频跑推理不会覆盖已有标注，也不用重复标！**

```powershell
# 标定指定视频（--video 只写文件名会自动到 视频素材\视频源\ 查找，也可写完整相对路径）
python run.py --mark --clear --video "课堂素材_3.mp4"
python run.py --mark --clear --video "..\视频素材\视频源\课堂素材_1.mp4"

# 不加 --clear 时，在该视频已有 ROI 基础上继续追加新框
python run.py --mark --video "博物馆监控素材_1.mp4"

# 不传 --video 时默认标定根目录 sample.mp4（存到 视频素材\ROI标记\sample.json）
python run.py --mark --clear
```

**弹窗交互操作步骤**：
1. 弹出视频首帧画面后，用**鼠标左键拖动框选**一个目标物体/区域；
2. 按 **`Enter`（回车）** 或 **`Space`（空格）** 确认当前框（若框歪了，在按回车前重新拖一次即可覆盖）；
3. 切回 PowerShell 终端，输入该目标的中文或英文名称（如 `黑板`、`老师`、`画作1`）并按回车，脚本会立刻写入该视频的专属 `.json`；
4. 若需继续标注下一个目标，直接在新弹出的画面中继续拖框；
5. 全部标完后，把焦点切回图像窗口按 **`Esc`** 结束，随后会弹出带中文标签的 ROI 预览图，按任意键关闭。

**ROI 数量自动决定场景与窗口数**：

| 对应 `<视频名>.json` 中的框数量 | 自动判定场景 | 同步窗口数量 | 额外产出 |
|---|---|---|---|
| **0 个**（该视频未标过，或传 `--no-roi`） | 无 ROI 自动聚焦热点模式 | **2 个**：原视频 + 推理结果（十字准星 + 核心聚焦区轮廓） | `hotspots.csv` |
| **1 个** | 课堂注意力评估（`classroom`） | **3 个**：原视频 + 推理结果（物体掩码）+ 实时得分折线 | `得分.xlsx`、`得分曲线.png`、`live_curve.mp4` |
| **≥ 2 个** | 展馆艺术品关注度排行（`museum`） | **4 个**：原视频 + 推理结果（物体掩码）+ 多色折线 + 累计注意力排行 | `得分.xlsx`、`得分曲线.png`、`live_curve.mp4`、`attention_ranking.mp4` |

> 注意：未标注过的视频（`视频素材\ROI标记\` 下没有同名 `.json`）直接运行推理会自动进入**无 ROI 自动聚焦热点模式**，不会误套用其他视频的框；已标过的视频若想临时忽略 ROI，只需加 `--no-roi`。

---

### 第 3 步：运行离线高精推理（`attention_run.py`）

`attention_run.py` 默认调用 `模型参数\离线高精组合\`（`DEIMv2-X + Gazelle-X + MobileSAM`），追求最高检测与视线精度。

#### 渲染视图模式（`--video-mode`）选择指南

| 模式 | 画面包含内容 | 适用场景 |
|---|---|---|
| `mix`（**最推荐**） | 原视频 + 注意力热力图 + 人体/头姿标注 + 视线红点与连线 + ROI 掩码/热点 | 综合演示样片、直观看到“谁在看哪 + 群体热区” |
| `overlay`（脚本默认） | 原视频 + 注意力热力图 + 人体/头姿标注 + ROI 掩码/热点（不画视线连线） | 人数较多时画面更清爽，突出群体热力分布 |
| `gaze` | 原视频 + 人体/头姿标注 + 视线红点与连线 + ROI 掩码/热点（不叠热力图） | 逐人核验视线落点与朝向准确性 |
| `heatmap` | 纯 JET 彩色热力图（不含原视频与人体标注） | 导出纯热力分布素材 |

#### 常用 PowerShell 指令示例

```powershell
# 1) 指定视频跑离线高精推理（自动去 视频素材\视频源\ 找视频，并自动加载 视频素材\ROI标记\<视频名>.json）
python attention_run.py --video "课堂素材_3.mp4" --video-mode mix
python attention_run.py --video "博物馆监控素材_3.mp4" --video-mode mix

# 2) 默认 sample.mp4（自动加载 视频素材\ROI标记\sample.json）
python attention_run.py --video-mode mix

# 3) 强制无 ROI 模式：自动定位画面注意力最集中点与核心聚焦区
python attention_run.py --video "NBA素材_1.mp4" --no-roi --video-mode overlay

# 4) 长视频后台静默批处理（不弹预览窗口，仍完整录制所有活动窗口 MP4 并导出报表）
python attention_run.py --video "博物馆监控素材_5.mp4" --video-mode mix --no-show

# 5) 快速抽样验证（只跑前 150 帧，检查 ROI 掩码跟踪与画面效果）
python attention_run.py --video "课堂素材_3.mp4" --video-mode mix --max-frames 150

# 6) 附加骨架连线、头部距离估算，或仅使用当前帧热力图（不累积衰减）
python attention_run.py --video "课堂素材_3.mp4" --video-mode mix --bones --head-dist --heat-source frame

# 7) 关闭 MobileSAM 物体分割掩码，改按静态矩形框计分（适合完全静止的固定展板且想提速）
python attention_run.py --video "博物馆监控素材_3.mp4" --video-mode mix --no-seg
```

#### `attention_run.py` 常用参数速查

| 参数 | 默认值 | 说明 |
|---|---|---|
| `--video` | 根目录 `sample.mp4` | 输入视频路径或仅文件名（仅文件名自动去 `视频素材\视频源\` 查找） |
| `--video-mode` | `overlay` | 渲染模式：`mix` / `overlay` / `gaze` / `heatmap` |
| `--roi` | 自动按视频名匹配 | 手动指定某份 ROI json（留空自动读 `视频素材\ROI标记\<视频名>.json`） |
| `--no-roi` | 关闭 | 强制忽略对应 ROI 文件，进入无 ROI 自动热点定位模式 |
| `--no-seg` | 关闭 | 关闭 MobileSAM 动态掩码分割，退回静态矩形框计分 |
| `--no-show` | 关闭 | 不弹多窗口预览（后台批处理推荐，仍正常录制全部窗口 MP4） |
| `--no-video` | 关闭 | 不写 `.mp4` 视频文件（只出数据与图片报表） |
| `--max-frames` | `0`（全部帧） | 仅处理前 N 帧（用于快速测试） |
| `--heat-source` | `accum` | `accum` = 指数平滑累积热力图（更稳定）；`frame` = 仅当前帧瞬时热力图 |
| `--decay` | `0.95` | 累积热力图记忆系数，越接近 1 越平滑 |
| `--bones` / `--head-dist` | 关闭 | 是否额外绘制人体骨架连线 / 估算头部距离（米） |
| `--no-annot` | 关闭 | 不画人体 34 类部位框与属性文字，只保留热力图/视线 |
| `--ep` | `cuda` | 推理后端：`cuda`（默认）/ `tensorrt` / `cpu` |
| `--gaze-batch` | `4` | 视线模型单批人头数上限（**勿调大**，`≥5` 时单帧会慢约 30 倍） |
| `--out-root` | `结果输出文件夹\` | 输出根目录，每次运行自动新建 `YYYYMMDD_HHMMSS\` 专属归档子目录 |

#### 每次运行归档产物（`结果输出文件夹\YYYYMMDD_HHMMSS\`）

- `original.mp4`：干净原视频同步录像；
- `video_<模式>.mp4`：推理结果同步录像；
- `live_curve.mp4`（≥1 ROI 时）：实时得分折线同步录像；
- `attention_ranking.mp4`（≥2 ROI 时）：累计注意力排行榜同步录像；
- `得分.xlsx`、`得分曲线.png`（有 ROI 时）或 `hotspots.csv`（无 ROI 时）；
- `gaze_log.csv`（每人每帧视线落点明细）、`heatmaps.npy`（每帧 64×64 全员热力图）；
- `final_attention_heatmap.png`、`final_attention_heatmap_overlay.png`（整段视频最终累积热力图）。

---

## 二、注意力打分公式与离线复算（`calculate.py` / `run.py`）

推理过程中与每一帧同步完成打分（无需等视频跑完）。**统一口径：① 默认采用视觉跟踪 + MobileSAM 提取物体实时掩码作为目标像素集合 $T_k / T_{j,k} = \{(x,y)\mid(x,y)\in Mask_{j,k}\}$（物体离开画面时 $T_{j,k}=\varnothing$ 得分记 0；加 `--no-seg` 时退回静态矩形框 $Box_j$）；② 仅对画面内检测到人（人数 > 0、热力总和 > 0）的有效帧计分，无人帧跳过且不计入总帧数 $N$ / $|Period|$。**

1. **课堂注意力评估场景（1 个 ROI）**：记第 $k$ 帧目标物体掩码像素集合为 $T_k$，全局像素集合为 $G$，像素 $i$ 在第 $k$ 帧的热力值为 $pixel_k(i)$，$t_k$ 时刻的实时注意力评分为：

$$Score_{k}=\frac{\sum_{i\in T_k}pixel_{k}(i)}{\sum_{i\in G}pixel_{k}(i)}$$

   有效视频帧数总共为 $N$，整堂课的教学质量评分为：

$$Score_{class}=\frac{1}{N}\sum^{N}_{k=1}Score_k$$

2. **展馆艺术品关注度实时统计场景（≥2 个 ROI）**：记第 $k$ 帧第 $j$ 个目标的物体掩码像素集合为 $T_{j,k}$，实时关注度得分为：

$$Score_{j,k}=\frac{\sum_{i\in T_{j,k}}pixel_k(i)}{\sum_{i\in G}pixel_k(i)}$$

   时间段内有效帧集合为 $Period$，艺术品 $j$ 的平均得分与归一化排名得分为：

$$Score_j^{'}=\frac{1}{|Period|}\sum_{k\in Period} Score_{j,k}, \qquad Score_j=\frac{Score^{'}_j}{\sum_{j\in Boxes} Score_j^{'}}$$

### 独立离线复算与文本报表

推理完成后，脚本会自动在 `结果输出文件夹\` 中查找最新的时间戳子目录，无需手动复制路径：

```powershell
cd E:\GazeFollow\业务统计层

# 基于最新 heatmaps.npy 在控制台复算分数与分段趋势（静态框口径）
python calculate.py --video "课堂素材_3.mp4"
python calculate.py --data-dir "..\结果输出文件夹\20261226_120000" --roi "博物馆监控素材_3.json" --fps 30 --segments 10

# 基于最新 gaze_log.csv + heatmaps.npy 生成完整中文文本报表（同时保存 report.txt）
python run.py --video "课堂素材_3.mp4"
python run.py --video "博物馆监控素材_3.mp4" --fps 30 --top 15
```

作为 Python 模块调用：

```python
from calculate import AttentionScorer, load_rois
scorer = AttentionScorer(load_rois())   # 按框的数量自动判定课堂/展馆
scores = scorer.update(heatmap)         # heatmap: HxW 浮点数组 -> {名称: Score_k}
scorer.class_score()                    # Score_class
scorer.average(name)                    # Score'_j
scorer.ranking()                        # [(名称, 归一化得分), ...] 降序
```

---

## 三、桌面多窗口实时 GUI（`showModel.py`）

与 `attention_run.py` 共用同一套 `viz_windows.py` 多窗口同步与多路录像引擎，区别在于：
- `attention_run.py` 默认用 **`模型参数\离线高精组合\`（DEIMv2-X + Gazelle-X）**，还会额外落盘 `gaze_log.csv`、`heatmaps.npy` 与累积热力图 PNG，适合**离线精算与出样片**；
- `showModel.py` 默认用 **`模型参数\实时演示组合\`（DEIMv2-S + Gazelle-M）**，速度更快，默认开启骨架与头部距离，支持直接接本机摄像头（`--video 0`）与启动前现场标框（`--mark`），适合**桌面实时演示**。

```powershell
cd E:\GazeFollow\业务统计层

python showModel.py                                   # 默认 sample.mp4 + mix 模式
python showModel.py --video "课堂素材_3.mp4"           # 自动加载 视频素材\ROI标记\课堂素材_3.json
python showModel.py --video "课堂素材_1.mp4" --mark --clear  # 先清空重标该视频 ROI 再实时播放
python showModel.py --video 0 --mark                  # 接本机摄像头实时演示（存为 camera_0.json）
python showModel.py --right-mode overlay --no-roi     # 无 ROI 聚焦热点模式
```

交互快捷键：
- 任意主视频窗口按 **`q`** 或 **`Esc`** 正常退出（中途 `Ctrl+C` 也会自动保存已产生的录像、`得分.xlsx` 与 `得分曲线.png`）；
- ≥2 ROI 时，`Attention Ranking` 独立排行榜窗口支持**鼠标滚轮**或 **`↑` / `↓` / `W` / `S`** 上下翻页。
