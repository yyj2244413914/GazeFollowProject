# 业务统计层

业务统计层覆盖于底层模型层之上，主要功能是在gazelle-dinov3模型的基础上，实现对于课堂注意力评估、展馆艺术品注意力排行等多种场景的统计以及以GUI界面的形式展示出来。在业务统计层，我们的框架如下：

1. 运行脚本`run.py --mark`，框选（标记）需要统计注意力的目标。如果只框选一个物体，默认为课堂注意力评估；如果框选多个物体，则为展馆艺术品注意力统计。标错了可用`python run.py --mark --clear`先清空`roi.json`再重新标记（不加`--clear`时是在已有框基础上追加）。标记结果保存在同目录`roi.json`，坐标为归一化坐标。

2. 调用 `attention_run.py`（默认使用 `模型参数\离线高精组合\`）或 `showModel.py`（默认使用 `模型参数\实时演示组合\`），支持 `overlay`、`gaze`、`mix`（以及 `heatmap`）视图模式。每次运行自动在 `结果输出文件夹\` 下新建以**日期+时间**命名的专属文件夹（`YYYYMMDD_HHMMSS\`），将**所有活动窗口分别录制为独立 `.mp4`**（`original.mp4`、`video_<模式>.mp4`、≥1 ROI 时的 `live_curve.mp4`、≥2 ROI 时的 `attention_ranking.mp4`），并归档 `gaze_log.csv`、`heatmaps.npy`、累积热力图，以及（有 ROI 时的）`得分.xlsx`、`得分曲线.png` 或（无 ROI 时的）`hotspots.csv`。

   运行前自动按 ROI 数量切换多窗口同步展示（原视频窗口与推理结果窗口分离且严格同帧同步）：
   - **未标 ROI（0 个）**：自动定位当前画面注意力最集中的点与核心区域并在推理画面标出（开 2 个同步窗口：原视频 + 推理结果）；
   - **标了 1 个 ROI**：用 `MobileSAM` 对目标做动态跟踪与掩码分割（掩码叠加在推理窗口，原视频不画固定矩形框），并另开第 3 个独立窗口实时绘制单条得分折线；
   - **标了多个 ROI**：对各目标做动态跟踪与掩码分割，另开第 3 个独立窗口实时绘制多条彩色折线，并再开第 4 个独立窗口渲染累计注意力排行榜（不再把排行榜嵌在视频顶栏）。

3. 第3步与第2步是同步的，针对每帧产生的全员注意力热力图，**统一口径：① 默认采用视觉跟踪 + MobileSAM 提取物体实时掩码作为目标像素集合 $T_k / T_{j,k} = \{(x,y)\mid(x,y)\in Mask_{j,k}\}$（物体离开画面时 $T_{j,k}=\varnothing$ 得分记 0；加 `--no-seg` 时退回静态矩形框 $Box_j$）；② 仅对画面内检测到人（人数 > 0、热力总和 > 0）的有效帧计分，无人帧跳过且不计入总帧数 $N$ / $|Period|$。** 我们分以下两种情况考虑：

    （1） 对于课堂注意力评估场景（1 个 ROI），记第 $k$ 帧目标物体掩码像素集合为 $T_k$，全局像素集合为 $G$，像素 $i$ 在第 $k$ 帧的热力值为 $pixel_k(i)$，我们有 $t_k$ 时刻的实时注意力评分为：$$Score_{k}=\frac{\sum_{i\in T_k}pixel_{k}(i)}{\sum_{i\in G}pixel_{k}(i)}$$
    
    假设有效视频帧数总共为 $N$，当一堂课结束，输出得到这节课的教学质量评分为：$$Score_{class}=\frac{1}{N}\sum^{N}_{k=1 }Score_k$$

    （2）对于展馆艺术品关注度实时统计场景（多个 ROI），记第 $k$ 帧第 $j$ 个目标的物体掩码像素集合为 $T_{j,k}$，那么每个艺术品的实时关注度得分公式为：$$Score_{j,k}=\frac{\sum_{i\in T_{j,k}}pixel_k(i)}{\sum_{i\in G}pixel_k(i)}$$当某一时间段结束，记该时间段内有效帧集合为 $Period$，艺术品 $j$ 的平均得分与归一化排名得分公式为：
    $$Score_j^{'}=\frac{1}{||Period||}\sum_{k\in Period} Score_{j,k}$$
    
    最终应对各个艺术品的得分做归一化，所以有：
    $$Score_j=\frac{Score^{'}_j}{\sum_{j\in Boxes} Score_j^{'}}$$
    第3步的脚本为`calculate.py`。它既可作为独立脚本读`heatmaps.npy`离线算一遍，也以类`AttentionScorer`的形式被`showModel.py`逐帧调用——第3步与第2步的同步就是靠这个实现的：每产出一帧热力图就立刻算一次分数，不需要等视频跑完。

    离线用法（两种调用方式）：
    ```powershell
    cd E:\GazeFollow\业务统计层
    python calculate.py                                  # 默认读 结果输出文件夹\heatmaps.npy + 同目录 roi.json
    python calculate.py --data-dir "路径" --roi "roi.json" --fps 30 --segments 10
    ```
    参数：`--data-dir`去哪找`heatmaps.npy`；`--roi`用哪份ROI；`--fps`只用于把帧数换算成秒（时间标签与分段）；`--segments`课堂趋势条拆几段。输出**只有控制台**（课堂→`Score_class`+实时评分范围+分段趋势条；展馆→`名次/艺术品/归一化得分/平均得分/实时得分`），不写文件；需要落盘的表格和曲线图走第4步`showModel.py`（输出`得分.xlsx`与`得分曲线.png`）。

    作为模块调用：
    ```python
    from calculate import AttentionScorer, load_rois
    scorer = AttentionScorer(load_rois())   # 按框的数量自动判定课堂/展馆
    scores = scorer.update(heatmap)         # heatmap: HxW 浮点数组 -> {名称: Score_k}
    scorer.class_score()                    # Score_class
    scorer.average(name)                    # Score'_j
    scorer.ranking()                        # [(名称, 归一化得分), ...] 降序
    ```

4. 第4步为多窗口同步实时可视化（`showModel.py` 与 `attention_run.py` 共用 `viz_windows.py` 引擎）：
   - **独立同步窗口**：原视频（`Original Video`，干净无静态矩形框）与推理结果（`Inference [mode]`，叠加热点或动态物体分割掩码）分为两个独立窗口同帧同步刷新；
   - **未标 ROI（0 个）**：不弹窗强制标框（想现场标框可传 `--mark`），自动定位并圈出当前画面注意力最集中的点与核心区，并导出 `hotspots.csv`；
   - **1 个 ROI**：另开独立窗口 `Live Score Curve` 实时绘制单目标得分折线与金色均值线；
   - **多个 ROI**：另开独立窗口 `Live Score Curve` 绘制多条不同颜色折线，再开独立窗口 `Attention Ranking` 渲染累计注意力排行榜（支持鼠标滚轮与 ↑↓/W/S 翻页，不再占视频窗口顶栏）；
   - **时间戳归档**：每次运行自动在 `结果输出文件夹\` 下新建 `YYYYMMDD_HHMMSS\` 目录，将所有活动窗口均以独立 mp4 归档（`original.mp4`、`video_<模式>.mp4`、`live_curve.mp4`、`attention_ranking.mp4`），同时保存 `得分.xlsx`、`得分曲线.png` 等全部产出，中途 Ctrl+C 也会保存已产生数据。