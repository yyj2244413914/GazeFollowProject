# 视频素材目录说明

本目录拆分为两个子目录，实现**视频源与 ROI 标注按同名自动一一对应、各视频独立存储互不覆盖**：

```
视频素材\
├── 视频源\           ← 存放所有测试视频素材（.mp4）
└── ROI标记\          ← 存放各视频专属的 ROI 标注文件（<视频名>.json）
```

## 一、`视频源\` 当前内置素材清单

- **课堂场景**：`课堂素材_1.mp4`、`课堂素材_2.mp4`、`课堂素材_3.mp4`、`课堂素材_4.mp4`
- **博物馆场景**：`博物馆监控素材_1.mp4`、`博物馆监控素材_2.mp4`、`博物馆监控素材_3.mp4`、`博物馆监控素材_4.mp4`、`博物馆监控素材_5.mp4`
- **体育 / NBA 场景**：`NBA素材_1.mp4`、`NBA素材_2.mp4`、`NBA素材_3.mp4`
- **商场 / 无标注场景**：`商场素材_1.mp4`、`商场素材_2.mp4`、`无标注测试.mp4`

## 二、`ROI标记\` 自动存取规则

- 使用 `python run.py --mark --video "<视频名>"` 标注时，自动写入 **`视频素材\ROI标记\<视频名>.json`**（例如 `课堂素材_3.mp4` → `课堂素材_3.json`，`博物馆监控素材_3.mp4` → `博物馆监控素材_3.json`）。
- 运行 `attention_run.py` 或 `showModel.py` 时，**自动加载该视频对应的同名 `.json`**，切换回之前标过的任意视频无需重标；如果该视频尚未标注（没有同名 `.json`），自动进入**无 ROI 自动聚焦热点模式**，不会误用其他视频的框。
- 摄像头标注（`--video 0 --mark`）自动保存为 `camera_0.json`；根目录默认 `sample.mp4` 对应 `sample.json`。

## 三、PowerShell 快速用法

在 `业务统计层` 中，**`--video` 直接写文件名即可**（脚本会自动去 `视频素材\视频源\` 查找，写完整相对路径 `..\视频素材\视频源\xxx.mp4` 同样支持）：

```powershell
cd E:\GazeFollow\业务统计层

# 1. 标定某个视频的 ROI（自动存到 视频素材\ROI标记\<视频名>.json，不影响其他视频）
python run.py --mark --clear --video "课堂素材_3.mp4"

# 2. 直接跑离线高精推理（自动读取同名 ROI，无需额外传 --roi）
python attention_run.py --video "课堂素材_3.mp4" --video-mode mix
python attention_run.py --video "博物馆监控素材_3.mp4" --video-mode mix

# 3. 跑未标注视频或强制无 ROI 聚焦热点模式
python attention_run.py --video "NBA素材_1.mp4" --no-roi --video-mode overlay

# 4. 桌面多窗口实时 GUI
python showModel.py --video "博物馆监控素材_3.mp4" --right-mode mix
```
