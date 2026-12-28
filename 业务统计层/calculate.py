# -*- coding: utf-8 -*-
"""第 3 步：注意力打分（严格按 readme 的公式实现）

场景由 roi.json 里框的数量自动判定：
    只框 1 个  -> 课堂注意力评估 (classroom)
    框了 >=2 个 -> 展馆艺术品关注度排行 (museum)

公式（T_k / T_{j,k} 为第 k 帧目标像素集合：全端默认动态分割模式为物体掩码，
     物体离开画面时为空集得分记 0；仅 --no-seg 或读无掩码 heatmaps.npy 时退回矩形框；
     G 为全局像素集合，pixel_k(i) 为像素 i 在第 k 帧的值；
     仅对检测到人的有效帧计分，画面内人数为 0 / 热力总和为 0 的帧不计入 N 与 |Period|）：

  课堂（单个目标 T_k）：
      Score_k     = Σ_{i∈T_k} pixel_k(i) / Σ_{i∈G} pixel_k(i)      每帧实时评分
      Score_class = (1/N) Σ_{k=1..N} Score_k                       整堂课得分

  展馆（多个目标 T_{j,k}）：
      Score_{j,k} = Σ_{i∈T_{j,k}} pixel_k(i) / Σ_{i∈G} pixel_k(i)  每帧每个艺术品的评分
      Score'_j    = (1/|Period|) Σ_{k∈Period} Score_{j,k}          时间段内平均
      Score_j     = Score'_j / Σ_j Score'_j                        归一化（用于排名）

用法一（作为脚本，对已有数据算一次）：
    python calculate.py
    python calculate.py --data-dir "路径" --roi roi.json --fps 30

用法二（作为模块，给 showModel.py 实时调用）：
    from calculate import AttentionScorer, load_rois
    scorer = AttentionScorer(rois)
    scorer.update(heatmap)              # heatmap: HxW 浮点数组
    scorer.class_score()                # 课堂累计得分
    scorer.ranking()                    # 展馆排名
"""
import argparse
import json
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
MEDIA_DIR = os.path.join(ROOT, '视频素材')
VIDEO_SRC_DIR = os.path.join(MEDIA_DIR, '视频源')
ROI_DIR = os.path.join(MEDIA_DIR, 'ROI标记')
LEGACY_ROI_PATH = os.path.join(HERE, 'roi.json')
ROI_PATH = os.path.join(ROI_DIR, 'sample.json')
DEFAULT_DATA_DIR = os.path.join(ROOT, '结果输出文件夹')


def resolve_video_path(video):
    """智能解析视频路径：支持摄像头编号、完整/相对路径、仅文件名或旧 视频素材/ 路径。"""
    if video is None:
        return ''
    s = str(video).strip()
    if not s:
        return ''
    if s.isdigit():
        return s
    if os.path.exists(s):
        return s
    base = os.path.basename(s)
    for folder in (VIDEO_SRC_DIR, MEDIA_DIR, ROOT):
        cand = os.path.join(folder, base)
        if os.path.isfile(cand):
            return cand
    return s


def roi_path_for_video(video=None):
    """返回指定视频对应的专属 ROI 文件路径：视频素材/ROI标记/<视频名>.json。"""
    if video is None or str(video).strip() == '':
        stem = 'sample'
    else:
        s = str(video).strip()
        if s.isdigit():
            stem = f'camera_{s}'
        else:
            stem = os.path.splitext(os.path.basename(s))[0] or 'sample'
    return os.path.join(ROI_DIR, f'{stem}.json')


def resolve_roi_path(roi_arg=None, video=None, for_write=False):
    """解析最终 ROI 文件路径。

    规则：
    1. 显式传了 --roi 时优先使用（支持直接传文件名，自动在 视频素材/ROI标记/ 下查找）；
    2. 未传 --roi 时按视频名映射到 视频素材/ROI标记/<视频名>.json：
       - 写入模式（--mark）：始终返回该专属路径，各视频互不覆盖；
       - 读取模式：若该视频专属文件存在则返回它；否则返回空串（自动进入无 ROI 热点模式，
         避免误用其他视频的标注）；仅当未指定任何视频时回退 sample.json / 旧 roi.json。
    """
    if roi_arg:
        s = str(roi_arg).strip()
        if os.path.exists(s):
            return s
        if not os.path.dirname(s):
            cand = os.path.join(ROI_DIR, s if s.lower().endswith('.json') else f'{s}.json')
            if for_write or os.path.exists(cand):
                return cand
        return s

    if video is not None and str(video).strip() != '':
        cand = roi_path_for_video(video)
        if for_write or os.path.exists(cand):
            return cand
        return ''

    if for_write:
        return roi_path_for_video(None)
    for cand in (ROI_PATH, LEGACY_ROI_PATH):
        if os.path.exists(cand):
            return cand
    return ''


def resolve_latest_data_dir(data_dir, marker='heatmaps.npy'):
    """若 data_dir 下没有 marker，则自动查找其下最新的含 marker 时间戳子文件夹。"""
    if os.path.exists(os.path.join(data_dir, marker)):
        return data_dir
    if os.path.isdir(data_dir):
        subs = sorted(
            [os.path.join(data_dir, d) for d in os.listdir(data_dir)
             if os.path.isdir(os.path.join(data_dir, d))
             and os.path.exists(os.path.join(data_dir, d, marker))],
            reverse=True,
        )
        if subs:
            return subs[0]
    return data_dir


def load_rois(path=None, video=None):
    target = resolve_roi_path(path, video=video, for_write=False)
    if not target or not os.path.exists(target):
        return {}
    # utf-8-sig：兼容记事本等工具写入的 BOM，否则 json 会直接报错
    with open(target, 'r', encoding='utf-8-sig') as f:
        return json.load(f)


class AttentionScorer:
    """按 readme 公式做实时打分。ROI 用归一化坐标在热力图上取矩形区域求和。"""

    def __init__(self, rois):
        self.rois = rois
        self.names = list(rois.keys())
        self.masks = {}                                    # 可选：{name: HxW bool/uint8 或 None（已离画）}
        self.use_masks = False                             # True=严格按掩码计分（离画物体记 0，绝不退回静态框）
        # 只框一个 -> 课堂；框多个 -> 展馆
        self.mode = 'classroom' if len(self.names) <= 1 else 'museum'
        self.n_frames = 0                                  # N 或 |Period|（仅计有效帧）
        self.sum_j = {n: 0.0 for n in self.names}          # Σ_k Score_{j,k}
        self.last = {n: 0.0 for n in self.names}           # 最近一帧的 Score_k
        self.last_counted = False                          # 最近一次 update 是否计入统计
        self.history = []                                  # 每帧的 scores（画曲线用，仅含有效帧）

    def set_masks(self, masks, strict=True):
        """设置各 ROI 的实时分割掩码。

        strict=True 时严格按物体掩码计分：若某物体离开画面（mask 为 None 或全空），
        本帧该物体得分为 0.0，绝不退回到固定矩形框。
        """
        self.masks = dict(masks or {})
        self.use_masks = bool(strict) and (masks is not None)

    # ------------------------------------------------------------------
    def update(self, heatmap):
        """heatmap: HxW 浮点数组。返回本帧各目标的评分 {name: score}。

        若整帧热力总和 <= 0（画面内无人），不计入 n_frames / sum_j / history，
        仅返回全 0 供界面显示，同时置 last_counted = False。
        """
        h, w = heatmap.shape[:2]
        total = float(heatmap.sum())
        if total <= 0.0:
            zeros = {name: 0.0 for name in self.names}
            self.last = zeros
            self.last_counted = False
            return zeros
        scores = {}
        for name, spec in self.rois.items():
            if self.use_masks:
                mask = self.masks.get(name)
                if mask is None or mask.size == 0 or not np.any(mask):
                    # 物体已离开画面，不计入热力
                    scores[name] = 0.0
                    continue
                if mask.shape[:2] != (h, w):
                    import cv2
                    m_resized = cv2.resize(
                        mask.astype(np.uint8), (w, h),
                        interpolation=cv2.INTER_NEAREST
                    ) > 0
                else:
                    m_resized = mask.astype(bool)
                scores[name] = (float(heatmap[m_resized].sum()) / total) if np.any(m_resized) else 0.0
                continue
            x1, y1, x2, y2 = spec['box']
            sub = heatmap[int(y1 * h):int(y2 * h), int(x1 * w):int(x2 * w)]
            scores[name] = float(sub.sum()) / total
        self.last = scores
        self.last_counted = True
        self.history.append(scores)
        self.n_frames += 1
        for n in self.names:
            self.sum_j[n] += scores[n]
        return scores

    # ---------------------- 实时值 ----------------------
    def realtime(self, name=None):
        """t_k 时刻的实时评分 Score_k / Score_{j,k}"""
        if name is not None:
            return self.last.get(name, 0.0)
        return dict(self.last)

    # ---------------------- 累计值 ----------------------
    def average(self, name):
        """Score'_j = (1/|Period|) Σ_{k∈Period} Score_{j,k}"""
        n = self.n_frames or 1
        return self.sum_j[name] / n

    def class_score(self):
        """课堂得分 Score_class = (1/N) Σ_k Score_k"""
        if not self.names:
            return 0.0
        return self.average(self.names[0])

    def normalized(self):
        """Score_j = Score'_j / Σ_j Score'_j（展馆归一化，用于排名）"""
        vals = {n: self.average(n) for n in self.names}
        s = sum(vals.values()) or 1e-9
        return {n: v / s for n, v in vals.items()}

    def ranking(self):
        """展馆排名：[(名称, 归一化得分), ...] 降序。"""
        return sorted(self.normalized().items(), key=lambda kv: -kv[1])

    # ---------------------- 兼容旧的单 ROI 调用 ----------------------
    def score(self, heatmap):
        return self.update(heatmap)


# ---------------------------------------------------------------------------
# 作为脚本：对处理层已产出的 heatmaps.npy 算一次
# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data-dir', default=DEFAULT_DATA_DIR)
    ap.add_argument('--video', default='',
                    help='按视频名自动查找 视频素材/ROI标记/<视频名>.json')
    ap.add_argument('--roi', default='',
                    help='ROI json 路径或文件名（留空时按 --video 自动查找）')
    ap.add_argument('--fps', type=float, default=30.0)
    ap.add_argument('--segments', type=int, default=10)
    args = ap.parse_args()

    video_path = resolve_video_path(args.video) if args.video else None
    roi_file = resolve_roi_path(args.roi or None, video=video_path, for_write=False)
    rois = load_rois(roi_file)
    if not rois:
        print(f'[错误] 未找到对应 ROI 文件（目录：{ROI_DIR}），请先跑:  python run.py --mark --video "<视频>"')
        return

    data_dir = resolve_latest_data_dir(args.data_dir, 'heatmaps.npy')
    hm_path = os.path.join(data_dir, 'heatmaps.npy')
    if not os.path.exists(hm_path):
        print(f'[错误] 找不到 {hm_path}')
        print('       请先跑处理层:  python attention_run.py --video-mode heatmap')
        return

    hm = np.load(hm_path)
    scorer = AttentionScorer(rois)
    for i in range(hm.shape[0]):
        scorer.update(hm[i].astype(np.float32))

    mode_cn = '课堂注意力评估' if scorer.mode == 'classroom' else '展馆艺术品关注度排行'
    print('=' * 64)
    print(f'场景判定 : {mode_cn}（roi.json 里有 {len(scorer.names)} 个框）')
    print(f'目标     : {scorer.names}')
    print(f'帧数     : {scorer.n_frames} 帧（约 {scorer.n_frames / args.fps:.1f} 秒）')
    print('=' * 64)

    if scorer.mode == 'classroom':
        name = scorer.names[0]
        print(f'目标「{name}」')
        print(f'  整堂课得分 Score_class = {scorer.class_score():.4f}')
        rt = [h[name] for h in scorer.history]
        if rt:
            print(f'  实时评分范围           = {min(rt):.4f} ~ {max(rt):.4f}')
        else:
            print('  实时评分范围           = 无有效计分帧（画面均未检测到人）')
        print()
        print('  实时评分随时间变化（每段平均）：')
        n = len(rt)
        size = max(1, n // max(1, args.segments))
        for i in range(0, n, size):
            chunk = rt[i:i + size]
            if not chunk:
                continue
            avg = sum(chunk) / len(chunk)
            b = '#' * max(0, min(24, int(round(avg * 24))))
            print(f'    {i / args.fps:6.1f}s  {avg:.3f}  {b}')
    else:
        print(f'{"名次":<5}{"艺术品":<14}{"归一化得分":>12}{"平均得分":>12}{"实时得分":>10}')
        print('-' * 58)
        for i, (name, v) in enumerate(scorer.ranking(), 1):
            print(f'#{i:<4}{name:<14}{v:>12.4f}{scorer.average(name):>12.4f}'
                  f'{scorer.realtime(name):>10.4f}')


if __name__ == '__main__':
    main()
