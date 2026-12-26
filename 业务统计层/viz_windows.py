# -*- coding: utf-8 -*-
"""公共多窗口可视化与时间戳归档模块（供 attention_run.py 与 showModel.py 共用）

核心能力：
  1. make_timestamp_dir(out_root) : 每次运行生成 结果输出文件夹/YYYYMMDD_HHMMSS/
  2. draw_attention_hotspot(...)  : 无 ROI 时定位并标出画面当前注意力最集中的点与高能区域
  3. render_live_curve(...)       : 独立窗口实时绘制单条（1 ROI）或多条彩色（>=2 ROI）折线
  4. render_ranking_window(...)   : 独立窗口实时渲染多 ROI 累计注意力排行榜（支持滚动）
  5. MultiWindowManager           : 统一创建、自动平铺排版、同步刷新 2~4 个独立窗口
  6. MultiVideoRecorder           : 将全部活动窗口同步录制为独立 mp4（同帧数同帧率）
"""
import os
import time

import cv2
import numpy as np


# ---------------------------------------------------------------------------
# 1. 统一样式与工具
# ---------------------------------------------------------------------------
def get_screen_size():
    """返回屏幕逻辑分辨率（Windows 考虑 DPI 缩放）。"""
    try:
        import ctypes
        u = ctypes.windll.user32
        w, h = u.GetSystemMetrics(0), u.GetSystemMetrics(1)
        if w > 0 and h > 0:
            return int(w), int(h)
    except Exception:
        pass
    return 1920, 1080


def make_timestamp_dir(out_root):
    """每次运行在 out_root 下新建以 日期+时间 命名的子文件夹：YYYYMMDD_HHMMSS。"""
    os.makedirs(out_root, exist_ok=True)
    stamp = time.strftime('%Y%m%d_%H%M%S')
    path = os.path.join(out_root, stamp)
    if not os.path.exists(path):
        os.makedirs(path, exist_ok=True)
        return path
    idx = 2
    while True:
        cand = os.path.join(out_root, f'{stamp}_{idx}')
        if not os.path.exists(cand):
            os.makedirs(cand, exist_ok=True)
            return cand
        idx += 1


def roi_bgr_color(index):
    """与前端 / roi_segmenter 一致的黄金角配色（OpenCV BGR）。"""
    hue = int((index * 137.508) % 180)
    hsv = np.uint8([[[hue, 235, 240]]])
    bgr = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)[0, 0]
    return int(bgr[0]), int(bgr[1]), int(bgr[2])


# ---------------------------------------------------------------------------
# 2. 无 ROI 模式：自动定位并标出当前画面注意力最集中的点与区域
# ---------------------------------------------------------------------------
def draw_attention_hotspot(image_bgr, heat, put_texts_fn=None):
    """在推理画面上标出当前帧注意力最集中的点（十字准星）与核心聚焦区域（轮廓）。

    返回：(annotated_bgr, hotspot_info_or_None)
      hotspot_info = {'x': px, 'y': py, 'nx': px/W, 'ny': py/H, 'val': max_val, 'bbox': (x1,y1,x2,y2)}
    """
    if image_bgr is None or heat is None:
        return image_bgr, None
    h, w = image_bgr.shape[:2]
    hm = np.asarray(heat, dtype=np.float32)
    if hm.size == 0 or float(hm.max()) <= 1e-6:
        return image_bgr, None
    if hm.shape[:2] != (h, w):
        hm = cv2.resize(hm, (w, h), interpolation=cv2.INTER_LINEAR)

    # 轻度高斯平滑避免单像素尖峰抖动
    k = max(5, (min(h, w) // 45) | 1)
    smooth = cv2.GaussianBlur(hm, (k, k), 0)
    max_val = float(smooth.max())
    if max_val <= 1e-6:
        return image_bgr, None

    py, px = np.unravel_index(int(smooth.argmax()), smooth.shape)
    px, py = int(px), int(py)
    out = image_bgr.copy()

    # 高能聚集区（>= 65% 峰值的连通区，优先取包含峰值点的连通区域）
    region_mask = (smooth >= max_val * 0.65).astype(np.uint8) * 255
    contours, _ = cv2.findContours(region_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    best_cnt = None
    for cnt in contours:
        if cv2.pointPolygonTest(cnt, (float(px), float(py)), False) >= 0:
            best_cnt = cnt
            break
    if best_cnt is None and contours:
        best_cnt = max(contours, key=cv2.contourArea)

    # 若最高处存在平顶高能区，取该连通区内 >= 98% 峰值的加权质心，避免十字准星偏移到平顶上边缘
    if best_cnt is not None:
        comp_mask = np.zeros((h, w), dtype=np.uint8)
        cv2.drawContours(comp_mask, [best_cnt], -1, 1, -1)
        peak_ys, peak_xs = np.where((comp_mask > 0) & (smooth >= max_val * 0.98))
    else:
        peak_ys, peak_xs = np.where(smooth >= max_val * 0.98)
    if peak_xs.size > 0:
        wts = smooth[peak_ys, peak_xs].astype(np.float64)
        wsum = float(wts.sum()) or 1.0
        px = int(round(float((peak_xs * wts).sum()) / wsum))
        py = int(round(float((peak_ys * wts).sum()) / wsum))

    bbox = (max(0, px - 24), max(0, py - 24), min(w, px + 24), min(h, py + 24))
    if best_cnt is not None and cv2.contourArea(best_cnt) >= 25:
        bx, by, bw, bh = cv2.boundingRect(best_cnt)
        bbox = (bx, by, bx + bw, by + bh)
        # 区域半透明淡金填充 + 醒目轮廓
        overlay = out.copy()
        cv2.drawContours(overlay, [best_cnt], -1, (0, 235, 255), -1)
        out = cv2.addWeighted(out, 0.82, overlay, 0.18, 0.0)
        cv2.drawContours(out, [best_cnt], -1, (0, 235, 255), 2, cv2.LINE_AA)

    # 焦点十字准星 + 同心圆环
    r_outer = max(14, min(32, min(h, w) // 28))
    r_inner = max(4, r_outer // 4)
    cv2.circle(out, (px, py), r_outer, (255, 255, 255), 3, cv2.LINE_AA)
    cv2.circle(out, (px, py), r_outer, (0, 220, 255), 2, cv2.LINE_AA)
    cv2.circle(out, (px, py), r_inner, (0, 50, 255), -1, cv2.LINE_AA)
    arm = r_outer + 8
    cv2.line(out, (px - arm, py), (px - r_inner - 3, py), (0, 235, 255), 2, cv2.LINE_AA)
    cv2.line(out, (px + r_inner + 3, py), (px + arm, py), (0, 235, 255), 2, cv2.LINE_AA)
    cv2.line(out, (px, py - arm), (px, py - r_inner - 3), (0, 235, 255), 2, cv2.LINE_AA)
    cv2.line(out, (px, py + r_inner + 3), (px, py + arm), (0, 235, 255), 2, cv2.LINE_AA)

    # 聚焦区文字标签
    label = f'注意力最集中区 ({px}, {py})'
    lx = max(8, min(w - 220, bbox[0]))
    ly = max(8, bbox[1] - 28) if bbox[1] >= 32 else min(h - 28, bbox[3] + 6)
    x2 = min(w - 4, lx + 210)
    y2 = min(h - 4, ly + 24)
    sub = out[ly:y2, lx:x2]
    if sub.size:
        out[ly:y2, lx:x2] = (sub.astype(np.float32) * 0.4).astype(np.uint8)
    cv2.rectangle(out, (lx, ly), (x2, y2), (0, 220, 255), 1)
    if put_texts_fn is not None:
        out = put_texts_fn(out, [(label, (lx + 6, ly + 19), 0.42, (0, 235, 255))])
    else:
        cv2.putText(out, f'Hotspot ({px},{py})', (lx + 6, ly + 17),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 235, 255), 1, cv2.LINE_AA)

    return out, {
        'x': px, 'y': py,
        'nx': round(px / float(w), 5),
        'ny': round(py / float(h), 5),
        'val': round(max_val, 4),
        'bbox': bbox,
    }


# ---------------------------------------------------------------------------
# 3. 独立窗口：实时绘制得分折线（单 ROI 课堂 / 多 ROI 多色折线）
# ---------------------------------------------------------------------------
def render_live_curve(scorer, width=680, height=320, put_texts_fn=None, ms=0.0):
    """生成实时折线图画布（BGR uint8），支持 1 个 ROI 与多 ROI 多色折线。"""
    img = np.full((height, width, 3), (24, 22, 20), dtype=np.uint8)
    cv2.rectangle(img, (0, 0), (width - 1, height - 1), (58, 49, 44), 1)
    texts = []

    names = scorer.names
    hist = scorer.history
    is_multi = len(names) >= 2

    # 顶栏标题与当前核心指标
    cv2.rectangle(img, (1, 1), (width - 2, 46), (34, 30, 26), -1)
    cv2.line(img, (0, 46), (width, 46), (58, 49, 44), 1)
    if not is_multi:
        nm = names[0] if names else 'ROI'
        rt = scorer.realtime(nm)
        avg = scorer.class_score()
        title = f'实时注意力得分曲线（{nm}）'
        sub = f'实时 Score_k={rt:.4f}   累计 Score_class={avg:.4f}   有效帧 {scorer.n_frames}'
        texts.append((title, (14, 24), 0.48, (255, 255, 255)))
        texts.append((sub, (14, 42), 0.38, (255, 229, 0)))
    else:
        title = f'多目标注意力实时折线（共 {len(names)} 个 ROI）'
        sub = f'有效帧 {scorer.n_frames}   {ms:.0f} ms/帧'
        texts.append((title, (14, 24), 0.48, (255, 255, 255)))
        texts.append((sub, (14, 42), 0.38, (185, 195, 205)))

    # 多目标图例条（紧凑排在坐标区上方）
    leg_h = 0
    if is_multi and names:
        leg_h = 24
        lx = 14
        ly = 62
        for idx, nm in enumerate(names):
            col = roi_bgr_color(idx)
            est = max(56, len(nm) * 14 + 28)
            if lx + est > width - 14:
                break
            cv2.line(img, (lx, ly - 5), (lx + 14, ly - 5), col, 3, cv2.LINE_AA)
            texts.append((nm, (lx + 18, ly), 0.36, (220, 225, 230)))
            lx += est

    pad_l, pad_r = 56, 22
    pad_t = 58 + leg_h
    pad_b = 30
    pw = max(20, width - pad_l - pad_r)
    ph = max(20, height - pad_t - pad_b)

    if not hist:
        texts.append(('等待有效检测帧以绘制实时曲线…', (width // 2 - 110, pad_t + ph // 2),
                      0.44, (130, 138, 148)))
        return put_texts_fn(img, texts) if put_texts_fn else img

    # 纵轴动态范围（兼顾低分清晰度）
    max_v = 0.05
    for h_item in hist:
        for nm in names:
            v = float(h_item.get(nm, 0.0))
            if v > max_v:
                max_v = v
    if not is_multi:
        max_v = max(max_v, float(scorer.class_score()))
    y_max = 0.25 if max_v <= 0.20 else (0.50 if max_v <= 0.45 else (0.80 if max_v <= 0.75 else 1.0))

    # 网格线与刻度
    for i in range(5):
        val = y_max * i / 4.0
        y = int(round(pad_t + (1.0 - val / y_max) * ph))
        cv2.line(img, (pad_l, y), (pad_l + pw, y),
                 (66, 58, 52) if i == 0 else (44, 40, 36), 1)
        cv2.putText(img, f'{val:.2f}', (8, y + 4), cv2.FONT_HERSHEY_SIMPLEX,
                    0.42, (150, 158, 168), 1, cv2.LINE_AA)

    n = len(hist)
    x_ticks = min(5, max(1, n))
    for i in range(x_ticks + 1):
        frac = i / float(x_ticks)
        x = int(round(pad_l + frac * pw))
        cv2.line(img, (x, pad_t), (x, pad_t + ph), (44, 40, 36), 1)
        f_no = int(round(1 + frac * max(0, n - 1)))
        cv2.putText(img, f'#{f_no}', (max(pad_l, x - 14), pad_t + ph + 18),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.40, (150, 158, 168), 1, cv2.LINE_AA)

    def _xy(idx_pt, val):
        x = pad_l if n == 1 else int(round(pad_l + (idx_pt / float(n - 1)) * pw))
        v = max(0.0, min(y_max, float(val)))
        y = int(round(pad_t + (1.0 - v / y_max) * ph))
        return x, y

    step = max(1, n // max(120, pw))
    idxs = list(range(0, n, step))
    if idxs[-1] != n - 1:
        idxs.append(n - 1)

    if not is_multi:
        nm = names[0]
        pts = np.array([_xy(i, hist[i].get(nm, 0.0)) for i in idxs], dtype=np.int32)
        if len(pts) >= 2:
            poly = np.vstack([pts, [[pts[-1, 0], pad_t + ph], [pts[0, 0], pad_t + ph]]])
            fill_layer = img.copy()
            cv2.fillPoly(fill_layer, [poly], (180, 150, 0))
            img = cv2.addWeighted(img, 0.84, fill_layer, 0.16, 0.0)
            cv2.polylines(img, [pts], False, (255, 229, 0), 2, cv2.LINE_AA)
        elif len(pts) == 1:
            cv2.circle(img, (int(pts[0][0]), int(pts[0][1])), 3, (255, 229, 0), -1, cv2.LINE_AA)
        # 累计均值金色虚线
        avg = float(scorer.class_score())
        _, ay = _xy(0, avg)
        for sx in range(pad_l, pad_l + pw, 12):
            cv2.line(img, (sx, ay), (min(pad_l + pw, sx + 6), ay), (79, 213, 255), 1)
        texts.append((f'均值 {avg:.3f}', (pad_l + pw - 86, max(pad_t + 16, ay - 4)),
                      0.36, (79, 213, 255)))
    else:
        for s_idx, nm in enumerate(names):
            col = roi_bgr_color(s_idx)
            pts = np.array([_xy(i, hist[i].get(nm, 0.0)) for i in idxs], dtype=np.int32)
            if len(pts) >= 2:
                cv2.polylines(img, [pts], False, col, 2, cv2.LINE_AA)
            if len(pts) >= 1:
                cv2.circle(img, (int(pts[-1][0]), int(pts[-1][1])), 4, col, -1, cv2.LINE_AA)

    return put_texts_fn(img, texts) if put_texts_fn else img


# ---------------------------------------------------------------------------
# 4. 独立窗口：多 ROI 累计注意力排行榜
# ---------------------------------------------------------------------------
def render_ranking_window(scorer, roi_visible=None, width=440, height=340,
                          scroll_top=0, put_texts_fn=None):
    """独立渲染累计注意力排行榜画布（BGR uint8），支持滚轮/方向键翻页。"""
    img = np.full((height, width, 3), (24, 22, 20), dtype=np.uint8)
    cv2.rectangle(img, (0, 0), (width - 1, height - 1), (58, 49, 44), 1)
    texts = []

    ranking = scorer.ranking()
    total = len(ranking)
    name_to_idx = {nm: i for i, nm in enumerate(scorer.names)}
    roi_visible = roi_visible or {}

    # 顶栏
    cv2.rectangle(img, (1, 1), (width - 2, 46), (34, 30, 26), -1)
    cv2.line(img, (0, 46), (width, 46), (58, 49, 44), 1)
    texts.append(('累计注意力排行榜', (14, 24), 0.50, (255, 255, 255)))
    texts.append((f'有效帧 {scorer.n_frames} · 共 {total} 个目标（归一化占比）',
                  (14, 42), 0.36, (165, 175, 185)))

    # 表头
    cv2.line(img, (10, 70), (width - 10, 70), (55, 50, 46), 1)
    texts.append(('名次', (14, 65), 0.36, (150, 158, 168)))
    texts.append(('ROI 名称', (66, 65), 0.36, (150, 158, 168)))
    texts.append(('累计分数', (width - 168, 65), 0.36, (150, 158, 168)))
    texts.append(('实时', (width - 78, 65), 0.36, (150, 158, 168)))

    row_h = 34
    max_vis = max(1, (height - 86) // row_h)
    top = max(0, min(scroll_top, max(0, total - max_vis)))
    slice_rows = ranking[top:top + max_vis]

    medals = [(79, 213, 255), (220, 216, 207), (110, 168, 215)]
    y = 76
    for offset, (nm, norm_val) in enumerate(slice_rows):
        rank = top + offset + 1
        col = roi_bgr_color(name_to_idx.get(nm, offset))
        rt_val = scorer.realtime(nm)

        # 行底条纹
        if offset % 2 == 1:
            cv2.rectangle(img, (8, y), (width - 8, y + row_h - 2), (30, 28, 25), -1)

        # 底部细长占比条
        bar_w = int(round(max(0.0, min(1.0, float(norm_val))) * (width - 28)))
        if bar_w > 0:
            cv2.rectangle(img, (14, y + row_h - 5), (14 + bar_w, y + row_h - 3), col, -1)

        r_col = medals[rank - 1] if rank <= 3 else (195, 200, 208)
        texts.append((f'#{rank}', (14, y + 22), 0.42, r_col))
        cv2.circle(img, (62, y + 15), 5, col, -1, cv2.LINE_AA)

        vis_tag = ''
        if nm in roi_visible:
            vis_tag = '' if roi_visible[nm] else ' [离画]'
        disp_name = (nm[:10] + '…') if len(nm) > 11 else nm
        texts.append((disp_name + vis_tag, (74, y + 22), 0.40,
                      (235, 238, 242) if not vis_tag else (140, 146, 154)))
        texts.append((f'{norm_val:.4f}', (width - 168, y + 22), 0.42, (255, 229, 0)))
        texts.append((f'{rt_val:.4f}', (width - 78, y + 22), 0.38, (175, 185, 195)))
        y += row_h

    if total > max_vis:
        hint = f'显示 {top + 1}-{top + len(slice_rows)} / {total}（滚轮/↑↓翻页）'
        texts.append((hint, (14, height - 6), 0.34, (130, 140, 150)))

    return put_texts_fn(img, texts) if put_texts_fn else img


# ---------------------------------------------------------------------------
# 5. 多窗口同步显示与自动排版管理器
# ---------------------------------------------------------------------------
class MultiWindowManager:
    """管理 2~4 个严格同帧同步的独立 OpenCV 窗口：
      - Original Video       : 原视频（干净无静态 ROI 矩形框）
      - Inference [<mode>]   : 推理结果（含热点标注或物体分割掩码）
      - Live Score Curve     : 实时得分折线（len(rois) >= 1 时开启）
      - Attention Ranking    : 累计注意力排名（len(rois) >= 2 时开启）
    """

    def __init__(self, video_w, video_h, mode='mix', n_rois=0, enabled=True):
        self.enabled = bool(enabled)
        self.n_rois = int(n_rois)
        self.win_orig = 'Original Video'
        self.win_infer = f'Inference [{mode}]'
        self.win_curve = 'Live Score Curve'
        self.win_rank = 'Attention Ranking'
        self.scroll_top = 0

        scr_w, scr_h = get_screen_size()
        margin = 16
        gap = 12

        # 决定每个视频窗口尺寸：有曲线窗口时上下两排，无 ROI 时上下宽松
        top_max_h = int(scr_h * (0.52 if n_rois >= 1 else 0.78))
        each_max_w = (scr_w - margin * 2 - gap) // 2
        scale = min(each_max_w / max(1, video_w), top_max_h / max(1, video_h), 1.0)
        self.disp_w = max(320, int(round(video_w * scale)))
        self.disp_h = max(200, int(round(video_h * scale)))

        self.bottom_h = max(300, min(400, scr_h - self.disp_h - 96)) & ~1
        if n_rois >= 2:
            self.rank_w = min(460, max(360, int(self.disp_w * 0.72))) & ~1
            self.curve_w = max(560, min(1160, self.disp_w * 2 + gap - self.rank_w - gap)) & ~1
        else:
            self.rank_w = 0
            self.curve_w = max(640, min(1120, self.disp_w * 2 + gap)) & ~1

        if not self.enabled:
            return

        x0 = max(margin, (scr_w - (self.disp_w * 2 + gap)) // 2)
        y0 = 24

        cv2.namedWindow(self.win_orig, cv2.WINDOW_AUTOSIZE)
        cv2.moveWindow(self.win_orig, x0, y0)

        cv2.namedWindow(self.win_infer, cv2.WINDOW_AUTOSIZE)
        cv2.moveWindow(self.win_infer, x0 + self.disp_w + gap, y0)

        y_bot = y0 + self.disp_h + 42
        if n_rois >= 1:
            bot_total_w = self.curve_w + (gap + self.rank_w if n_rois >= 2 else 0)
            x_bot = max(margin, (scr_w - bot_total_w) // 2)
            cv2.namedWindow(self.win_curve, cv2.WINDOW_AUTOSIZE)
            cv2.moveWindow(self.win_curve, x_bot, y_bot)
            if n_rois >= 2:
                cv2.namedWindow(self.win_rank, cv2.WINDOW_AUTOSIZE)
                cv2.moveWindow(self.win_rank, x_bot + self.curve_w + gap, y_bot)
                cv2.setMouseCallback(self.win_rank, self._on_rank_mouse)

    def _on_rank_mouse(self, event, x, y, flags, param):
        if event == cv2.EVENT_MOUSEWHEEL:
            try:
                d = int(cv2.getMouseWheelDelta(flags))
            except AttributeError:
                d = (int(flags) >> 16) & 0xFFFF
                if d >= 0x8000:
                    d -= 0x10000
            if d:
                self.scroll_top = max(0, self.scroll_top - (1 if d > 0 else -1))

    def render_side_windows(self, scorer=None, roi_visible=None,
                            put_texts_fn=None, ms=0.0):
        """渲染辅助窗口画布（即使 --no-show 也能用于同步录制 mp4）。

        返回：(curve_img_or_None, rank_img_or_None)
        """
        curve_img = None
        rank_img = None
        if self.n_rois >= 1 and scorer is not None:
            curve_img = render_live_curve(
                scorer, width=self.curve_w, height=self.bottom_h,
                put_texts_fn=put_texts_fn, ms=ms)
        if self.n_rois >= 2 and scorer is not None:
            max_top = max(0, len(scorer.names) - max(1, (self.bottom_h - 86) // 34))
            self.scroll_top = min(self.scroll_top, max_top)
            rank_img = render_ranking_window(
                scorer, roi_visible=roi_visible,
                width=self.rank_w, height=self.bottom_h,
                scroll_top=self.scroll_top, put_texts_fn=put_texts_fn)
        return curve_img, rank_img

    def show_sync(self, orig_frame, infer_frame, scorer=None, roi_visible=None,
                  put_texts_fn=None, ms=0.0, curve_img=None, rank_img=None):
        """在同一轮刷新全部窗口，保证画面、曲线、排行榜严格同帧同步。

        返回 True 继续运行，False 表示用户按键或关闭主窗口退出。
        """
        if not self.enabled:
            return True

        orig_disp = cv2.resize(orig_frame, (self.disp_w, self.disp_h),
                               interpolation=cv2.INTER_AREA)
        infer_disp = cv2.resize(infer_frame, (self.disp_w, self.disp_h),
                                interpolation=cv2.INTER_AREA)
        cv2.imshow(self.win_orig, orig_disp)
        cv2.imshow(self.win_infer, infer_disp)

        if (curve_img is None and self.n_rois >= 1) or (rank_img is None and self.n_rois >= 2):
            c_gen, r_gen = self.render_side_windows(
                scorer=scorer, roi_visible=roi_visible,
                put_texts_fn=put_texts_fn, ms=ms)
            if curve_img is None:
                curve_img = c_gen
            if rank_img is None:
                rank_img = r_gen

        if self.n_rois >= 1 and curve_img is not None:
            cv2.imshow(self.win_curve, curve_img)

        if self.n_rois >= 2 and rank_img is not None:
            cv2.imshow(self.win_rank, rank_img)

        raw = cv2.waitKey(1)
        key = raw & 0xFF
        if key in (ord('q'), 27):
            return False
        if self.n_rois >= 2:
            if raw in (2490368, 82) or key in (ord('w'), ord('W')):
                self.scroll_top = max(0, self.scroll_top - 1)
            elif raw in (2621440, 84) or key in (ord('s'), ord('S')):
                self.scroll_top += 1

        # 关闭原视频或推理主窗口任意一个即退出
        for wname in (self.win_orig, self.win_infer):
            try:
                if cv2.getWindowProperty(wname, cv2.WND_PROP_VISIBLE) < 1:
                    return False
            except cv2.error:
                return False
        return True

    def close(self):
        if not self.enabled:
            return
        try:
            cv2.destroyAllWindows()
        except cv2.error:
            pass


class MultiVideoRecorder:
    """将多个独立窗口画面同步录制为单次运行目录下的各自 mp4（幂等释放）。"""

    def __init__(self, out_dir, fps=25.0):
        self.out_dir = out_dir
        self.fps = float(fps) or 25.0
        self.writers = {}
        self.paths = []

    def write(self, filename, frame):
        return self.write_path(os.path.join(self.out_dir, filename), frame)

    def write_path(self, path, frame):
        if frame is None:
            return
        w = self.writers.get(path)
        if w is None:
            os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
            h, wd = frame.shape[:2]
            w = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*'mp4v'),
                                self.fps, (wd, h))
            self.writers[path] = w
            self.paths.append(path)
        w.write(frame)

    def release(self):
        for w in self.writers.values():
            w.release()
        self.writers.clear()


# ---------------------------------------------------------------------------
# 6. 公共报表导出（Excel + 得分曲线 PNG，供 attention_run.py 与 showModel.py 共用）
# ---------------------------------------------------------------------------
def export_scores_xlsx(path, scorer, video='', roi_file='', people=None,
                       ms_list=None, extra=None):
    """把逐帧得分 + 最终得分导出成 Excel（三个 sheet：最终得分 / 逐帧得分 / 参数）。"""
    from openpyxl import Workbook
    from openpyxl.styles import Font

    people = people or []
    ms_list = ms_list or []
    hist = scorer.history
    names = scorer.names
    bold = Font(bold=True)

    def _p(k):
        return people[k] if k < len(people) else ''

    wb = Workbook()

    ws = wb.active
    ws.title = '最终得分'
    if scorer.mode == 'classroom':
        nm = names[0]
        rt = [h[nm] for h in hist] or [0.0]
        ws.append(['项目', '数值'])
        for k, v in (
                ('场景', '课堂注意力评估'),
                ('视频', video),
                ('ROI 文件', roi_file),
                ('焦点区', nm),
                ('有效帧数', scorer.n_frames),
                ('Score_class（整堂课得分）', round(float(scorer.class_score()), 6)),
                ('逐帧平均', round(float(np.mean(rt)), 6)),
                ('逐帧中位', round(float(np.median(rt)), 6)),
                ('逐帧最高', round(float(np.max(rt)), 6)),
                ('逐帧最低', round(float(np.min(rt)), 6)),
                ('平均人数', round(float(np.mean(people)), 1) if people else ''),
                ('平均每帧耗时(ms)', round(float(np.mean(ms_list)), 1) if ms_list else ''),
        ):
            ws.append([k, v])
        ws.column_dimensions['A'].width = 30
        ws.column_dimensions['B'].width = 30
    else:
        ws.append(['名次', '艺术品名称', '归一化得分 Score_j', "平均得分 Score'_j",
                   '逐帧最高', '逐帧最低', '最后一帧实时得分', '有效帧数'])
        for i, (nm, v) in enumerate(scorer.ranking(), 1):
            rt = [h[nm] for h in hist] or [0.0]
            ws.append([i, nm, round(float(v), 6), round(float(scorer.average(nm)), 6),
                       round(float(np.max(rt)), 6), round(float(np.min(rt)), 6),
                       round(float(scorer.realtime(nm)), 6), scorer.n_frames])
        for col, wd in zip('ABCDEFGH', (6, 18, 20, 18, 13, 13, 18, 10)):
            ws.column_dimensions[col].width = wd
    for cell in ws[1]:
        cell.font = bold
    ws.freeze_panes = 'A2'

    ws2 = wb.create_sheet('逐帧得分')
    if scorer.mode == 'classroom':
        ws2.append(['有效帧号', 'Score_k（实时得分）', 'Score_class（前k帧平均）', '人数'])
        run = 0.0
        for k, h in enumerate(hist, 1):
            run += h[names[0]]
            ws2.append([k, round(float(h[names[0]]), 6), round(run / k, 6), _p(k - 1)])
        for col, wd in zip('ABCD', (10, 22, 26, 8)):
            ws2.column_dimensions[col].width = wd
    else:
        ws2.append(['有效帧号'] + [f'{nm} Score_j,k' for nm in names] + ['人数'])
        for k, h in enumerate(hist, 1):
            ws2.append([k] + [round(float(h[nm]), 6) for nm in names] + [_p(k - 1)])
        ws2.column_dimensions['A'].width = 10
        for i in range(len(names)):
            ws2.column_dimensions[ws2.cell(row=1, column=2 + i).column_letter].width = 20
    for cell in ws2[1]:
        cell.font = bold
    ws2.freeze_panes = 'B2'

    ws3 = wb.create_sheet('参数')
    ws3.append(['参数', '值'])
    for k, v in (extra or {}).items():
        ws3.append([k, v])
    ws3.column_dimensions['A'].width = 24
    ws3.column_dimensions['B'].width = 64
    for cell in ws3[1]:
        cell.font = bold

    wb.save(path)
    return path


def save_score_curve_png(path, scorer, video='', put_texts_fn=None,
                         use_mask=True, max_lines=12):
    """把整段视频的得分曲线保存为高清 PNG（1400x780，深色风格）。"""
    names = scorer.names
    hist = scorer.history
    n = len(hist)
    if n == 0:
        return ''
    museum = scorer.mode != 'classroom'

    W, H = 1400, 780
    legend_w = 340 if museum else 40
    img = np.full((H, W, 3), 30, np.uint8)
    L, T, B = 96, 100, 80
    px0, px1 = L, W - legend_w
    py0, py1 = T, H - B
    texts = []

    name_to_idx = {nm: i for i, nm in enumerate(names)}
    series = []
    if not museum:
        series.append((names[0], [float(h[names[0]]) for h in hist], (255, 229, 0)))
    else:
        rank = scorer.ranking()
        for nm, val in rank[:max_lines]:
            col = roi_bgr_color(name_to_idx.get(nm, 0))
            series.append((f'{nm}   {val:.4f}', [float(h[nm]) for h in hist], col))

    vmax = max([max(v) for _, v, _ in series] or [0.0])
    tick = 0.1 if vmax <= 0.45 else 0.2
    ymax = 1.0 if vmax > 0.9 else min(
        1.0, max(0.2, float(np.ceil(vmax * 1.15 / tick) * tick)))

    def X(i):
        return px0 + (px1 - px0) * (i / max(1, n - 1))

    def Y(v):
        return py1 - (py1 - py0) * min(1.0, max(0.0, v / ymax))

    k = 0
    while k * tick <= ymax + 1e-9:
        v = k * tick
        y = int(Y(v))
        cv2.line(img, (px0, y), (px1, y), (56, 56, 56), 1)
        lab = f'{v:.1f}' if tick >= 0.1 else f'{v:.2f}'
        texts.append((lab, (px0 - 54, y + 7), 0.42, (170, 170, 170)))
        k += 1
    xt = min(6, max(2, n // 200 + 2))
    for k in range(xt + 1):
        i = int(round((n - 1) * k / xt))
        x = int(X(i))
        cv2.line(img, (x, py0), (x, py1), (46, 46, 46), 1)
        texts.append((str(i + 1), (x - 10, py1 + 28), 0.42, (170, 170, 170)))
    cv2.line(img, (px0, py0), (px0, py1), (130, 130, 130), 2)
    cv2.line(img, (px0, py1), (px1, py1), (130, 130, 130), 2)

    step = max(1, n // 2000)
    for _, vals, col in series:
        pts = np.array([(int(X(i)), int(Y(vals[i]))) for i in range(0, n, step)],
                       np.int32)
        if len(pts) >= 2:
            cv2.polylines(img, [pts], False, col, 2, cv2.LINE_AA)

    if not museum:
        avg = float(scorer.class_score())
        y = int(Y(avg))
        for x in range(px0, px1, 20):
            cv2.line(img, (x, y), (min(x + 11, px1), y), (79, 213, 255), 2)
        texts.append((f'Score_class = {avg:.4f}', (px1 - 210, max(py0 + 24, y - 10)),
                      0.48, (79, 213, 255)))

    head = '多目标注意力关注度排行 —— 得分曲线' if museum else '单目标注意力评估 —— 得分曲线'
    texts.append((head, (L - 46, 52), 0.72, (255, 255, 255)))
    y_desc = 'Σ物体掩码内热力 / Σ全图热力' if use_mask else 'ΣROI框内热力 / Σ全图热力'
    sub = f'视频 {os.path.basename(video) or "-"}    有效帧 {n}    纵轴 = {y_desc}'
    texts.append((sub, (L - 46, 84), 0.44, (165, 165, 165)))

    if museum:
        lx = px1 + 22
        for i, (label, _, col) in enumerate(series):
            ly = py0 + 14 + i * 30
            cv2.line(img, (lx, ly + 12), (lx + 24, ly + 12), col, 3, cv2.LINE_AA)
            texts.append((label, (lx + 32, ly + 24), 0.46, (235, 235, 235)))
        if len(scorer.ranking()) > len(series):
            texts.append((f'（另有 {len(scorer.ranking()) - len(series)} 个未画出）',
                          (lx + 4, py0 + 20 + len(series) * 30), 0.42, (150, 150, 150)))

    texts.append(('横轴 = 有效帧号', (L - 46, H - 26), 0.44, (150, 150, 150)))
    if put_texts_fn is not None:
        img = put_texts_fn(img, texts)
    cv2.imencode('.png', img)[1].tofile(path)
    return path
