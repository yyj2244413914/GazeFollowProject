# -*- coding: utf-8 -*-
"""实时 GUI 展示（边推理边显示，不依赖任何预先算好的数据）

这是一个**独立运行的实时程序**：
    自己读视频/摄像头 -> 自己跑推理 -> 自己算分 -> 自己渲染界面
    不读 heatmaps.npy，也不需要先跑 calculate.py / attention_run.py。

如果还没有 roi.json，启动时会先自动进入框选流程（框 1 个 = 课堂，框多个 = 展馆）。

布局（沿用 readme 的描述）：
    顶部栏：
        课堂场景 -> 实时分数 + 右上角累计分数（课堂结束即为该节课得分）
        展馆场景 -> 占满整栏，实时排名「名次  艺术品名称  当前得分」
                    展品多时每屏只显示 --rank-rows 名，用右侧竖向滑块 /
                    鼠标滚轮 / ↑↓ 翻页
    左侧   ：原视频 + ROI 方框与名字（课堂/展馆共用 build_left_panel，默认都画）
    右侧   ：等价于  attention_run.py --video-mode mix
             的实时画面（热力图叠加 + 28 部位标注 + 骨架 + 头部距离 + 视线落点连线），
             用 --right-mode overlay|gaze 可换成另外两种

两者同源同帧渲染，所以天然同步。

用法：
    cd E:\\GazeFollow\\业务统计层
    python showModel.py
    python showModel.py --video E:\\GazeFollow\\sample.mp4 --disp-width 900
    python showModel.py --save 演出录像.mp4          # 顺便把界面录成视频

按键：q / ESC 退出；展馆排行榜可滚动时 ↑↓ / PageUp / PageDown 翻名次
"""
import argparse
import os
import sys
import time

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
GZ_DIR = os.path.join(os.path.dirname(HERE), 'gazelle-dinov3')
if GZ_DIR not in sys.path:
    sys.path.insert(0, GZ_DIR)

import attention_run as ar                      # noqa: E402  复用处理层
from calculate import AttentionScorer, load_rois  # noqa: E402
from run import mark_rois                        # noqa: E402


# ---------------------------------------------------------------------------
def get_screen_size():
    """返回屏幕的逻辑分辨率（即窗口实际能占的像素，已考虑系统缩放）。"""
    try:
        import ctypes
        u = ctypes.windll.user32
        w, h = u.GetSystemMetrics(0), u.GetSystemMetrics(1)
        if w > 0 and h > 0:
            return w, h
    except Exception:
        pass
    try:
        import tkinter
        r = tkinter.Tk()
        r.withdraw()
        w, h = r.winfo_screenwidth(), r.winfo_screenheight()
        r.destroy()
        return w, h
    except Exception:
        pass
    return 1920, 1080


def _text_px(text, scale):
    """量文字像素宽度（用于右对齐，避免超出边框）。"""
    try:
        from PIL import ImageFont
        fp = ar._font_path()
        size = max(12, int(scale * 38))
        if fp:
            return float(ImageFont.truetype(fp, size).getlength(str(text)))
    except Exception:
        pass
    return len(str(text)) * scale * 19.0


def roi_color(i):
    """按黄金角取色相，ROI 个数再多也不会撞色（15 个展品=15 种颜色）。"""
    hue = int((i * 137.508) % 180)
    hsv = np.uint8([[[hue, 235, 255]]])
    b, g, r = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)[0, 0]
    return int(b), int(g), int(r)


def draw_roi_boxes(img, rois, scale=0.39, lw=2):
    """在「原视频」画面上画出 ROI 方框 + 区域名（坐标为归一化，自动适配显示尺寸）。

    只标名字，不加排名/分数等额外文字，保持原视频干净。
    """
    h, w = img.shape[:2]
    fs = max(14, int(scale * 38))
    texts = []
    placed = []                     # 已占用的标签区域，避免 15 个标签糊成一团
    for i, name in enumerate(rois.keys()):
        x1, y1, x2, y2 = rois[name]['box']
        p1 = (int(round(x1 * w)), int(round(y1 * h)))
        p2 = (int(round(x2 * w)), int(round(y2 * h)))
        p1 = (min(max(0, p1[0]), w - 1), min(max(0, p1[1]), h - 1))
        p2 = (min(max(0, p2[0]), w - 1), min(max(0, p2[1]), h - 1))
        col = roi_color(i)

        cv2.rectangle(img, p1, p2, col, lw, cv2.LINE_AA)
        # 四个角加粗，画面缩小后也看得清
        arm = max(8, min(30, (p2[0] - p1[0]) // 8, (p2[1] - p1[1]) // 8))
        for cx, cy, dx, dy in ((p1[0], p1[1], 1, 1), (p2[0], p1[1], -1, 1),
                               (p1[0], p2[1], 1, -1), (p2[0], p2[1], -1, -1)):
            cv2.line(img, (cx, cy), (cx + dx * arm, cy), col, lw + 2, cv2.LINE_AA)
            cv2.line(img, (cx, cy), (cx, cy + dy * arm), col, lw + 2, cv2.LINE_AA)

        label = str(name)
        tw = min(w, int(_text_px(label, scale)) + 12)
        ch = fs + 6                                    # 标签条高度
        # 候选位置：框内左上 -> 框上方 -> 框下方 -> 框内左下
        cands = [(p1[0] + 2, p1[1] + 2),
                 (p1[0], p1[1] - ch - 2),
                 (p1[0], p2[1] + 2),
                 (p1[0] + 2, p2[1] - ch - 2)]
        tx = ty = None
        for cx, cy in cands:
            if not (0 <= cx and cx + tw <= w and 0 <= cy and cy + ch <= h):
                continue
            if any(not (cx + tw + 1 < rx or cx > rx2 + 1 or
                        cy + ch + 1 < ry or cy > ry2 + 1)
                   for rx, ry, rx2, ry2 in placed):
                continue
            tx, ty = cx, cy
            break
        if tx is None:                                 # 都被占了就退回框上方
            tx = max(0, min(p1[0], w - tw))
            ty = max(0, min(p1[1] - ch - 2, h - ch))
        placed.append((tx, ty, tx + tw, ty + ch))
        cv2.rectangle(img, (tx, ty), (min(w - 1, tx + tw), min(h - 1, ty + ch)),
                      col, -1)
        texts.append((label, (tx + 3, ty + fs), scale, (20, 20, 20)))
    ar.put_texts(img, texts)
    return img


def build_top_bar(scorer, realtime, canvas_w, frame_idx, total_frames, ms=0.0,
                  top=0, vis_rows=0, right_pad=None):
    """返回 (顶部栏高度, [(文本, (x,y), 缩放, 颜色), ...])  右侧统一右对齐。

    展馆模式只渲染 [top, top+vis_rows) 这几名，其余靠右侧竖向滑动条/滚轮翻。
    """
    texts = []
    pad = 16
    rpad = pad if right_pad is None else right_pad

    if scorer.mode == 'classroom':
        top_h = 110
        name = scorer.names[0]
        rt = realtime.get(name, 0.0)
        cum = scorer.class_score()

        texts.append(('课堂注意力评估', (pad, 32), 0.54, (255, 255, 255)))
        texts.append((f'实时分数 Score_k = {rt:.4f}', (pad, 72), 0.62, (0, 255, 255)))
        texts.append((f'焦点区: {name}', (pad, 102), 0.46, (170, 170, 170)))

        right = [(f'{ms:.0f} ms/帧', 0.46, (0, 255, 255)),
                 (f'累计分数 Score_class = {cum:.4f}', 0.62, (0, 220, 120))]
        if total_frames:
            right.append((f'帧 {frame_idx}/{total_frames}', 0.46, (170, 170, 170)))
        for (t, sc, col), y in zip(right, (32, 72, 102)):
            x = max(pad, int(canvas_w - pad - _text_px(t, sc)))
            texts.append((t, (x, y), sc, col))
    else:
        n = len(scorer.names)
        vis = n if vis_rows <= 0 else min(n, vis_rows)
        top = max(0, min(int(top), n - vis))
        scrollable = vis < n
        top_h = 64 + vis * 30 + (30 if scrollable else 0)

        head = '展馆艺术品关注度排行（实时）'
        if scrollable:
            head += f'   第 {top + 1}-{top + vis} / 共 {n} 名'
        texts.append((head, (pad, 32), 0.54, (255, 255, 255)))
        m = f'{ms:.0f} ms/帧'
        texts.append((m, (max(pad, int(canvas_w - rpad - _text_px(m, 0.46))), 32),
                      0.46, (0, 255, 255)))

        y = 68
        for rank, (name, val) in enumerate(scorer.ranking()[top:top + vis], top + 1):
            texts.append((f'#{rank}', (pad + 4, y), 0.58, (0, 220, 120)))
            texts.append((name[:12], (pad + 58, y), 0.58, (255, 255, 255)))
            rs = f'{val:.4f}   实时 {realtime.get(name, 0.0):.4f}'
            texts.append((rs, (max(pad, int(canvas_w - rpad - _text_px(rs, 0.50))), y),
                          0.50, (0, 255, 255)))
            y += 30
        if scrollable:
            texts.append(('滚轮 / ↑↓ 翻名次，或拖动右侧滑块',
                          (pad + 4, y + 20), 0.42, (150, 150, 150)))
    return top_h, texts


# ---------------------------------------------------------------------------
# 排行榜竖向滑动条（像浏览器那样贴在右侧，不用 OpenCV 自带的横向 trackbar）
# ---------------------------------------------------------------------------
SB_W, SB_MARGIN, SB_Y0, SB_Y1_GAP = 12, 6, 44, 34


def scrollbar_geom(canvas_w, top_h, top, vis, n):
    """返回 (轨道矩形, 滑块矩形)，矩形都是 (x0, y0, x1, y1)。"""
    x0 = canvas_w - SB_MARGIN - SB_W
    x1 = canvas_w - SB_MARGIN
    y0 = SB_Y0
    y1 = max(y0 + 24, top_h - SB_Y1_GAP)
    track_h = y1 - y0
    thumb_h = max(26, min(track_h, int(round(track_h * vis / max(1, n)))))
    max_top = max(1, n - vis)
    ty = y0 + int(round((track_h - thumb_h) * (max(0, min(top, max_top)) / max_top)))
    return (x0, y0, x1, y1), (x0, ty, x1, ty + thumb_h)


def draw_scrollbar(img, top_h, top, vis, n, active=False):
    (x0, y0, x1, y1), (tx0, ty0, tx1, ty1) = scrollbar_geom(
        img.shape[1], top_h, top, vis, n)
    cv2.rectangle(img, (x0, y0), (x1, y1), (56, 56, 56), -1)
    cv2.rectangle(img, (tx0, ty0), (tx1, ty1),
                  (205, 205, 205) if active else (140, 140, 140), -1)


def build_left_panel(frame, rois, disp_w, disp_h, show_roi=True):
    """左侧「原视频」面板：缩放到显示尺寸 + 叠加 ROI 方框与名字。

    **课堂、展馆两个场景共用这一个接口**，布局和标注样式完全一致，
    只有顶栏（build_top_bar）按场景不同而不同。
    """
    left = cv2.resize(frame, (disp_w, disp_h))
    if show_roi and rois:
        left = draw_roi_boxes(left, rois)
    return left


def compose(left, right, top_h, texts, disp_w, disp_h):
    canvas = np.full((top_h + disp_h, disp_w * 2, 3), 26, np.uint8)
    if left.shape[0] != disp_h or left.shape[1] != disp_w:
        left = cv2.resize(left, (disp_w, disp_h))
    if right.shape[0] != disp_h or right.shape[1] != disp_w:
        right = cv2.resize(right, (disp_w, disp_h))
    canvas[top_h:top_h + disp_h, 0:disp_w] = left
    canvas[top_h:top_h + disp_h, disp_w:disp_w * 2] = right
    # 左右分隔线
    cv2.line(canvas, (disp_w, top_h), (disp_w, top_h + disp_h), (70, 70, 70), 2)
    ar.put_texts(canvas, texts)
    return canvas


# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--video', default=r'E:\GazeFollow\sample.mp4')
    ap.add_argument('--ep', default='cuda', choices=['cuda', 'tensorrt', 'cpu'])
    ap.add_argument('--disp-width', type=int, default=0,
                    help='每个画面的显示宽度；0=自动按屏幕宽度算')
    ap.add_argument('--screen-frac', type=float, default=0.8,
                    help='整窗宽度占屏幕宽度的比例（默认 0.8）')
    ap.add_argument('--gaze-batch', type=int, default=4, help='视线模型每批人头数(别调大)')
    ap.add_argument('--heatmap-alpha', type=float, default=0.45)
    ap.add_argument('--decay', type=float, default=0.95)
    ap.add_argument('--max-frames', type=int, default=0)
    ap.add_argument('--save', default='', help='把界面录成视频(可选)')
    ap.add_argument('--no-show', action='store_true', help='不弹窗（配合 --save 后台录制）')
    ap.add_argument('--roi', default='', help='ROI 文件路径（默认 业务统计层/roi.json）')
    ap.add_argument('--roi-box', default='auto', choices=['auto', 'on', 'off'],
                    help='左侧原视频是否画 ROI 方框+名字；auto/on=两个场景都画，off=不画')
    ap.add_argument('--rank-rows', type=int, default=8,
                    help='展馆排行榜最多显示几行，其余用滑动条/滚轮翻；0=全部显示不滚动')
    ap.add_argument('--right-mode', default='mix', choices=['mix', 'overlay', 'gaze'],
                    help='右侧画面渲染模式：mix=overlay+gaze(默认)，overlay=热力图+标注，'
                         'gaze=标注+视线落点(不叠热力图)')
    args = ap.parse_args()

    rois = load_rois(args.roi or None)
    if not rois:
        print('[提示] 还没有 roi.json，先进入框选流程')
        print('       （框 1 个 = 课堂模式；框多个 = 展馆模式）')
        mark_rois(args.video)
        rois = load_rois(args.roi or None)
        if not rois:
            print('没有标记任何 ROI，退出')
            return

    scorer = AttentionScorer(rois)
    mode_cn = '课堂注意力评估' if scorer.mode == 'classroom' else '展馆艺术品关注度排行'
    print(f'场景判定: {mode_cn}（{len(scorer.names)} 个框）')
    print(f'目标    : {scorer.names}')

    # 左侧原视频是否画 ROI 方框+名字：auto/on = 两个场景都画（统一），off = 都不画
    want_roi_box = args.roi_box != 'off'
    print(f'左侧ROI框: {"开" if want_roi_box else "关"}（--roi-box {args.roi_box}）')

    providers = ar.build_providers(args.ep)
    detector = ar.gz.DEIMv2(
        runtime='onnx',
        model_path=os.path.join(
            GZ_DIR, 'deimv2_hgnetv2_pico_wholebody34_340query_n_batch_640x640.onnx'),
        providers=providers)
    gaze = ar.gz.GazelleHeatmapONNX(
        model_path=os.path.join(
            GZ_DIR, 'gazelle_hgnetv2_pico_distill_1x3x640x640_1xNx4.onnx'),
        providers=providers)
    if not gaze.is_ready():
        print('视线模型加载失败')
        return
    tracker = ar.gz.SimpleSortTracker()

    # 支持视频文件，也支持摄像头：--video 0 / 1 / 2 ...
    src = int(args.video) if str(args.video).strip().isdigit() else args.video
    cap = cv2.VideoCapture(src)
    if not cap.isOpened():
        print('打不开视频源:', args.video)
        return
    W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    # ---- 窗口尺寸：默认占屏幕宽度的 80%，并保证高度也不超出屏幕 ----
    scr_w, scr_h = get_screen_size()
    canvas_w = args.disp_width * 2 if args.disp_width > 0 \
        else int(scr_w * args.screen_frac)
    disp_w = canvas_w // 2
    disp_h = int(round(disp_w * H / W))

    n_roi = len(rois)
    if scorer.mode == 'classroom':
        vis_rows = 0
        bar_h = 110
    else:
        vis_rows = n_roi if args.rank_rows <= 0 else min(n_roi, args.rank_rows)
        bar_h = 64 + vis_rows * 30 + (30 if vis_rows < n_roi else 0)
    max_canvas_h = int(scr_h * 0.9)
    if bar_h + disp_h > max_canvas_h:                 # 太高就整体缩小
        k = (max_canvas_h - bar_h) / max(1, disp_h)
        disp_w = int(disp_w * k)
        disp_h = int(disp_h * k)
        canvas_w = disp_w * 2
    print(f'屏幕逻辑分辨率 : {scr_w}x{scr_h}')
    print(f'界面尺寸       : {canvas_w}x{bar_h + disp_h}'
          f'（顶栏 {bar_h} + 左右各 {disp_w}x{disp_h}）')
    if scorer.mode != 'classroom' and vis_rows < n_roi:
        print(f'排行榜         : 每屏 {vis_rows} / 共 {n_roi} 名，'
              f'滚轮或窗口底部滑动条翻页')

    writer = None
    writer_size = None

    accum = np.zeros((H, W), dtype=np.float32)
    win = 'showModel'
    frame_idx = 0

    # ---- 排行榜滚动：滑动条 / 滚轮 / 方向键 三种方式 ----
    scroll = {'top': 0}
    max_top = max(0, n_roi - vis_rows) if scorer.mode != 'classroom' else 0
    scrollable = max_top > 0
    drag = {'active': False, 'dy': 0}

    def _clamp(v):
        return max(0, min(int(v), max_top))

    def _drag_to(y):
        track, thumb = scrollbar_geom(canvas_w, bar_h, scroll['top'], vis_rows, n_roi)
        span = (track[3] - track[1]) - (thumb[3] - thumb[1])
        if span > 0:
            scroll['top'] = _clamp(round((y - drag['dy'] - track[1]) / span * max_top))

    def _on_mouse(event, x, y, flags, param):
        if not scrollable:
            return
        if event == cv2.EVENT_MOUSEWHEEL:
            try:                                    # 有些 OpenCV 版本没这个函数
                d = int(cv2.getMouseWheelDelta(flags))
            except AttributeError:
                d = (int(flags) >> 16) & 0xFFFF     # Windows: 滚轮增量在 flags 高位
                if d >= 0x8000:
                    d -= 0x10000
            if d:
                scroll['top'] = _clamp(scroll['top'] - (1 if d > 0 else -1))
        elif event == cv2.EVENT_LBUTTONDOWN:
            track, thumb = scrollbar_geom(canvas_w, bar_h, scroll['top'],
                                          vis_rows, n_roi)
            in_track = track[0] - 4 <= x <= track[2] + 4 and track[1] - 4 <= y <= track[3] + 4
            if in_track:
                drag['active'] = True
                if thumb[1] <= y <= thumb[3]:       # 抓住滑块
                    drag['dy'] = y - thumb[1]
                else:                               # 点轨道空白：滑块跳到这里再拖
                    drag['dy'] = (thumb[3] - thumb[1]) // 2
                    _drag_to(y)
        elif event == cv2.EVENT_MOUSEMOVE:
            if drag['active']:
                _drag_to(y)
        elif event == cv2.EVENT_LBUTTONUP:
            drag['active'] = False

    if not args.no_show:
        cv2.namedWindow(win, cv2.WINDOW_AUTOSIZE)
        cv2.setMouseCallback(win, _on_mouse)

    print('\n按 q / ESC 退出\n')

    while True:
        ok, frame = cap.read()
        if not ok:
            print('视频播放完毕')
            break
        frame_idx += 1
        if args.max_frames and frame_idx > args.max_frames:
            break

        t0 = time.perf_counter()

        # ---- 1) 检测 + 视线（和处理层完全一致的推理路径）----
        boxes = detector(
            image=frame,
            disable_generation_identification_mode=True,
            disable_gender_identification_mode=True,
            disable_left_and_right_hand_identification_mode=True,
            disable_headpose_identification_mode=False,
        )
        heads = [b for b in boxes if b.classid == ar.HEAD_CLASSID]
        tracker.update(heads)

        hm_parts, valid_boxes = [], []
        for j in range(0, len(heads), args.gaze_batch):
            chunk = list(heads[j:j + args.gaze_batch])
            n_real = len(chunk)
            while len(chunk) < args.gaze_batch:
                chunk.append(chunk[0])
            hm_c, vb_c = gaze.run(frame, chunk)
            if hm_c is None or not vb_c:
                continue
            take = min(n_real, len(vb_c))
            hm_parts.append(hm_c[:take])
            valid_boxes.extend(vb_c[:take])
        heatmaps = np.concatenate(hm_parts, axis=0) if hm_parts else None

        # ---- 2) 全员注意力热力图 ----
        if heatmaps is not None and len(valid_boxes) > 0:
            agg = np.zeros((H, W), dtype=np.float32)
            for i in range(len(valid_boxes)):
                agg += cv2.resize(heatmaps[i], (W, H), interpolation=cv2.INTER_LINEAR)
        else:
            agg = np.zeros((H, W), dtype=np.float32)

        # 累积（只用于右侧画面显示，和 attention_run 的 overlay 模式一致）
        accum = args.decay * accum + (1.0 - args.decay) * agg

        # ---- 3) 打分（按 readme 公式，用"当帧"热力图）----
        realtime = scorer.update(agg)

        # ---- 4) 右侧画面 = mix（热力图 + 完整标注 + 骨架 + 头部距离 + 视线落点）----
        #      走处理层的统一渲染接口 ar.render_frame()，和 attention_run.py 完全一致
        gaze_pts = ar.gaze_points(heatmaps, valid_boxes, W, H)
        right = ar.render_frame(frame, mode=args.right_mode, heat=accum,
                                boxes=boxes, gaze_pts=gaze_pts,
                                heat_alpha=args.heatmap_alpha, annotate=True,
                                bones=True, head_distance=True)

        # ---- 5) 组界面 ----
        left = build_left_panel(frame, rois, disp_w, disp_h, want_roi_box)

        last_ms = (time.perf_counter() - t0) * 1000.0
        top_h, texts = build_top_bar(scorer, realtime, disp_w * 2,
                                     frame_idx, total_frames, last_ms,
                                     top=scroll['top'], vis_rows=vis_rows,
                                     right_pad=16 + (SB_W + SB_MARGIN + 6 if scrollable else 0))
        canvas = compose(left, right, top_h, texts, disp_w, disp_h)
        if scrollable:                                  # 右侧竖向滑动条
            draw_scrollbar(canvas, top_h, scroll['top'], vis_rows, n_roi,
                           active=drag['active'])

        # ---- 6) 录制（可选）----
        if args.save:
            hgt, wdt = canvas.shape[:2]
            if writer is None or writer_size != (wdt, hgt):
                if writer is not None:
                    writer.release()
                fourcc = cv2.VideoWriter_fourcc(*'mp4v')
                out_path = (args.save if os.path.isabs(args.save)
                            else os.path.join(HERE, args.save))
                writer = cv2.VideoWriter(out_path, fourcc, 30.0, (wdt, hgt))
                writer_size = (wdt, hgt)
            writer.write(canvas)

        if frame_idx % 30 == 0:
            ms = (time.perf_counter() - t0) * 1000
            print(f'  已处理 {frame_idx} 帧, 人数 {len(valid_boxes)}, '
                  f'{ms:.0f} ms/帧', flush=True)

        # ---- 7) 显示 ----
        if args.no_show:
            if args.max_frames and frame_idx >= args.max_frames:
                break
            continue
        cv2.imshow(win, canvas)
        raw = cv2.waitKey(1)
        key = raw & 0xFF
        if key in (ord('q'), 27):
            break

        # 翻排行榜：方向键(上下) / w、s / PageUp、PageDown
        if scrollable:
            step = 0
            if raw in (2490368, 82) or key in (ord('w'), ord('W')):
                step = -1
            elif raw in (2621440, 84) or key in (ord('s'), ord('S')):
                step = 1
            elif raw in (2162688, 85):
                step = -vis_rows
            elif raw in (2228224, 86):
                step = vis_rows
            if step:
                scroll['top'] = _clamp(scroll['top'] + step)

        try:
            if cv2.getWindowProperty(win, cv2.WND_PROP_VISIBLE) < 1:
                break
        except cv2.error:
            break

    cap.release()
    if writer is not None:
        writer.release()
    cv2.destroyAllWindows()

    # ------------------------------------------------------------------
    print('\n' + '=' * 60)
    if scorer.mode == 'classroom':
        print(f'课堂注意力评估结束')
        print(f'  焦点区        : {scorer.names[0]}')
        print(f'  帧数          : {scorer.n_frames}')
        print(f'  本节课得分    : Score_class = {scorer.class_score():.4f}')
    else:
        print('展馆艺术品关注度排行（最终）')
        print(f'  {"名次":<5}{"艺术品":<14}{"归一化得分":>12}{"平均得分":>12}')
        print('  ' + '-' * 50)
        for i, (name, v) in enumerate(scorer.ranking(), 1):
            print(f'  #{i:<4}{name:<14}{v:>12.4f}{scorer.average(name):>12.4f}')
    print('=' * 60)


if __name__ == '__main__':
    main()
