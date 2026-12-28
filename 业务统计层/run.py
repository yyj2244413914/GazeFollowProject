# -*- coding: utf-8 -*-
"""业务统计层：ROI 标记 + 注意力打分 + 统计报表。

这是"业务"层，所有和 ROI / 打分相关的逻辑都在这里。
处理层（业务统计层/attention_run.py）负责跑推理、出数据。

数据来源（默认自动读取 项目根目录/结果输出文件夹/ 下最新时间戳子目录）：
    gaze_log.csv      每人每帧视线落点明细
    heatmaps.npy      每帧全员注意力热力图 (n,64,64)
ROI 标注目录（按视频名自动独立保存，互不覆盖）：
    视频素材/ROI标记/<视频名>.json

用法：
    # 1) 标记关注区域（弹窗拖框，自动存到 视频素材/ROI标记/<视频名>.json）
    python run.py --mark --clear
    python run.py --mark --clear --video "..\视频素材\视频源\课堂素材_1.mp4"
    python run.py --mark --clear --video "课堂素材_1.mp4"

    # 2) 出统计报表
    python run.py
    python run.py --video "课堂素材_1.mp4" --fps 30 --top 10

输出：
    控制台报表 + 数据目录/report.txt
"""
import argparse
import csv
import json
import os
from collections import Counter, defaultdict

from calculate import (
    DEFAULT_DATA_DIR,
    ROI_DIR,
    load_rois as _load_rois_file,
    resolve_roi_path,
    resolve_video_path,
)

# ---------------------------------------------------------------------------
# 路径
# ---------------------------------------------------------------------------
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
ROI_PATH = os.path.join(ROI_DIR, 'sample.json')
DEFAULT_VIDEO = os.path.join(ROOT, 'sample.mp4')


def _resolve_latest_data_dir(data_dir):
    """若 data_dir 下直接没有产物，则自动读取最新时间戳子目录。"""
    if (os.path.exists(os.path.join(data_dir, 'gaze_log.csv'))
            or os.path.exists(os.path.join(data_dir, 'heatmaps.npy'))):
        return data_dir
    if os.path.isdir(data_dir):
        subs = sorted(
            [os.path.join(data_dir, nm) for nm in os.listdir(data_dir)
             if os.path.isdir(os.path.join(data_dir, nm)) and (
                 os.path.exists(os.path.join(data_dir, nm, 'gaze_log.csv'))
                 or os.path.exists(os.path.join(data_dir, nm, 'heatmaps.npy'))
             )],
            reverse=True,
        )
        if subs:
            return subs[0]
    return data_dir

# ---------------------------------------------------------------------------
# 头姿：0~7，-1 未知
# 摄像头在学生后方拍向黑板时：
#   后脑勺/左右后 = 背对镜头 = 面向黑板 = 听讲
#   正脸/左右前   = 面朝镜头 = 转过身   = 走神
# ---------------------------------------------------------------------------
HEAD_POSE_LABELS = {
    -1: '未知', 0: '正脸', 1: '右前', 2: '右侧', 3: '右后',
    4: '后脑勺', 5: '左后', 6: '左侧', 7: '左前',
}
ATTENTIVE_POSES = {3, 4, 5}
DISTRACTED_POSES = {0, 1, 7}


# ---------------------------------------------------------------------------
# 中文文字（cv2.putText 不支持中文）
# ---------------------------------------------------------------------------
_FONT = None


def _font_path():
    global _FONT
    if _FONT is None:
        _FONT = ''
        for p in (r'C:\Windows\Fonts\msyh.ttc', r'C:\Windows\Fonts\simhei.ttf'):
            if os.path.exists(p):
                _FONT = p
                break
    return _FONT or None


def put_text(frame, text, org, scale=0.9, color=(0, 255, 255)):
    import cv2
    if not _font_path():
        cv2.putText(frame, str(text), org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, 2)
        return frame
    try:
        import numpy as np
        from PIL import Image, ImageDraw, ImageFont
        size = max(14, int(scale * 38))
        f = ImageFont.truetype(_font_path(), size)
        pil = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        ImageDraw.Draw(pil).text((int(org[0]), int(org[1]) - size), str(text),
                                 font=f, fill=(color[2], color[1], color[0]))
        frame[:] = cv2.cvtColor(np.array(pil), cv2.COLOR_RGB2BGR)
    except Exception:
        import cv2
        cv2.putText(frame, str(text), org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, 2)
    return frame


# ---------------------------------------------------------------------------
# ROI
# ---------------------------------------------------------------------------
def load_rois(roi_path=None, video=None):
    return _load_rois_file(roi_path, video=video)


def which_roi(nx, ny, rois):
    """归一化坐标 (nx, ny) 落在哪个 ROI；都不在返回 'other'。"""
    for name, spec in rois.items():
        x1, y1, x2, y2 = spec['box']
        if x1 <= nx <= x2 and y1 <= ny <= y2:
            return name
    return 'other'


def _screen_size():
    """屏幕逻辑分辨率（已考虑系统缩放），拿不到就回退 1920x1080。"""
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


def mark_rois(video, clear=False, roi_path=None):
    """弹窗拖框标记 ROI -> 视频素材/ROI标记/<视频名>.json（各视频独立保存，互不覆盖）。

    - 每标一个立刻保存，中途按 Esc / Ctrl+C 退出也不会丢
    - 默认在当前视频已有 ROI 基础上**追加**
    - clear=True 时先**清空**当前视频已有 ROI，重新开始标（标错了用这个）
    """
    import cv2
    src = int(video) if isinstance(video, int) or str(video).strip().isdigit() else resolve_video_path(video)
    target_path = resolve_roi_path(roi_path, video=src, for_write=True)
    os.makedirs(os.path.dirname(target_path), exist_ok=True)

    rois = {} if clear else load_rois(target_path)

    cap = cv2.VideoCapture(src)
    ok, frame = cap.read()
    cap.release()
    if not ok:
        print('读不到视频：', src, '（ROI 文件未做任何改动）')
        return target_path

    if clear:
        with open(target_path, 'w', encoding='utf-8') as f:
            json.dump({}, f, ensure_ascii=False, indent=2)
        print(f'已清空该视频旧 ROI（{target_path}），重新开始标记')

    H, W = frame.shape[:2]

    # 显示缩放：原始画面超过屏幕 80% 时缩小显示，框会自动映射回原始坐标
    sw, sh = _screen_size()
    scale = min(1.0, int(sw * 0.8) / W, int(sh * 0.8) / H)
    disp = cv2.resize(frame, (int(round(W * scale)), int(round(H * scale)))) \
        if scale < 1.0 else frame
    inv = 1.0 / scale
    if scale < 1.0:
        print(f' 画面 {W}x{H} 较大，已缩放到 {disp.shape[1]}x{disp.shape[0]} 显示')

    def _save():
        os.makedirs(os.path.dirname(target_path), exist_ok=True)
        with open(target_path, 'w', encoding='utf-8') as f:
            json.dump(rois, f, ensure_ascii=False, indent=2)

    print('=' * 64)
    print(f' 标注视频 : {src}')
    print(f' 保存位置 : {target_path}')
    print(' 拖框标记目标 -> 按【回车/空格】确认 -> 回终端输入名字')
    print(' 【第一个标记的会作为"焦点区"，比如黑板/讲台】')
    print(' 全部标完后：鼠标移到窗口里按【Esc】结束')
    print(' ※ 每标完一个立刻保存，各视频独立保存互不覆盖')
    if rois:
        print(f' ※ 该视频已有 {len(rois)} 个：{list(rois.keys())}（会在其基础上追加）')
        print(' ※ 想清空该视频重标请加参数：--clear')
    print('=' * 64)

    idx = 1
    while True:
        try:
            r = cv2.selectROI(f'ROI{idx}: drag then Enter | Esc = finish', disp, False)
        except (KeyboardInterrupt, cv2.error):
            print('\n  已结束标记')
            break

        x, y, w, h = r
        if w <= 0 or h <= 0:
            print('  （没有选择区域，结束标记）')
            break

        # 缩略图坐标 -> 原始像素坐标
        x = int(round(x * inv))
        y = int(round(y * inv))
        w = int(round(w * inv))
        h = int(round(h * inv))

        try:
            name = input(f'ROI{idx} 叫什么？(如 黑板，直接回车用 roi{idx}): ').strip()
        except (KeyboardInterrupt, EOFError):
            print('\n  已结束标记')
            break
        if not name:
            name = f'roi{idx}'

        rois[name] = {'box': [x / W, y / H, (x + w) / W, (y + h) / H]}
        _save()
        print(f'  已记录并保存 {name}: ({x},{y})-({x + w},{y + h})')
        idx += 1

    cv2.destroyAllWindows()

    if not rois:
        print('没有标记任何 ROI')
        return target_path

    _save()
    print(f'\n共 {len(rois)} 个 ROI 已保存 -> {target_path}')
    print(f'焦点区(算课堂得分) = {list(rois.keys())[0]}')

    dh, dw = disp.shape[:2]
    preview = disp.copy()
    for name, spec in rois.items():
        x1, y1, x2, y2 = spec['box']
        p1 = (int(x1 * dw), int(y1 * dh))
        p2 = (int(x2 * dw), int(y2 * dh))
        cv2.rectangle(preview, p1, p2, (0, 255, 255), 3)
        put_text(preview, name, (p1[0], max(28, p1[1] - 8)))
    cv2.imshow('ROI preview - press any key to close', preview)
    cv2.waitKey(0)
    cv2.destroyAllWindows()
    return target_path


# ---------------------------------------------------------------------------
# 工具
# ---------------------------------------------------------------------------
def load_rows(path):
    if not os.path.exists(path):
        return []
    with open(path, 'r', encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))


def bar(ratio, width=24):
    n = max(0, min(width, int(round(ratio * width))))
    return '#' * n + '.' * (width - n)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--mark', action='store_true', help='标记关注区域(ROI)后退出')
    ap.add_argument('--clear', action='store_true',
                    help='配合 --mark 使用：先清空已有 ROI 再重新标（标错时用）')
    ap.add_argument('--video', default=DEFAULT_VIDEO,
                    help='标记/报表对应视频（支持仅写文件名，自动去 视频素材/视频源/ 查找）')
    ap.add_argument('--roi', default='',
                    help='手动指定 ROI 文件路径（留空时自动按视频名存取 视频素材/ROI标记/<视频名>.json）')
    ap.add_argument('--data-dir', default=DEFAULT_DATA_DIR, help='数据目录')
    ap.add_argument('--fps', type=float, default=30.0, help='视频帧率（换算时长）')
    ap.add_argument('--focus-roi', default='',
                    help='算课堂得分用哪些 ROI，多个用逗号分隔；默认取第一个')
    ap.add_argument('--segments', type=int, default=10, help='得分趋势分几段')
    ap.add_argument('--top', type=int, default=15, help='每人统计显示前几个')
    args = ap.parse_args()

    video_path = resolve_video_path(args.video)
    if args.mark:
        mark_rois(video_path, clear=args.clear, roi_path=args.roi or None)
        return

    roi_file = resolve_roi_path(args.roi or None, video=video_path, for_write=False)
    rois = load_rois(roi_file)
    focus_names = ([s.strip() for s in args.focus_roi.split(',') if s.strip()]
                   if args.focus_roi else (list(rois.keys())[:1] if rois else []))

    d = _resolve_latest_data_dir(args.data_dir)
    gaze = load_rows(os.path.join(d, 'gaze_log.csv'))
    hm_path = os.path.join(d, 'heatmaps.npy')

    if not gaze and not os.path.exists(hm_path):
        print(f'[错误] 在 {d} 里没找到 gaze_log.csv / heatmaps.npy')
        print('       请先跑处理层：')
        print(f'         cd "{HERE}"')
        print('         python attention_run.py --video-mode mix')
        return

    lines = []

    def out(s=''):
        print(s)
        lines.append(s)

    fps = args.fps if args.fps > 0 else 30.0

    # ================= 一、数据概览 =================
    if gaze:
        frames = [int(r['frame']) for r in gaze if r.get('frame')]
        f_min, f_max = (min(frames), max(frames)) if frames else (0, 0)
        tids = {r['track_id'] for r in gaze if r.get('track_id') not in (None, '', '-1')}
    else:
        f_min = f_max = 0
        tids = set()

    print('=' * 64)
    out('一、数据概览')
    print('=' * 64)
    out(f'  数据目录      : {d}')
    out(f'  明细记录数    : {len(gaze)} 条（每人每帧一条）')
    out(f'  帧范围        : {f_min} ~ {f_max}（共 {f_max - f_min + 1} 帧）')
    out(f'  视频时长      : {(f_max - f_min + 1) / fps / 60:.2f} 分钟（按 {fps:g} fps）')
    out(f'  出现过的总人数: {len(tids)} 个 track_id')
    out(f'  ROI 配置      : {list(rois.keys()) if rois else "（无，先跑 --mark）"}')
    out(f'  焦点区(算分)  : {focus_names or "（未设置）"}')

    # ================= 二、课堂得分（热力图积分）=================
    print()
    print('=' * 64)
    out('二、课堂得分（焦点区热力积分占比）')
    print('=' * 64)
    if rois and os.path.exists(hm_path):
        import numpy as np
        hm = np.load(hm_path)                       # [n, 64, 64]
        n_frames, hh, ww = hm.shape
        vals = []
        for i in range(n_frames):
            a = hm[i].astype(np.float32)
            total = float(a.sum())
            if total <= 0:
                vals.append(0.0)
                continue
            num = 0.0
            for fn in focus_names:
                spec = rois.get(fn)
                if not spec:
                    continue
                x1, y1, x2, y2 = spec['box']
                num += float(a[int(y1 * hh):int(y2 * hh), int(x1 * ww):int(x2 * ww)].sum())
            vals.append(num / total)

        vs = sorted(vals)
        n = len(vs)
        out(f'  公式      : Σ(焦点框内热力像素) ÷ Σ(全图热力像素)')
        out(f'  帧数      : {n}')
        out(f'  平均得分  : {sum(vals) / n:.4f}')
        out(f'  中位数    : {vs[n // 2]:.4f}')
        out(f'  最高/最低 : {max(vals):.4f} / {min(vals):.4f}')
        out(f'  前10%/后10%: {vs[min(n - 1, int(n * 0.9))]:.4f} / {vs[int(n * 0.1)]:.4f}')
        out()
        out('  得分随时间变化（每段平均）：')
        seg = max(1, args.segments)
        size = max(1, n // seg)
        for i in range(0, n, size):
            chunk = vals[i:i + size]
            if not chunk:
                continue
            avg = sum(chunk) / len(chunk)
            out(f'    {f_min / fps + i / fps:6.1f}s  {avg:.3f}  {bar(avg)}')
    elif not rois:
        out('  （没有 roi.json，请先跑：python run.py --mark）')
    else:
        out(f'  （没有 heatmaps.npy，处理层需重新跑一次以生成它）')

    # ================= 三、区域关注度排名 =================
    print()
    print('=' * 64)
    out('三、区域关注度排名（按每帧视线落点归属）')
    print('=' * 64)
    if gaze:
        roi_hits = Counter()
        for r in gaze:
            try:
                nx = float(r['gaze_nx'])
                ny = float(r['gaze_ny'])
            except (KeyError, TypeError, ValueError):
                continue
            roi_hits[which_roi(nx, ny, rois)] += 1
        total_hits = sum(roi_hits.values()) or 1
        out(f'  {"排名":<5}{"区域":<14}{"命中帧":>8}{"占比":>9}{"累计时长":>12}')
        out('  ' + '-' * 54)
        for i, (name, c) in enumerate(roi_hits.most_common(), 1):
            pct = c / total_hits
            out(f'  #{i:<4}{name:<14}{c:>8}{pct * 100:>8.1f}%{c / fps:>10.1f} 秒')
    else:
        out('  （没有 gaze_log.csv）')

    # ================= 四、头姿分布 =================
    print()
    print('=' * 64)
    out('四、头姿分布（判断听讲 / 回头）')
    print('=' * 64)
    if gaze:
        pose_cnt = Counter()
        for r in gaze:
            try:
                pose_cnt[int(r.get('head_pose', -1))] += 1
            except (TypeError, ValueError):
                pose_cnt[-1] += 1
        total_pose = sum(pose_cnt.values()) or 1
        out(f'  {"头姿":<10}{"次数":>8}{"占比":>9}   分布')
        out('  ' + '-' * 54)
        for k, c in pose_cnt.most_common():
            pct = c / total_pose
            out(f'  {HEAD_POSE_LABELS.get(k, str(k)):<10}{c:>8}{pct * 100:>8.1f}%   {bar(pct)}')

        att = sum(c for k, c in pose_cnt.items() if k in ATTENTIVE_POSES)
        dis = sum(c for k, c in pose_cnt.items() if k in DISTRACTED_POSES)
        side = sum(c for k, c in pose_cnt.items() if k in (2, 6))
        unk = pose_cnt.get(-1, 0)
        out()
        out(f'  面向黑板(听讲) : {att:>7}  {att / total_pose * 100:>5.1f}%')
        out(f'  面朝镜头(走神) : {dis:>7}  {dis / total_pose * 100:>5.1f}%')
        out(f'  侧脸           : {side:>7}  {side / total_pose * 100:>5.1f}%')
        out(f'  未知           : {unk:>7}  {unk / total_pose * 100:>5.1f}%')
    else:
        out('  （没有 gaze_log.csv）')

    # ================= 五、每人统计 =================
    print()
    print('=' * 64)
    out('五、每人（track_id）统计')
    print('=' * 64)
    if gaze:
        per = defaultdict(lambda: {'frames': 0, 'roi': Counter(), 'pose': Counter()})
        for r in gaze:
            tid = r.get('track_id') or '-1'
            if tid in ('-1', ''):
                continue
            p = per[tid]
            p['frames'] += 1
            p['pose'][r.get('head_pose')] += 1
            try:
                p['roi'][which_roi(float(r['gaze_nx']),
                                   float(r['gaze_ny']), rois)] += 1
            except (KeyError, TypeError, ValueError):
                pass
        ranked = sorted(per.items(), key=lambda kv: -kv[1]['frames'])
        out(f'  共 {len(ranked)} 人；按出现时长排序显示前 {args.top} 个')
        out()
        out(f'  {"ID":>6}{"时长(秒)":>11}{"主要关注区域":>16}{"主要头姿":>12}')
        out('  ' + '-' * 54)
        for tid, p in ranked[:args.top]:
            main_roi = p['roi'].most_common(1)[0][0] if p['roi'] else '-'
            mp = p['pose'].most_common(1)[0][0] if p['pose'] else -1
            try:
                mp = int(mp)
            except (TypeError, ValueError):
                mp = -1
            out(f'  {tid:>6}{p["frames"] / fps:>11.1f}{main_roi:>16}'
                f'{HEAD_POSE_LABELS.get(mp, str(mp)):>12}')
    else:
        out('  （没有 gaze_log.csv）')

    # ================= 保存报表 =================
    report_path = os.path.join(d, 'report.txt')
    try:
        with open(report_path, 'w', encoding='utf-8') as f:
            f.write('\n'.join(lines) + '\n')
        print()
        print(f'报表已保存 -> {report_path}')
    except OSError as e:
        print(f'\n[提示] 报表保存失败: {e}')


if __name__ == '__main__':
    main()
