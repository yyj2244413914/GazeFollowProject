# -*- coding: utf-8 -*-
"""处理层：视频 -> 全员注意力热力图（复用 gazelle-dinov3 的检测器 + 视线模型）

只负责推理和产出数据，**完全不涉及 ROI 与打分**：
    每帧 -> 检测所有人头 -> 每人的视线热力图 -> 求和 = 全班注意力热力图
         -> 按时间累积 -> 热力图图片 / 可视化视频
         -> 每人视线落点明细写 CSV
         -> 每帧全员热力图存 npy，供业务统计层算 ROI 得分

用法：
    python attention_run.py --video-mode overlay --max-frames 200
    python attention_run.py                        # 全部帧

输出（默认自动在 项目根目录/结果输出文件夹/YYYYMMDD_HHMMSS/ 下归档）：
    original.mp4                         原视频同步录像
    video_<模式>.mp4                     推理可视化视频（mode: overlay/heatmap/gaze/mix）
    live_curve.mp4                       实时得分折线录像（≥1 ROI 时）
    attention_ranking.mp4                累计注意力排行录像（≥2 ROI 时）
    final_attention_heatmap.png          整段视频累积的注意力热力图
    final_attention_heatmap_overlay.png  累积热力图叠加在原首帧上
    gaze_log.csv                         每人每帧视线落点明细
    heatmaps.npy                         每帧全员注意力热力图(64x64)，供统计层用
    得分.xlsx / 得分曲线.png              有 ROI 时自动导出
    hotspots.csv                         无 ROI 时自动导出注意力最集中点轨迹

四种可视化模式（由 render_frame() 统一渲染，业务统计层 GUI 也调用同一个函数）：
    overlay  原视频 + 热力图叠加 + 完整标注
    gaze     原视频 + 完整标注 + 视线落点与连线（不叠热力图）
    mix      overlay + gaze：热力图 + 标注 + 视线落点全都要
    heatmap  纯热力图，不含原视频

>>> ROI 标定 / 文本报表请运行： python run.py --mark --clear / python run.py
"""

import argparse
import csv
import os
import sys
import time
from collections import defaultdict

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
MODEL_ROOT = os.path.join(ROOT, '模型参数')
OFFLINE_DIR = os.path.join(MODEL_ROOT, '离线高精组合')
REALTIME_DIR = os.path.join(MODEL_ROOT, '实时演示组合')
WEB_DIR = os.path.join(ROOT, 'web跨端实时演示子项目')
GZ_DIR = os.path.join(MODEL_ROOT, 'gazelle-dinov3')
if not os.path.isdir(GZ_DIR):
    GZ_DIR = os.path.join(ROOT, 'gazelle-dinov3')
for _p in (GZ_DIR, WEB_DIR):
    if os.path.isdir(_p) and _p not in sys.path:
        sys.path.insert(0, _p)

import demo_deimv2_onnx_wholebody34_with_edges as gz  # noqa: E402
from calculate import (                             # noqa: E402
    AttentionScorer,
    load_rois,
    resolve_roi_path,
    resolve_video_path,
)
import gpu_guard                                      # noqa: E402  GPU 后端校验
from roi_segmenter import (                           # noqa: E402  目标跟踪与掩码分割
    ROISegmenter,
    default_sam_path,
    draw_roi_masks,
)
import viz_windows as vw                              # noqa: E402  多窗口与归档工具

HEAD_CLASSID = 7
HM_SIZE = 64          # 热力图存 npy 时的分辨率（模型原生输出就是 64x64）


def resolve_suite_weight(suite_dir, prefix, preferred_names=()):
    """优先从指定模型组合目录找权重，缺失时回落到 gazelle-dinov3 目录。"""
    for base in (suite_dir, GZ_DIR):
        if not os.path.isdir(base):
            continue
        for name in preferred_names:
            p = os.path.join(base, name)
            if os.path.isfile(p):
                return p
        for fn in sorted(os.listdir(base)):
            if fn.lower().startswith(prefix.lower()) and fn.lower().endswith('.onnx'):
                return os.path.join(base, fn)
    return os.path.join(suite_dir, preferred_names[0] if preferred_names else '')


# ---------------------------------------------------------------------------
# 中文文字（cv2.putText 不支持中文，用 PIL）
# ---------------------------------------------------------------------------
_FONT_PATH = None


def _font_path():
    global _FONT_PATH
    if _FONT_PATH is None:
        _FONT_PATH = ''
        for p in (r'C:\Windows\Fonts\msyh.ttc', r'C:\Windows\Fonts\simhei.ttf'):
            if os.path.exists(p):
                _FONT_PATH = p
                break
    return _FONT_PATH or None


def put_texts(img, items):
    if not items:
        return img
    if not _font_path():
        for t, org, sc, col in items:
            cv2.putText(img, str(t), (int(org[0]), int(org[1])),
                        cv2.FONT_HERSHEY_SIMPLEX, sc, col, 2)
        return img
    try:
        from PIL import Image, ImageDraw, ImageFont
        pil = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        d = ImageDraw.Draw(pil)
        for t, org, sc, col in items:
            size = max(14, int(sc * 38))
            f = ImageFont.truetype(_font_path(), size)
            d.text((int(org[0]), int(org[1]) - size), str(t), font=f,
                   fill=(col[2], col[1], col[0]))
        img[:] = cv2.cvtColor(np.array(pil), cv2.COLOR_RGB2BGR)
    except Exception:
        for t, org, sc, col in items:
            cv2.putText(img, str(t), (int(org[0]), int(org[1])),
                        cv2.FONT_HERSHEY_SIMPLEX, sc, col, 2)
    return img


def imwrite_unicode(path, img):
    """cv2.imwrite 在 Windows 上遇到中文路径会静默失败，用 imencode + open() 代替。"""
    ext = os.path.splitext(path)[1] or '.png'
    ok, buf = cv2.imencode(ext, img)
    if ok:
        with open(path, 'wb') as f:
            f.write(buf.tobytes())
    return ok


def build_providers(ep):
    provs = []
    if ep == 'tensorrt':
        provs.append(('TensorrtExecutionProvider',
                      {'trt_op_types_to_exclude': 'NonMaxSuppression,NonZero,RoiAlign'}))
    if ep in ('cuda', 'tensorrt'):
        provs.append('CUDAExecutionProvider')
    provs.append('CPUExecutionProvider')
    return provs


# ---------------------------------------------------------------------------
# 完整标注绘制（复刻原版 demo：28 个部位框 + 关键点 + 骨架 + 属性文字）
# ---------------------------------------------------------------------------
def draw_full_annotation(image, boxes, *, keypoint_mode='both', show_bones=False,
                         show_track_id=True, show_attrs=True,
                         head_distance=False, camera_fov=90, white_lw=2):
    """颜色/画法与原版 demo 完全一致；helper 直接复用 demo 模块里的实现。"""
    import math
    img_h, img_w = image.shape[:2]
    colored_lw = max(1, white_lw - 1)

    for box in boxes:
        classid = box.classid
        color = (255, 255, 255)

        # ---------- 按类别取颜色（同 demo）----------
        if classid == 0:                                    # Body
            color = (0, 200, 255)
        elif classid == 5:                                  # Body-With-Wheelchair
            color = (0, 200, 255)
        elif classid == 6:                                  # Body-With-Crutches
            color = (83, 36, 179)
        elif classid == 7:                                  # Head
            color = gz.BOX_COLORS[box.head_pose][0] if box.head_pose != -1 else (216, 67, 21)
        elif classid == 16:                                 # Face
            color = (0, 200, 255)
        elif classid == 17:                                 # Eye
            color = (255, 0, 0)
        elif classid == 18:                                 # Nose
            color = (0, 255, 0)
        elif classid == 19:                                 # Mouth
            color = (0, 0, 255)
        elif classid == 20:                                 # Ear
            color = (203, 192, 255)
        elif classid == 21:                                 # Collarbone
            color = (0, 0, 255)
        elif classid == 22:                                 # Shoulder
            color = (255, 0, 0)
        elif classid == 23:                                 # Solar_plexus
            color = (252, 189, 107)
        elif classid == 24:                                 # Elbow
            color = (0, 255, 0)
        elif classid == 25:                                 # Wrist
            color = (0, 0, 255)
        elif classid == 26:                                 # Hand
            color = (0, 128, 0) if box.handedness == 0 else \
                    (255, 0, 255) if box.handedness == 1 else (0, 255, 0)
        elif classid == 29:                                 # Abdomen
            color = (0, 0, 255)
        elif classid == 30:                                 # Hip_joint
            color = (255, 0, 0)
        elif classid == 31:                                 # Knee
            color = (0, 0, 255)
        elif classid == 32:                                 # Ankle
            color = (255, 0, 0)
        elif classid == 33:                                 # Foot
            color = (250, 0, 136)

        JOINT_CLASSES = (21, 22, 23, 24, 25, 29, 30, 31, 32)

        # ---------- 画框 ----------
        if classid == 0 and box.gender == -1:               # 性别未知 -> 虚线
            gz.draw_dashed_rectangle(image=image, top_left=(box.x1, box.y1),
                                     bottom_right=(box.x2, box.y2), color=color,
                                     thickness=2, dash_length=10)
        elif classid == 7 and box.head_pose == -1:          # 头姿未知 -> 虚线
            gz.draw_dashed_rectangle(image=image, top_left=(box.x1, box.y1),
                                     bottom_right=(box.x2, box.y2), color=color,
                                     thickness=2, dash_length=10)
        elif classid == 26 and box.handedness == -1:        # 左右手未知 -> 虚线
            gz.draw_dashed_rectangle(image=image, top_left=(box.x1, box.y1),
                                     bottom_right=(box.x2, box.y2), color=color,
                                     thickness=2, dash_length=10)
        elif classid in JOINT_CLASSES:                      # 关节点
            if keypoint_mode in ('dot', 'both'):
                cv2.circle(image, (box.cx, box.cy), 4, (255, 255, 255), -1)
                cv2.circle(image, (box.cx, box.cy), 3, color, -1)
            if keypoint_mode in ('box', 'both'):
                cv2.rectangle(image, (box.x1, box.y1), (box.x2, box.y2), (255, 255, 255), 2)
                cv2.rectangle(image, (box.x1, box.y1), (box.x2, box.y2), color, 1)
        else:
            cv2.rectangle(image, (box.x1, box.y1), (box.x2, box.y2), (255, 255, 255), white_lw)
            cv2.rectangle(image, (box.x1, box.y1), (box.x2, box.y2), color, colored_lw)

        # ---------- Track ID ----------
        if show_track_id and classid == 0 and box.track_id > 0:
            text_x = max(box.x1 - 5, 0)
            text_y = box.y1 - 30
            if text_y < 20:
                text_y = min(box.y2 + 25, img_h - 10)
            cv2.putText(image, f'ID: {box.track_id}', (text_x, text_y),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (10, 10, 10), 2, cv2.LINE_AA)
            cv2.putText(image, f'ID: {box.track_id}', (text_x, text_y),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 1, cv2.LINE_AA)

        # ---------- 属性文字（年龄/性别/头姿）----------
        if show_attrs:
            gen_txt = {0: 'Adult', 1: 'Child'}.get(box.generation, '')
            gen_txt = '' if box.generation == -1 else gen_txt
            gender_txt = {0: 'M', 1: 'F'}.get(box.gender, '')
            gender_txt = '' if box.gender == -1 else gender_txt
            attr_txt = f'{gen_txt}({gender_txt})' if gender_txt else gen_txt
            if box.head_pose != -1:
                hp = gz.BOX_COLORS[box.head_pose][1]
                attr_txt = f'{attr_txt} {hp}' if attr_txt else hp
            if attr_txt.strip():
                tx = box.x1 if box.x1 + 50 < img_w else img_w - 50
                ty = box.y1 - 10 if box.y1 - 25 > 0 else 20
                cv2.putText(image, attr_txt, (tx, ty), cv2.FONT_HERSHEY_SIMPLEX,
                            0.7, (255, 255, 255), 2, cv2.LINE_AA)
                cv2.putText(image, attr_txt, (tx, ty), cv2.FONT_HERSHEY_SIMPLEX,
                            0.7, color, 1, cv2.LINE_AA)

            # 左右手 L/R
            hand_txt = {0: 'L', 1: 'R'}.get(box.handedness, '')
            hand_txt = '' if box.handedness == -1 else hand_txt
            if hand_txt:
                tx = box.x1 if box.x1 + 50 < img_w else img_w - 50
                ty = box.y1 - 10 if box.y1 - 25 > 0 else 20
                cv2.putText(image, hand_txt, (tx, ty), cv2.FONT_HERSHEY_SIMPLEX,
                            0.7, (255, 255, 255), 2, cv2.LINE_AA)
                cv2.putText(image, hand_txt, (tx, ty), cv2.FONT_HERSHEY_SIMPLEX,
                            0.7, color, 1, cv2.LINE_AA)

        # ---------- 头部距离（可选）----------
        if head_distance and classid == 7:
            if camera_fov > 90:
                focal = img_w / (camera_fov * (math.pi / 180))
            else:
                focal = img_w / (2 * math.tan((camera_fov / 2) * (math.pi / 180)))
            dist = (gz.AVERAGE_HEAD_WIDTH * focal) / max(1, abs(box.x2 - box.x1))
            cv2.putText(image, f'{dist:.3f} m', (box.x1 + 5, max(20, box.y1 + 20)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)
            cv2.putText(image, f'{dist:.3f} m', (box.x1 + 5, max(20, box.y1 + 20)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (10, 10, 10), 1, cv2.LINE_AA)

    # ---------- 骨架连线 ----------
    if show_bones:
        gz.draw_skeleton(image=image, boxes=boxes, color=(0, 255, 255),
                         max_dist_threshold=300)
    return image


# ---------------------------------------------------------------------------
# 统一渲染接口：处理层（attention_run）和 GUI（showModel）共用同一份实现
# ---------------------------------------------------------------------------
VIDEO_MODES = ('overlay', 'heatmap', 'gaze', 'mix')


def heat_layer(heat, heat_alpha=None):
    """把 HxW 浮点热力图 -> JET 彩色图（按自身最大值归一化）。空图返回全黑。"""
    if heat is None:
        return None
    heat = np.asarray(heat, dtype=np.float32)
    if heat.size == 0 or float(heat.max()) <= 1e-6:
        return None
    vis = np.clip(heat / float(heat.max()), 0.0, 1.0) * 255.0
    return cv2.applyColorMap(vis.astype(np.uint8), cv2.COLORMAP_JET)


def gaze_points(heatmaps, boxes, W, H):
    """每人热力图峰值 -> [(box, gx, gy), ...]（像素坐标），视线落点用。"""
    pts = []
    if heatmaps is None:
        return pts
    for i, box in enumerate(boxes):
        if i >= len(heatmaps):
            break
        ham = heatmaps[i]
        py, px = np.unravel_index(int(ham.argmax()), ham.shape)
        pts.append((box, float(px) / ham.shape[1] * W, float(py) / ham.shape[0] * H))
    return pts


def render_frame(frame, mode='overlay', heat=None, boxes=None, gaze_pts=None,
                 heat_alpha=0.45, annotate=True, bones=False, head_distance=False,
                 keypoint_mode='both'):
    """统一画面渲染（不改动传入的 frame）。

    mode:
        'overlay' : 原视频 + 热力图叠加 + 完整标注(部位框/关键点/属性/骨架)
        'gaze'    : 原视频 + 完整标注 + 视线落点与连线（不叠热力图）
        'mix'     : overlay + gaze —— 热力图 + 完整标注 + 视线落点一起叠
        'heatmap' : 纯热力图（不含原视频、不含标注）
    """
    img = frame.copy()

    if mode == 'heatmap':                      # 纯热力图，单独一张图
        layer = heat_layer(heat)
        return layer if layer is not None else np.zeros_like(img)

    if mode in ('overlay', 'mix'):
        layer = heat_layer(heat)
        if layer is not None:                  # 热力图为空时不叠，避免把画面压暗
            img = cv2.addWeighted(img, 1.0, layer, heat_alpha, 0.0)

    if annotate and boxes:
        draw_full_annotation(img, boxes, keypoint_mode=keypoint_mode,
                             show_bones=bones, head_distance=head_distance)

    if mode in ('gaze', 'mix') and gaze_pts:
        for bx, gx, gy in gaze_pts:
            cv2.circle(img, (int(gx), int(gy)), 8, (0, 0, 255), -1)
            cv2.line(img, (bx.cx, bx.cy), (int(gx), int(gy)), (0, 255, 255), 2)
    return img


# ---------------------------------------------------------------------------
# 主流程
# ---------------------------------------------------------------------------
def main():
    default_out_root = os.path.join(ROOT, '结果输出文件夹')

    default_det = resolve_suite_weight(
        OFFLINE_DIR, 'deimv2',
        preferred_names=(
            'deimv2_dinov3_x_wholebody34_680query_n_batch_640x640.onnx',
            'deimv2_dinov3_x_wholebody34_680query_640x640.onnx',
            'deimv2_dinov3_x_wholebody34_680query_n_batch.onnx',
            'deimv2_dinov3_x_wholebody34_1750query_640x640.onnx',
            'deimv2_hgnetv2_pico_wholebody34_340query_n_batch_640x640.onnx',
        ),
    )
    default_gaze = resolve_suite_weight(
        OFFLINE_DIR, 'gazelle',
        preferred_names=(
            'gazelle_dinov3_vits16plus_1x3x640x640_1xNx4.onnx',
            'gazelle_hgnetv2_pico_distill_1x3x640x640_1xNx4.onnx',
        ),
    )

    ap = argparse.ArgumentParser()
    ap.add_argument('--video', default=os.path.join(ROOT, 'sample.mp4'),
                    help='视频路径或文件名（默认根目录 sample.mp4；仅写文件名时自动到 视频素材/视频源/ 查找）')
    ap.add_argument('--detector', default=default_det)
    ap.add_argument('--gazelle', default=default_gaze)
    ap.add_argument('--ep', default='cuda', choices=['cuda', 'tensorrt', 'cpu'])
    ap.add_argument('--roi', default='',
                    help='ROI 文件路径（留空时自动按视频名读 视频素材/ROI标记/<视频名>.json；不存在则进入无 ROI 热点模式）')
    ap.add_argument('--no-roi', action='store_true',
                    help='强制忽略对应 ROI 文件，进入无 ROI 自动注意力最集中点/区域定位模式')
    ap.add_argument('--no-seg', action='store_true',
                    help='关闭 ROI 目标分割掩码（退回静态矩形框打分）')
    ap.add_argument('--no-annot', action='store_true',
                    help='不画原版 demo 的完整标注（部位框/关键点/属性文字）')
    ap.add_argument('--bones', action='store_true', help='额外画骨架连线')
    ap.add_argument('--head-dist', action='store_true', help='额外显示头部距离(m)')
    ap.add_argument('--decay', type=float, default=0.95,
                    help='累积热力图记忆系数，越大越平滑（1=纯累加）')
    ap.add_argument('--heatmap-alpha', type=float, default=0.45)
    ap.add_argument('--video-mode', default='overlay', choices=list(VIDEO_MODES),
                    help='overlay=热力图叠原视频(默认)；heatmap=纯热力图不含原视频；'
                         'gaze=原视频+头框+视线落点连线；'
                         'mix=overlay+gaze（热力图+完整标注+视线落点一起叠）')
    ap.add_argument('--heat-source', default='accum', choices=['accum', 'frame'],
                    help='accum=累积热力图(默认，随时间变稳)；frame=只用当前帧热力图')
    ap.add_argument('--out-root', default=default_out_root,
                    help='输出根目录（每次运行自动在其下新建 YYYYMMDD_HHMMSS 子文件夹）')
    ap.add_argument('--csv', default='',
                    help='留空则写入本次时间戳目录/gaze_log.csv')
    ap.add_argument('--out-video', default='',
                    help='留空则写入本次时间戳目录/video_<模式>.mp4')
    ap.add_argument('--out-heatmap', default='',
                    help='留空则写入本次时间戳目录/final_attention_heatmap.png')
    ap.add_argument('--no-video', action='store_true', help='不写视频文件')
    ap.add_argument('--no-show', action='store_true',
                    help='不显示同步多窗口（默认开启，按 q 或 ESC 退出）')
    ap.add_argument('--gaze-batch', type=int, default=4,
                    help='视线模型每次推理的人头数上限（默认 4）。'
                         '模型在 N>=5 时显存需求暴涨、单帧会慢 30 倍，不建议调大')
    ap.add_argument('--max-frames', type=int, default=0)
    args = ap.parse_args()

    video_path = resolve_video_path(args.video)

    # 1) 每次运行在结果输出文件夹新建「日期+时间」专属目录（YYYYMMDD_HHMMSS）
    out_dir = vw.make_timestamp_dir(args.out_root)
    out_csv = args.csv or os.path.join(out_dir, 'gaze_log.csv')
    out_video = args.out_video or os.path.join(out_dir, f'video_{args.video_mode}.mp4')
    out_heatmap = args.out_heatmap or os.path.join(out_dir, 'final_attention_heatmap.png')
    show = not args.no_show

    # 2) 运行前按视频名自动查找专属 ROI 文件（0 个 / 1 个 / 多个）
    roi_file = '' if args.no_roi else resolve_roi_path(args.roi or None, video=video_path, for_write=False)
    rois = {} if args.no_roi else load_rois(roi_file)
    n_roi = len(rois)
    scorer = AttentionScorer(rois) if n_roi > 0 else None
    use_seg = (not args.no_seg) and (n_roi > 0)

    if n_roi == 0:
        scene_desc = '未标 ROI -> 自动定位当前注意力最集中点/区域（2 个同步窗口）'
    elif n_roi == 1:
        scene_desc = f'单 ROI「{scorer.names[0]}」-> 另开实时折线窗口（3 个同步窗口）'
    else:
        scene_desc = f'多 ROI（{n_roi} 个目标）-> 另开多色折线 + 累计排名窗口（4 个同步窗口）'

    print('=' * 66)
    print(f'本次输出目录 : {out_dir}')
    print(f'输入视频     : {video_path}')
    print(f'ROI 文件     : {roi_file if (roi_file and n_roi > 0) else "（无对应标注，进入无 ROI 模式）"}')
    print(f'运行模式     : {scene_desc}')
    print(f'渲染视图     : {args.video_mode}')
    print(f'检测模型     : {args.detector}')
    print(f'视线模型     : {args.gazelle}')

    providers = build_providers(args.ep)
    print('ExecutionProviders:', [p if isinstance(p, str) else p[0] for p in providers])

    detector = gz.DEIMv2(runtime='onnx', model_path=args.detector, providers=providers)
    gpu_guard.assert_gpu_or_exit(args.ep, detector._interpreter.get_providers(),
                                 args.detector)
    gaze = gz.GazelleHeatmapONNX(model_path=args.gazelle, providers=providers)
    if not gaze.is_ready():
        print('视线模型加载失败，退出')
        return
    tracker = gz.SimpleSortTracker()

    segmenter = None
    if use_seg:
        sam_path = default_sam_path('offline')
        segmenter = ROISegmenter(ep=args.ep, model_path=sam_path)
        backend_name = segmenter.load()
        segmenter.reset_targets(rois)
        print(f'目标分割     : 开（{backend_name}，按动态物体掩码计分）')
    elif n_roi > 0:
        print('目标分割     : 关（--no-seg，按静态矩形框计分）')
    print('=' * 66, flush=True)

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print('打不开视频：', video_path)
        return
    W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    print(f'视频: {W}x{H} @{fps:.1f}fps, 共 {int(cap.get(cv2.CAP_PROP_FRAME_COUNT))} 帧')

    rec = None if args.no_video else vw.MultiVideoRecorder(out_dir, fps=fps)

    wins = vw.MultiWindowManager(
        W, H, mode=args.video_mode, n_rois=n_roi, enabled=show)

    accum_heat = np.zeros((H, W), dtype=np.float32)
    frame_heat = []
    people_per_frame = []
    ms_per_frame = []
    hotspot_rows = []

    csv_f = open(out_csv, 'w', newline='', encoding='utf-8-sig')
    cw = csv.writer(csv_f)
    cw.writerow(['frame', 'track_id', 'head_pose', 'head_x1', 'head_y1',
                 'head_x2', 'head_y2', 'gaze_x', 'gaze_y', 'gaze_nx', 'gaze_ny'])

    frame_idx = 0
    try:
        while True:
            if args.max_frames and frame_idx >= args.max_frames:
                break
            ok, frame = cap.read()
            if not ok:
                break
            frame_idx += 1

            t_start = time.perf_counter()
            boxes = detector(
                image=frame,
                disable_generation_identification_mode=True,
                disable_gender_identification_mode=True,
                disable_left_and_right_hand_identification_mode=True,
                disable_headpose_identification_mode=False,
            )
            heads = [b for b in boxes if b.classid == HEAD_CLASSID]
            tracker.update(heads)

            hm_parts = []
            valid_boxes = []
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

            # 动态 ROI 目标跟踪与掩码分割（与跨端实时演示一致）
            roi_masks, roi_visible = {}, {}
            if segmenter is not None and scorer is not None:
                roi_masks, roi_visible = segmenter.track_and_segment(frame)
                scorer.set_masks(roi_masks, strict=True)

            n_heads = 0
            agg = np.zeros((H, W), dtype=np.float32)
            gaze_pts = []
            if heatmaps is not None and len(valid_boxes) > 0:
                n_heads = len(valid_boxes)
                for i in range(n_heads):
                    agg += cv2.resize(heatmaps[i], (W, H),
                                      interpolation=cv2.INTER_LINEAR)

                accum_heat = args.decay * accum_heat + (1.0 - args.decay) * agg

                agg64 = np.zeros((HM_SIZE, HM_SIZE), dtype=np.float32)
                for i in range(n_heads):
                    agg64 += cv2.resize(heatmaps[i], (HM_SIZE, HM_SIZE),
                                        interpolation=cv2.INTER_LINEAR)
                frame_heat.append(agg64.astype(np.float16))

                gaze_pts = gaze_points(heatmaps, valid_boxes, W, H)
                for box, gx, gy in gaze_pts:
                    cw.writerow([frame_idx, box.track_id, box.head_pose,
                                 box.x1, box.y1, box.x2, box.y2,
                                 round(gx, 1), round(gy, 1),
                                 round(gx / W, 5), round(gy / H, 5)])

            # 实时打分（画面人数为 0 的帧不计入统计）
            if scorer is not None:
                if n_heads > 0:
                    scorer.update(agg)
                else:
                    scorer.last = {n: 0.0 for n in scorer.names}
                    scorer.last_counted = False
                if scorer.last_counted:
                    people_per_frame.append(n_heads)

            elapsed_ms = (time.perf_counter() - t_start) * 1000.0
            ms_per_frame.append(elapsed_ms)

            # ---------- 可视化（同步多窗口 + 全部窗口录制为独立 mp4）----------
            if rec is not None or show:
                src = accum_heat if args.heat_source == 'accum' else (agg if n_heads > 0 else None)
                out_frame = render_frame(
                    frame, mode=args.video_mode, heat=src, boxes=boxes,
                    gaze_pts=gaze_pts, heat_alpha=args.heatmap_alpha,
                    annotate=not args.no_annot, bones=args.bones,
                    head_distance=args.head_dist)

                # 按 ROI 情况叠加：无 ROI 标最集中点/区；有 ROI 叠加物体分割掩码
                if n_roi == 0:
                    hot_heat = agg if n_heads > 0 else (accum_heat if accum_heat.max() > 1e-6 else None)
                    out_frame, hs = vw.draw_attention_hotspot(
                        out_frame, hot_heat, put_texts_fn=put_texts)
                    if hs is not None:
                        hotspot_rows.append([
                            frame_idx, hs['x'], hs['y'], hs['nx'], hs['ny'], hs['val']])
                elif use_seg and roi_masks:
                    out_frame = draw_roi_masks(
                        out_frame, roi_masks, names=list(rois.keys()),
                        alpha=0.28, put_texts_fn=put_texts)

                ms_txt = f'{elapsed_ms:.1f} ms'
                cv2.putText(out_frame, ms_txt, (10, 32), cv2.FONT_HERSHEY_SIMPLEX,
                            0.8, (255, 255, 255), 3, cv2.LINE_AA)
                cv2.putText(out_frame, ms_txt, (10, 32), cv2.FONT_HERSHEY_SIMPLEX,
                            0.8, (0, 0, 255), 1, cv2.LINE_AA)

                curve_img, rank_img = wins.render_side_windows(
                    scorer=scorer, roi_visible=roi_visible,
                    put_texts_fn=put_texts, ms=elapsed_ms)

                if rec is not None:
                    rec.write('original.mp4', frame)
                    rec.write_path(out_video, out_frame)
                    if curve_img is not None:
                        rec.write('live_curve.mp4', curve_img)
                    if rank_img is not None:
                        rec.write('attention_ranking.mp4', rank_img)
                if show:
                    if not wins.show_sync(
                        frame, out_frame, curve_img=curve_img, rank_img=rank_img
                    ):
                        print('  用户退出预览')
                        break

            if frame_idx % 50 == 0:
                print(f'  已处理 {frame_idx} 帧, 人数 {n_heads}, {elapsed_ms:.0f} ms/帧', flush=True)
    finally:
        cap.release()
        if rec is not None:
            rec.release()
        wins.close()
        csv_f.close()

    # ---------- 最终累积热力图 ----------
    if accum_heat.max() > 1e-6:
        norm = (accum_heat / accum_heat.max() * 255).astype(np.uint8)
        colored = cv2.applyColorMap(norm, cv2.COLORMAP_JET)
        imwrite_unicode(out_heatmap, colored)
        cap2 = cv2.VideoCapture(video_path)
        ok2, base = cap2.read()
        cap2.release()
        if ok2:
            base = cv2.resize(base, (W, H))
            over = cv2.addWeighted(base, 1.0, colored, args.heatmap_alpha, 0.0)
            imwrite_unicode(os.path.join(out_dir, 'final_attention_heatmap_overlay.png'), over)

    # ---------- 每帧热力图存 npy ----------
    if frame_heat:
        heat_npy = os.path.join(out_dir, 'heatmaps.npy')
        np.save(heat_npy, np.stack(frame_heat))
        print(f'\n热力图数组 -> {heat_npy}  shape={np.stack(frame_heat).shape}')

    # ---------- 无 ROI 时写出热点轨迹 CSV；有 ROI 时直接导出得分 Excel 与曲线图 ----------
    if n_roi == 0 and hotspot_rows:
        hs_csv = os.path.join(out_dir, 'hotspots.csv')
        with open(hs_csv, 'w', newline='', encoding='utf-8-sig') as hf:
            hw = csv.writer(hf)
            hw.writerow(['frame', 'hotspot_x', 'hotspot_y', 'hotspot_nx', 'hotspot_ny', 'peak_val'])
            hw.writerows(hotspot_rows)
        print(f'  聚焦热点 -> {hs_csv}')

    if scorer is not None and scorer.history:
        xlsx = os.path.join(out_dir, '得分.xlsx')
        try:
            vw.export_scores_xlsx(
                xlsx, scorer, video=str(video_path),
                roi_file=str(roi_file or ''),
                people=people_per_frame, ms_list=ms_per_frame,
                extra={
                    '视频': str(video_path),
                    'ROI 文件': str(roi_file or ''),
                    '场景': '课堂注意力评估' if scorer.mode == 'classroom' else '展馆艺术品关注度排行',
                    '目标': '、'.join(scorer.names),
                    '有效帧数': scorer.n_frames,
                    '渲染模式': args.video_mode,
                    '目标分割': segmenter.backend_name if segmenter is not None else '关闭（矩形框）',
                    '检测模型': os.path.basename(args.detector),
                    '视线模型': os.path.basename(args.gazelle),
                    '平均每帧耗时(ms)': round(float(np.mean(ms_per_frame)), 1) if ms_per_frame else '',
                    '导出时间': time.strftime('%Y-%m-%d %H:%M:%S'),
                })
            print(f'  得分报表 -> {xlsx}')
        except Exception as exc:
            print(f'  [警告] Excel 导出失败: {exc}')
        try:
            png = vw.save_score_curve_png(
                os.path.join(out_dir, '得分曲线.png'),
                scorer, str(video_path), put_texts_fn=put_texts, use_mask=use_seg)
            if png:
                print(f'  得分曲线 -> {png}')
        except Exception as exc:
            print(f'  [警告] 曲线图生成失败: {exc}')

    print(f'\n处理完成: 共 {frame_idx} 帧，全部产物已归档至 -> {out_dir}')
    print(f'  明细数据 -> {out_csv}')
    print(f'  热力图   -> {out_heatmap}')
    if rec is not None and rec.paths:
        for vp in rec.paths:
            print(f'  窗口录像 -> {vp}')


if __name__ == '__main__':
    main()
