# -*- coding: utf-8 -*-
"""第 4 步：多窗口同步实时可视化 GUI（桌面版）

默认调用 `模型参数/实时演示组合/`（DEIMv2-S + Gazelle-M + MobileSAM）。

独立同步窗口布局（原视频与推理视频分离，不再把排行榜嵌在视频顶栏）：
  - 窗口 1（Original Video）   : 原视频（干净画面，不画固定 ROI 矩形框）
  - 窗口 2（Inference [mode]） : 推理结果（overlay / gaze / mix）：
        * 未标 ROI（0 个） -> 自动定位并标出当前帧注意力最集中的点与核心区域
        * 已标 ROI（≥1 个）-> 叠加实时跟踪的物体分割掩码、轮廓与中文名称
  - 窗口 3（Live Score Curve） : 标了 ≥1 个 ROI 时另开独立窗口，实时绘制单条或多条彩色折线
  - 窗口 4（Attention Ranking）: 标了 ≥2 个 ROI 时再开独立窗口，实时渲染累计注意力排名（支持滚轮/↑↓翻页）

每次运行自动在 结果输出文件夹/ 下生成「日期+时间」专属文件夹（YYYYMMDD_HHMMSS），
将所有活动窗口均以独立 mp4 归档（original.mp4 / video_<mode>.mp4 / live_curve.mp4 / attention_ranking.mp4），
同时保存 得分.xlsx、得分曲线.png（无 ROI 时为 hotspots.csv）。

用法：
    python showModel.py                             # 默认用 sample.mp4 + 实时演示组合
    python showModel.py --video 0                   # 接本机摄像头实时运行
    python showModel.py --right-mode overlay        # 切换推理视图：mix / overlay / gaze
    python showModel.py --no-roi                    # 忽略 roi.json，进入无 ROI 聚焦热点模式
    python showModel.py --mark                      # 运行前先弹窗重新标定 ROI
"""
import argparse
import atexit
import csv
import os
import sys
import time

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
WEB_DIR = os.path.join(ROOT, 'web跨端实时演示子项目')
GZ_DIR = os.path.join(ROOT, '模型参数', 'gazelle-dinov3')
if not os.path.isdir(GZ_DIR):
    GZ_DIR = os.path.join(ROOT, 'gazelle-dinov3')
OUT_ROOT = os.path.join(ROOT, '结果输出文件夹')
for _p in (GZ_DIR, WEB_DIR):
    if os.path.isdir(_p) and _p not in sys.path:
        sys.path.insert(0, _p)

import attention_run as ar                        # noqa: E402  复用处理层
from calculate import (                           # noqa: E402
    AttentionScorer,
    load_rois,
    resolve_roi_path,
    resolve_video_path,
)
import gpu_guard                                  # noqa: E402  GPU 后端校验
from roi_segmenter import (                       # noqa: E402  动态目标跟踪与掩码分割
    ROISegmenter,
    default_sam_path,
    draw_roi_masks,
)
from run import mark_rois                         # noqa: E402
import viz_windows as vw                          # noqa: E402  多窗口同步管理器与多路录像


def main():
    default_det = ar.resolve_suite_weight(
        ar.REALTIME_DIR, 'deimv2',
        preferred_names=(
            'deimv2_dinov3_s_wholebody34_1750query_n_batch_640x640.onnx',
            'deimv2_dinov3_s_wholebody34_1750query_640x640.onnx',
            'deimv2_hgnetv2_pico_wholebody34_340query_n_batch_640x640.onnx',
        ),
    )
    default_gaze = ar.resolve_suite_weight(
        ar.REALTIME_DIR, 'gazelle',
        preferred_names=(
            'gazelle_dinov3_vit_tinyplus_1x3x640x640_1xNx4.onnx',
            'gazelle_hgnetv2_pico_distill_1x3x640x640_1xNx4.onnx',
        ),
    )

    ap = argparse.ArgumentParser()
    ap.add_argument('--video', default=os.path.join(ROOT, 'sample.mp4'),
                    help='视频路径/文件名或摄像头编号（仅写文件名时自动到 视频素材/视频源/ 查找）')
    ap.add_argument('--detector', default=default_det,
                    help='检测模型 ONNX 路径（默认 模型参数/实时演示组合）')
    ap.add_argument('--gazelle', default=default_gaze,
                    help='视线模型 ONNX 路径（默认 模型参数/实时演示组合）')
    ap.add_argument('--ep', default='cuda', choices=['cuda', 'tensorrt', 'cpu'])
    ap.add_argument('--right-mode', '--video-mode', dest='mode', default='mix',
                    choices=['mix', 'overlay', 'gaze'],
                    help='推理视图模式：mix(默认) / overlay / gaze')
    ap.add_argument('--roi', default='',
                    help='ROI 文件路径（留空时自动按视频名读 视频素材/ROI标记/<视频名>.json；不存在则进入无 ROI 模式）')
    ap.add_argument('--no-roi', action='store_true',
                    help='忽略对应 ROI 文件，进入无 ROI 自动定位当前注意力最集中点/区域模式')
    ap.add_argument('--mark', action='store_true',
                    help='启动前先弹窗标定当前视频的 ROI（自动保存到 视频素材/ROI标记/<视频名>.json）')
    ap.add_argument('--clear', action='store_true',
                    help='配合 --mark 使用：先清空当前视频的旧 ROI 再重新标')
    ap.add_argument('--no-seg', action='store_true',
                    help='关闭 ROI 目标分割掩码（退回静态矩形框计分）')
    ap.add_argument('--gaze-batch', type=int, default=4,
                    help='视线模型每批人头数（不建议调大）')
    ap.add_argument('--heatmap-alpha', type=float, default=0.45)
    ap.add_argument('--decay', type=float, default=0.95)
    ap.add_argument('--max-frames', type=int, default=0)
    ap.add_argument('--no-record', action='store_true',
                    help='不录视频（仅导出报表/曲线）')
    ap.add_argument('--out-root', default=OUT_ROOT,
                    help='运行结果根目录（每次自动在其下新建 YYYYMMDD_HHMMSS 文件夹）')
    ap.add_argument('--no-show', action='store_true',
                    help='无窗口后台运行（仅录像与导出）')
    args = ap.parse_args()

    # 支持视频文件（含仅写文件名自动定位 视频素材/视频源/）与摄像头编号（--video 0）
    video_raw = str(args.video).strip()
    src = int(video_raw) if video_raw.isdigit() else resolve_video_path(video_raw)

    # 1) 运行前按视频名自动查找/标定专属 ROI 文件（0 / 1 / >=2）
    if args.mark and not args.no_roi:
        mark_rois(src, clear=args.clear, roi_path=args.roi or None)
    roi_file = '' if args.no_roi else resolve_roi_path(args.roi or None, video=src, for_write=False)
    rois = {} if args.no_roi else load_rois(roi_file)
    n_roi = len(rois)
    scorer = AttentionScorer(rois) if n_roi > 0 else None
    use_seg = (not args.no_seg) and (n_roi > 0)

    if n_roi == 0:
        mode_cn = '无 ROI 自动聚焦热点模式（2 个同步窗口）'
    elif n_roi == 1:
        mode_cn = f'课堂注意力评估「{scorer.names[0]}」（3 个同步窗口：原视频 + 推理 + 实时折线）'
    else:
        mode_cn = f'展馆艺术品关注度排行（{n_roi} 个目标，4 个同步窗口：原视频 + 推理 + 多色折线 + 累计排行）'

    # 2) 本次运行专属「日期+时间」归档文件夹：结果输出文件夹/YYYYMMDD_HHMMSS/
    run_dir = vw.make_timestamp_dir(args.out_root)
    print('=' * 66)
    print(f'本次输出目录 : {run_dir}')
    print(f'输入视频源   : {src}')
    print(f'ROI 文件     : {roi_file if (roi_file and n_roi > 0) else "（无对应标注，进入无 ROI 模式）"}')
    print(f'场景判定     : {mode_cn}')
    print(f'推理视图     : {args.mode}')
    print(f'检测模型     : {args.detector}')
    print(f'视线模型     : {args.gazelle}')

    providers = ar.build_providers(args.ep)
    detector = ar.gz.DEIMv2(
        runtime='onnx', model_path=args.detector, providers=providers)
    gpu_guard.assert_gpu_or_exit(
        args.ep, detector._interpreter.get_providers(), args.detector)
    gaze = ar.gz.GazelleHeatmapONNX(
        model_path=args.gazelle, providers=providers)
    if not gaze.is_ready():
        print('视线模型加载失败')
        return
    tracker = ar.gz.SimpleSortTracker()

    segmenter = None
    if use_seg:
        sam_path = default_sam_path('realtime')
        segmenter = ROISegmenter(ep=args.ep, model_path=sam_path)
        backend_name = segmenter.load()
        segmenter.reset_targets(rois)
        print(f'目标分割     : 开（{backend_name}，动态跟踪物体掩码并按掩码计分）')
    elif n_roi > 0:
        print('目标分割     : 关（--no-seg，按静态矩形框计分）')
    print('=' * 66, flush=True)

    cap = cv2.VideoCapture(src)
    if not cap.isOpened():
        print('打不开视频源:', args.video)
        return
    W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0

    rec = None if args.no_record else vw.MultiVideoRecorder(run_dir, fps=fps)
    wins = vw.MultiWindowManager(
        W, H, mode=args.mode, n_rois=n_roi, enabled=not args.no_show)

    people_per_frame, ms_per_frame = [], []
    hotspot_rows = []
    runner_state = {'done': False}

    def _save_outputs():
        """收尾（幂等）：正常结束与 Ctrl+C 中断均保存已产出文件。"""
        if runner_state['done']:
            return
        runner_state['done'] = True
        if rec is not None:
            rec.release()
            for vp in rec.paths:
                print(f'窗口录像 MP4   -> {vp}')
        wins.close()

        if n_roi == 0 and hotspot_rows:
            hs_csv = os.path.join(run_dir, 'hotspots.csv')
            try:
                with open(hs_csv, 'w', newline='', encoding='utf-8-sig') as hf:
                    hw = csv.writer(hf)
                    hw.writerow(['frame', 'hotspot_x', 'hotspot_y',
                                 'hotspot_nx', 'hotspot_ny', 'peak_val'])
                    hw.writerows(hotspot_rows)
                print(f'聚焦热点 CSV   -> {hs_csv}')
            except Exception as exc:
                print(f'[警告] 热点 CSV 导出失败: {exc}')

        if scorer is not None and scorer.history:
            xlsx = os.path.join(run_dir, '得分.xlsx')
            try:
                vw.export_scores_xlsx(
                    xlsx, scorer, video=str(src),
                    roi_file=str(roi_file or ''),
                    people=people_per_frame, ms_list=ms_per_frame,
                    extra={
                        '视频': str(src),
                        'ROI 文件': str(roi_file or ''),
                        '场景': mode_cn,
                        '目标': '、'.join(scorer.names),
                        '有效帧数': scorer.n_frames,
                        '渲染模式': args.mode,
                        '目标分割': segmenter.backend_name if segmenter is not None else '关闭（矩形框）',
                        '检测模型': os.path.basename(args.detector),
                        '视线模型': os.path.basename(args.gazelle),
                        'heatmap-alpha': args.heatmap_alpha,
                        'decay': args.decay,
                        'gaze-batch': args.gaze_batch,
                        '平均每帧耗时(ms)': round(float(np.mean(ms_per_frame)), 1)
                        if ms_per_frame else '',
                        '导出时间': time.strftime('%Y-%m-%d %H:%M:%S'),
                    })
                print(f'得分 Excel     -> {xlsx}')
            except Exception as exc:
                print(f'[警告] Excel 导出失败: {exc}')
            try:
                png = vw.save_score_curve_png(
                    os.path.join(run_dir, '得分曲线.png'),
                    scorer, str(src), put_texts_fn=ar.put_texts,
                    use_mask=use_seg)
                if png:
                    print(f'得分曲线 PNG   -> {png}')
            except Exception as exc:
                print(f'[警告] 曲线图生成失败: {exc}')

    atexit.register(_save_outputs)

    accum = np.zeros((H, W), dtype=np.float32)
    frame_idx = 0
    print('\n按 q / ESC 或关闭任意主视频窗口退出\n', flush=True)

    try:
        while True:
            if args.max_frames and frame_idx >= args.max_frames:
                break
            ok, frame = cap.read()
            if not ok:
                print('视频播放完毕')
                break
            frame_idx += 1

            t0 = time.perf_counter()

            # ---- 1) 人头检测 + 视线热力图 ----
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

            # ---- 2) 动态 ROI 物体跟踪与掩码分割 ----
            roi_masks, roi_visible = {}, {}
            if segmenter is not None and scorer is not None:
                roi_masks, roi_visible = segmenter.track_and_segment(frame)
                scorer.set_masks(roi_masks, strict=True)

            # ---- 3) 全员热力图聚合 + 实时打分（画面无人帧不计入统计）----
            agg = np.zeros((H, W), dtype=np.float32)
            if heatmaps is not None and len(valid_boxes) > 0:
                for i in range(len(valid_boxes)):
                    agg += cv2.resize(heatmaps[i], (W, H), interpolation=cv2.INTER_LINEAR)
            accum = args.decay * accum + (1.0 - args.decay) * agg

            if scorer is not None:
                if len(valid_boxes) > 0:
                    scorer.update(agg)
                else:
                    scorer.last = {n: 0.0 for n in scorer.names}
                    scorer.last_counted = False
                if scorer.last_counted:
                    people_per_frame.append(len(valid_boxes))

            # ---- 4) 推理画面渲染 + 热点/物体掩码叠加 ----
            gaze_pts = ar.gaze_points(heatmaps, valid_boxes, W, H)
            infer_frame = ar.render_frame(
                frame, mode=args.mode, heat=accum, boxes=boxes,
                gaze_pts=gaze_pts, heat_alpha=args.heatmap_alpha,
                annotate=True, bones=True, head_distance=True)

            if n_roi == 0:
                hot_heat = agg if len(valid_boxes) > 0 else (accum if accum.max() > 1e-6 else None)
                infer_frame, hs = vw.draw_attention_hotspot(
                    infer_frame, hot_heat, put_texts_fn=ar.put_texts)
                if hs is not None:
                    hotspot_rows.append([
                        frame_idx, hs['x'], hs['y'], hs['nx'], hs['ny'], hs['val']])
            elif use_seg and roi_masks:
                infer_frame = draw_roi_masks(
                    infer_frame, roi_masks, names=list(rois.keys()),
                    alpha=0.28, put_texts_fn=ar.put_texts)

            last_ms = (time.perf_counter() - t0) * 1000.0
            ms_per_frame.append(last_ms)

            ms_txt = f'LIVE  {last_ms:.0f} ms'
            cv2.putText(infer_frame, ms_txt, (10, 32), cv2.FONT_HERSHEY_SIMPLEX,
                        0.8, (255, 255, 255), 3, cv2.LINE_AA)
            cv2.putText(infer_frame, ms_txt, (10, 32), cv2.FONT_HERSHEY_SIMPLEX,
                        0.8, (0, 0, 255), 1, cv2.LINE_AA)

            # ---- 5) 渲染折线/排名侧窗，并将全部活动窗口录制为独立 mp4 ----
            curve_img, rank_img = wins.render_side_windows(
                scorer=scorer, roi_visible=roi_visible,
                put_texts_fn=ar.put_texts, ms=last_ms)

            if rec is not None:
                rec.write('original.mp4', frame)
                rec.write(f'video_{args.mode}.mp4', infer_frame)
                if curve_img is not None:
                    rec.write('live_curve.mp4', curve_img)
                if rank_img is not None:
                    rec.write('attention_ranking.mp4', rank_img)

            if frame_idx % 30 == 0:
                print(f'  已处理 {frame_idx} 帧, 人数 {len(valid_boxes)}, '
                      f'{last_ms:.0f} ms/帧', flush=True)

            # ---- 6) 多窗口严格同帧同步显示 ----
            if not wins.show_sync(
                frame, infer_frame, curve_img=curve_img, rank_img=rank_img
            ):
                break
    finally:
        cap.release()
        _save_outputs()

    # 最终成绩汇总打印
    print('\n' + '=' * 66)
    print(f'运行完成: 共处理 {frame_idx} 帧，归档目录 -> {run_dir}')
    if scorer is not None:
        if scorer.mode == 'classroom':
            print(f'  焦点区        : {scorer.names[0]}')
            print(f'  有效计分帧数  : {scorer.n_frames}')
            print(f'  本节课得分    : Score_class = {scorer.class_score():.4f}')
        else:
            print(f'  {"名次":<5}{"艺术品":<14}{"归一化得分":>12}{"平均得分":>12}')
            print('  ' + '-' * 46)
            for i, (name, v) in enumerate(scorer.ranking(), 1):
                print(f'  #{i:<4}{name:<14}{v:>12.4f}{scorer.average(name):>12.4f}')
    print('=' * 66)


if __name__ == '__main__':
    main()
