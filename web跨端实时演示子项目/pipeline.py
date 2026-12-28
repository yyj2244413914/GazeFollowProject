# -*- coding: utf-8 -*-
"""实时推理管线（方案 B 的核心：复用现有 gazelle-dinov3 处理层 + 业务统计层打分）

实时链路（与 业务统计层/showModel.py 每帧流程完全一致）：
    JPEG 帧 -> DEIMv2 全身检测 -> 人头分批 Gazelle 视线热力图 -> 全员热力图
            -> AttentionScorer 按 ROI 实时打分
            -> attention_run.render_frame(mix) 渲染 -> JPEG 回传网页右栏

复用点：
    gazelle-dinov3/demo_deimv2_onnx_wholebody34_with_edges.py   检测器/视线模型/跟踪器
    业务统计层/attention_run.py                                统一渲染接口 render_frame()
    业务统计层/calculate.py                                     ROI 实时打分 AttentionScorer
"""
import os
import sys
import time

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
MODEL_ROOT = os.path.join(ROOT, '模型参数')
REALTIME_DIR = os.path.join(MODEL_ROOT, '实时演示组合')
GZ_DIR = os.path.join(MODEL_ROOT, 'gazelle-dinov3')
if not os.path.isdir(GZ_DIR):
    GZ_DIR = os.path.join(ROOT, 'gazelle-dinov3')
BIZ_DIR = os.path.join(ROOT, '业务统计层')
for _p in (GZ_DIR, BIZ_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import attention_run as ar                        # noqa: E402  处理层
from calculate import AttentionScorer             # noqa: E402  统计层
import gpu_guard                                  # noqa: E402  GPU 后端校验
import viz_windows as vw                          # noqa: E402  无 ROI 注意力最集中点/区定位
from roi_segmenter import ROISegmenter, draw_roi_masks  # noqa: E402  ROI 物体分割

HEAD_CLASSID = ar.HEAD_CLASSID


def _pick_weight(suite_dir, fallback_dir, prefix, preferred_names=()):
    """按优先级从目标组合目录中定位 ONNX 权重，缺失时回落原目录。"""
    for base in (suite_dir, fallback_dir):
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


class LivePipeline:
    """推理管线单例：模型只加载一份，多个页面会话共用（GPU 天然串行）。

    丢帧策略：收帧线程只保留最新一帧（实时系统的标准做法），
    推理来不及就跳过旧帧，端到端延迟封顶在"一帧推理时间"附近。
    """

    def __init__(self, ep='cuda', detector=None, gazelle=None,
                 gaze_batch=4, decay=0.95, heat_alpha=0.45,
                 right_mode='mix'):
        self.ep = ep
        self.actual_ep = ep
        self.detector_path = detector or _pick_weight(
            REALTIME_DIR, GZ_DIR, 'deimv2',
            preferred_names=(
                'deimv2_dinov3_s_wholebody34_1750query_n_batch_640x640.onnx',
                'deimv2_dinov3_s_wholebody34_1750query_640x640.onnx',
                'deimv2_hgnetv2_pico_wholebody34_340query_n_batch_640x640.onnx',
            ),
        )
        self.gazelle_path = gazelle or _pick_weight(
            REALTIME_DIR, GZ_DIR, 'gazelle',
            preferred_names=(
                'gazelle_dinov3_vit_tinyplus_1x3x640x640_1xNx4.onnx',
                'gazelle_hgnetv2_pico_distill_1x3x640x640_1xNx4.onnx',
            ),
        )
        self.gaze_batch = int(gaze_batch)
        self.decay = float(decay)
        self.heat_alpha = float(heat_alpha)
        self.right_mode = right_mode
        self.ready = False
        self.ready_msg = '未加载'
        self.detector = None
        self.gaze = None
        self.tracker = None
        self.accum = None
        self.scorer = None
        self.rois = {}
        self.segmenter = ROISegmenter(ep=ep)
        self.enable_seg = True                      # 开启后逐帧实时跟踪并分割每个 ROI 物体，离画即消失
        self.roi_masks = {}                         # {name: HxW bool | None}
        self.roi_visible = {}                       # {name: bool}
        self._ema_ms = 0.0
        self.n_processed = 0

    # ------------------------------------------------------------------
    # 生命周期
    # ------------------------------------------------------------------
    def load(self):
        """加载两个 ONNX 模型。失败抛异常并给出提示。"""
        try:
            print(f'[推理] 加载检测模型：{self.detector_path}', flush=True)
            print(f'[推理] 加载视线模型：{self.gazelle_path}', flush=True)
            providers = ar.build_providers(self.ep)
            self.detector = ar.gz.DEIMv2(
                runtime='onnx', model_path=self.detector_path,
                providers=providers)
            self.gaze = ar.gz.GazelleHeatmapONNX(
                model_path=self.gazelle_path, providers=providers)
            if not self.gaze.is_ready():
                raise RuntimeError(f'视线模型加载失败: {self.gazelle_path}')
            gpu_guard.assert_gpu_or_raise(
                self.ep, self.detector._interpreter.get_providers(),
                self.detector_path)
            self.tracker = ar.gz.SimpleSortTracker()
            try:
                self.actual_ep = '+'.join(self.detector._interpreter.get_providers())
            except Exception:                       # noqa: BLE001
                self.actual_ep = self.ep
            self.segmenter.load()
            self.ready = True
            self.ready_msg = f'就绪（{self.actual_ep}）'
        except Exception as exc:                    # noqa: BLE001
            self.ready_msg = f'模型加载失败: {exc}'
            raise

    def set_rois(self, rois):
        """网页标注好 ROI 后下发：{name: {'box': [x1,y1,x2,y2] 归一化坐标}}。

        返回场景：'classroom'（1 个框）/ 'museum'（>=2 个框）/ None（无框）。
        """
        self.rois = dict(rois or {})
        self.scorer = AttentionScorer(self.rois) if self.rois else None
        self.roi_masks = {}
        self.roi_visible = {}
        self.segmenter.reset_targets(self.rois)
        return self.scorer.mode if self.scorer else None

    def trigger_resegment(self):
        """手动触发下一帧按初始框重新学习目标外观并分割。"""
        if self.rois:
            self.segmenter.force_reinit()

    def set_seg_options(self, enable_seg=None, seg_interval=None):
        """切换实时物体跟踪与掩码分割开关。"""
        if enable_seg is not None:
            self.enable_seg = bool(enable_seg)
            if not self.enable_seg:
                self.roi_masks = {}
                self.roi_visible = {}
                if self.scorer is not None:
                    self.scorer.set_masks(None, strict=False)
            elif self.rois:
                self.segmenter.reset_targets(self.rois)

    def reset_scores(self):
        """重置累计分数（重新开始一节课/一个时段）。"""
        self.scorer = AttentionScorer(self.rois) if self.rois else None
        if self.scorer is not None and self.enable_seg:
            self.scorer.set_masks(self.roi_masks, strict=True)

    def reset_heat(self):
        """重置累积热力图（换场景时清掉旧画面残留）。"""
        if self.accum is not None:
            self.accum[:] = 0.0

    # ------------------------------------------------------------------
    # 每帧推理（流程与 showModel.py 第 1~4 步一致）
    # ------------------------------------------------------------------
    def process(self, frame_bgr):
        t0 = time.perf_counter()

        # ---- 1) 全身检测（部位框/关键点/属性/头姿）----
        boxes = self.detector(
            image=frame_bgr,
            disable_generation_identification_mode=True,
            disable_gender_identification_mode=True,
            disable_left_and_right_hand_identification_mode=True,
            disable_headpose_identification_mode=False,
        )
        heads = [b for b in boxes if b.classid == HEAD_CLASSID]
        self.tracker.update(heads)

        # ---- 2) 视线热力图：人头切成 <=gaze_batch 的小批（N>=5 会慢 30 倍）----
        hm_parts, valid_boxes = [], []
        for j in range(0, len(heads), self.gaze_batch):
            chunk = list(heads[j:j + self.gaze_batch])
            n_real = len(chunk)
            while len(chunk) < self.gaze_batch:
                chunk.append(chunk[0])              # 补齐到固定个数，保证 shape 一致
            hm_c, vb_c = self.gaze.run(frame_bgr, chunk)
            if hm_c is None or not vb_c:
                continue
            take = min(n_real, len(vb_c))
            hm_parts.append(hm_c[:take])
            valid_boxes.extend(vb_c[:take])
        heatmaps = np.concatenate(hm_parts, axis=0) if hm_parts else None

        h, w = frame_bgr.shape[:2]
        if self.accum is None or self.accum.shape[:2] != (h, w):
            self.accum = np.zeros((h, w), dtype=np.float32)

        # ---- 2.5) ROI 逐帧动态物体跟踪 + 实时掩码分割（离开画面自动消失）----
        if self.enable_seg and self.rois:
            self.roi_masks, self.roi_visible = self.segmenter.track_and_segment(frame_bgr)
            if self.scorer is not None:
                self.scorer.set_masks(self.roi_masks, strict=True)
        elif self.roi_masks or self.roi_visible:
            self.roi_masks = {}
            self.roi_visible = {}
            if self.scorer is not None:
                self.scorer.set_masks(None, strict=False)

        # ---- 3) 全员注意力热力图（每人热力图求和 + 指数移动平均累积）----
        if heatmaps is not None and valid_boxes:
            agg = np.zeros((h, w), dtype=np.float32)
            for i in range(len(valid_boxes)):
                agg += cv2.resize(heatmaps[i], (w, h),
                                  interpolation=cv2.INTER_LINEAR)
        else:
            agg = np.zeros((h, w), dtype=np.float32)
        self.accum = self.decay * self.accum + (1.0 - self.decay) * agg

        # ---- 4) 实时打分（严格复用 calculate.py 的公式；画面人数为 0 时不计入统计）----
        meta = {}
        if self.scorer is not None:
            if valid_boxes:
                realtime = self.scorer.update(agg)
                counted = bool(self.scorer.last_counted)
            else:
                self.scorer.last = {n: 0.0 for n in self.scorer.names}
                self.scorer.last_counted = False
                realtime = self.scorer.last
                counted = False
            meta.update({
                'mode': self.scorer.mode,
                'realtime': {k: float(v) for k, v in realtime.items()},
                'n_frames': self.scorer.n_frames,
                'counted': counted,
            })
            if self.scorer.mode == 'classroom':
                meta['class_score'] = float(self.scorer.class_score())
            else:
                meta['ranking'] = [[str(k), float(v)]
                                   for k, v in self.scorer.ranking()]
                meta['average'] = {k: float(self.scorer.average(k))
                                   for k in self.scorer.names}
                meta['normalized'] = {k: float(v)
                                      for k, v in self.scorer.normalized().items()}

        # ---- 5) 右栏画面 = mix（热力图 + 完整标注 + 骨架 + 头部距离 + 视线落点 + ROI 分割掩码 / 无 ROI 热点）----
        gaze_pts = ar.gaze_points(heatmaps, valid_boxes, w, h)
        right = ar.render_frame(
            frame_bgr, mode=self.right_mode, heat=self.accum, boxes=boxes,
            gaze_pts=gaze_pts, heat_alpha=self.heat_alpha, annotate=True,
            bones=True, head_distance=True)
        hotspot = None
        if not self.rois:
            hot_heat = agg if valid_boxes else (self.accum if self.accum.max() > 1e-6 else None)
            right, hotspot = vw.draw_attention_hotspot(
                right, hot_heat, put_texts_fn=ar.put_texts)
        elif self.enable_seg and self.roi_masks:
            right = draw_roi_masks(
                right, self.roi_masks, names=list(self.rois.keys()),
                alpha=0.28, put_texts_fn=ar.put_texts)

        ms = (time.perf_counter() - t0) * 1000.0
        self._ema_ms = ms if self._ema_ms <= 0 \
            else 0.9 * self._ema_ms + 0.1 * ms
        self.n_processed += 1
        meta.update({
            'ms': round(float(ms), 1),
            'ms_ema': round(float(self._ema_ms), 1),
            'n_heads': len(valid_boxes),
            'right_mode': self.right_mode,
            'seg_backend': self.segmenter.backend_name if self.enable_seg else 'off',
            'roi_visible': dict(self.roi_visible) if self.enable_seg else {},
            'hotspot': {'x': hotspot['x'], 'y': hotspot['y'],
                        'nx': hotspot['nx'], 'ny': hotspot['ny']} if hotspot else None,
        })

        # 左上角 LIVE + 处理耗时（与原版 demo 一致的样式）
        txt = f'LIVE  {ms:.0f} ms'
        cv2.putText(right, txt, (10, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.8,
                    (255, 255, 255), 3, cv2.LINE_AA)
        cv2.putText(right, txt, (10, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.8,
                    (0, 0, 255), 1, cv2.LINE_AA)

        ok, buf = cv2.imencode('.jpg', right, [cv2.IMWRITE_JPEG_QUALITY, 85])
        if not ok:
            raise RuntimeError('JPEG 编码失败')
        return buf.tobytes(), meta
