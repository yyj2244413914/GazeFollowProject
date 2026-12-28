# -*- coding: utf-8 -*-
"""ROI 动态目标跟踪与实时分割掩码模块

核心能力（解决“掩码死贴在镜头固定坐标”的问题）：
  1. 首次标定 ROI 时，用 MobileSAM（CUDA，无权重时回落 GrabCut）抠出物体精确掩码，
     并仅在掩码前景区域内提取该物体的外观模板、HSV 颜色直方图与 ORB 局部特征；
  2. 后续每一帧先对每个物体执行视觉跟踪（多尺度掩码模板匹配 + 外观/直方图双重验证
     + ORB 特征重定位），再将所有仍在画面内的物体最新位置批量喂给 MobileSAM 实时
     生成紧贴物体的掩码；
  3. 一旦物体移出画面或被完全遮挡（外观匹配失败 / 越界），该物体的掩码立即消失
     （visible = False），不再贴在背景上；物体重新回到画面时自动重新找回。
"""
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
MODEL_ROOT = ROOT / '模型参数'
WEIGHTS_DIR = MODEL_ROOT / '实时演示组合'
LEGACY_SAM_PATH = HERE / 'weights' / 'mobile_sam.pt'


def default_sam_path(suite='realtime'):
    """按组合优先顺序定位 mobile_sam.pt（离线高精组合 / 实时演示组合 / 旧 weights 目录）。"""
    cands = (
        [MODEL_ROOT / '离线高精组合' / 'mobile_sam.pt', MODEL_ROOT / '实时演示组合' / 'mobile_sam.pt']
        if suite == 'offline'
        else [MODEL_ROOT / '实时演示组合' / 'mobile_sam.pt', MODEL_ROOT / '离线高精组合' / 'mobile_sam.pt']
    )
    cands.append(LEGACY_SAM_PATH)
    for p in cands:
        if p.exists():
            return p
    return cands[0]


MOBILE_SAM_PATH = default_sam_path('realtime')


def _clip_box(box, w, h):
    x1, y1, x2, y2 = box
    x1 = max(0, min(w - 1, int(round(x1))))
    y1 = max(0, min(h - 1, int(round(y1))))
    x2 = max(x1 + 1, min(w, int(round(x2))))
    y2 = max(y1 + 1, min(h, int(round(y2))))
    return [x1, y1, x2, y2]


def _mask_bbox(mask):
    ys, xs = np.where(mask)
    if ys.size == 0:
        return None
    return [int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1]


def _calc_hsv_hist(crop_bgr, crop_mask=None):
    hsv = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2HSV)
    m = None
    if crop_mask is not None and np.any(crop_mask):
        m = (crop_mask.astype(np.uint8) * 255)
    hist = cv2.calcHist([hsv], [0, 1], m, [18, 16], [0, 180, 0, 256])
    cv2.normalize(hist, hist, 0, 1, cv2.NORM_MINMAX)
    return hist


def _hist_similarity(h1, h2):
    """返回 [0, 1] 相似度，越大越像。"""
    if h1 is None or h2 is None:
        return 0.0
    dist = float(cv2.compareHist(h1, h2, cv2.HISTCMP_BHATTACHARYYA))
    return max(0.0, min(1.0, 1.0 - dist))


class _TrackedTarget:
    """单个被跟踪 ROI 物体的外观指纹与实时状态。"""

    def __init__(self, name, init_norm_box):
        self.name = name
        self.init_norm_box = list(init_norm_box[:4])
        self.initialized = False
        self.visible = False
        self.bbox = None              # 当前帧像素框 [x1, y1, x2, y2]
        self.mask = None              # 当前帧掩码 HxW bool（不在画面时为 None）
        self.ref_area = 0             # 初始分割前景面积
        self.ref_size = (0, 0)        # (bw, bh)
        self.tpl_gray = None          # 当前帧灰度模板（跟随姿态变化平滑更新）
        self.tpl_mask = None          # 当前帧对应前景掩码（uint8 0/255）
        self.tpl_hist = None          # 当前帧掩码内 HSV 颜色直方图
        self.init_tpl_gray = None     # 首帧锚点灰度模板（防漂移 & 全局重检用）
        self.init_tpl_mask = None     # 首帧锚点前景掩码（uint8 0/255）
        self.init_hist = None         # 首帧锚点 HSV 颜色直方图
        self.orb_kp = None
        self.orb_des = None
        self.miss_streak = 0
        self.frame_age = 0


class ROISegmenter:
    """结合视觉目标跟踪 + MobileSAM（CUDA）/ GrabCut 的实时物体掩码引擎。"""

    # 模板统一缩放到此长边做快速 NCC 匹配（兼顾速度与精度）
    TPL_MAX_SIDE = 64

    def __init__(self, ep='cuda', model_path=None):
        self.ep = (ep or 'cuda').lower()
        self.model_path = Path(model_path) if model_path else MOBILE_SAM_PATH
        self.sam_model = None
        self.device = 'cpu'
        self.backend_name = 'GrabCut'
        self._init_attempted = False
        self._orb = cv2.ORB_create(nfeatures=400)
        self._bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=False)
        self.targets = {}             # name -> _TrackedTarget

    def load(self):
        """尝试加载 MobileSAM；不可用时自动回落 GrabCut。"""
        if self._init_attempted:
            return self.backend_name
        self._init_attempted = True

        try:
            import torch
            from ultralytics import SAM

            use_cuda = (self.ep != 'cpu') and torch.cuda.is_available()
            self.device = 'cuda:0' if use_cuda else 'cpu'
            WEIGHTS_DIR.mkdir(parents=True, exist_ok=True)
            target = str(self.model_path)
            if not self.model_path.exists():
                print(f'[分割] 尝试加载/下载 MobileSAM 权重 -> {target}', flush=True)
            self.sam_model = SAM(target)
            self.backend_name = 'MobileSAM (CUDA)' if use_cuda else 'MobileSAM (CPU)'
            print(f'[分割] 目标跟踪与分割引擎就绪：{self.backend_name}', flush=True)
        except Exception as exc:                    # noqa: BLE001
            self.sam_model = None
            self.backend_name = 'GrabCut (OpenCV)'
            print(f'[分割] MobileSAM 不可用（{exc}），已自动回落为 {self.backend_name}',
                  flush=True)
        return self.backend_name

    # ------------------------------------------------------------------
    # 目标管理
    # ------------------------------------------------------------------
    def reset_targets(self, rois):
        """ROI 列表变更时重置跟踪目标，等待下一帧初始化外观指纹与首帧掩码。"""
        self.targets = {}
        for name, spec in (rois or {}).items():
            box = spec.get('box')
            if box and len(box) >= 4:
                self.targets[str(name)] = _TrackedTarget(str(name), box)

    def force_reinit(self):
        """强制下一帧用初始框重新学习目标外观与掩码。"""
        for t in self.targets.values():
            t.initialized = False
            t.visible = False
            t.mask = None
            t.miss_streak = 0

    # ------------------------------------------------------------------
    # 主入口：每帧执行「目标跟踪 -> 判别是否离画 -> 批量分割可见物体」
    # ------------------------------------------------------------------
    def track_and_segment(self, frame_bgr):
        """对当前帧跟踪所有已标定的 ROI 物体并生成最新掩码。

        返回：
          masks   : {name: np.ndarray(H, W, bool) | None}（离开画面的物体值为 None）
          visible : {name: bool}
        """
        if frame_bgr is None or not self.targets:
            return {}, {}
        if not self._init_attempted:
            self.load()

        h, w = frame_bgr.shape[:2]
        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)

        # 1) 处理尚未初始化的新 ROI（首帧分割 + 提取外观指纹）
        need_init = [t for t in self.targets.values() if not t.initialized]
        if need_init:
            init_boxes = []
            for t in need_init:
                nx1, ny1, nx2, ny2 = t.init_norm_box
                init_boxes.append(_clip_box(
                    [nx1 * w, ny1 * h, nx2 * w, ny2 * h], w, h))
            init_masks = self._run_seg_batch(
                frame_bgr, [t.name for t in need_init], init_boxes, h, w,
                fallback_rect=True)
            for t, ibox in zip(need_init, init_boxes):
                m = init_masks.get(t.name)
                self._init_target_fingerprint(t, frame_bgr, gray, ibox, m, w, h)

        # 2) 对已初始化的目标执行视觉跟踪（含离开画面判定 & 重新入画找回）
        tracked_list = [t for t in self.targets.values() if t.initialized and t not in need_init]
        frame_kp, frame_des = None, None
        need_orb = any((not t.visible and t.frame_age % 3 == 0) for t in tracked_list)
        if need_orb:
            frame_kp, frame_des = self._orb.detectAndCompute(gray, None)

        to_seg_targets = []
        to_seg_boxes = []
        for t in tracked_list:
            t.frame_age += 1
            if t.visible:
                ok, cand_box = self._track_local(t, frame_bgr, gray, w, h)
                if not ok:
                    # 局部失败时尝试一次全图 ORB 兜底（应对镜头快速甩动）
                    if frame_kp is None:
                        frame_kp, frame_des = self._orb.detectAndCompute(gray, None)
                    ok, cand_box = self._redetect_global(
                        t, frame_bgr, gray, frame_kp, frame_des, w, h, strict=False)
                if ok and cand_box is not None:
                    t.miss_streak = 0
                    # 仅在极小位移（防手抖）时轻度平滑；大幅移动时直接使用最新匹配框，避免拉偏掩码
                    if t.bbox is not None:
                        shift = max(abs(cand_box[i] - t.bbox[i]) for i in range(4))
                        if shift <= 6:
                            cand_box = [
                                int(round(0.35 * o + 0.65 * n))
                                for o, n in zip(t.bbox, cand_box)
                            ]
                    t.bbox = _clip_box(cand_box, w, h)
                    to_seg_targets.append(t)
                    to_seg_boxes.append(t.bbox)
                else:
                    t.miss_streak += 1
                    # 连续 2 帧确认丢失 -> 判定离开画面，掩码立刻消失
                    if t.miss_streak >= 2:
                        t.visible = False
                        t.mask = None
                    elif t.bbox is not None:
                        # 仅第 1 帧疑似抖动时暂用上一帧掩码避免单帧闪断
                        pass
            else:
                # 物体当前不在画面内：每 3 帧做一次严格重检，回到画面即复活
                t.mask = None
                if t.frame_age % 3 == 0:
                    ok, cand_box = self._redetect_global(
                        t, frame_bgr, gray, frame_kp, frame_des, w, h, strict=True)
                    if ok and cand_box is not None:
                        t.visible = True
                        t.miss_streak = 0
                        t.bbox = _clip_box(cand_box, w, h)
                        to_seg_targets.append(t)
                        to_seg_boxes.append(t.bbox)

        # 3) 对本帧所有仍在画面内的物体批量执行 MobileSAM / GrabCut 掩码分割
        if to_seg_targets:
            seg_masks = self._run_seg_batch(
                frame_bgr, [t.name for t in to_seg_targets], to_seg_boxes, h, w,
                fallback_rect=False)
            for t, cur_box in zip(to_seg_targets, to_seg_boxes):
                m = seg_masks.get(t.name)
                if m is None or not np.any(m):
                    # 无法分割出有效前景，认为已被遮挡或离开
                    t.miss_streak += 1
                    if t.miss_streak >= 2:
                        t.visible = False
                        t.mask = None
                    continue
                fg_area = int(m.sum())
                # 防止面积突变异常（如突然分割成整面墙或退化成几个噪点）
                if t.ref_area > 0 and (fg_area < t.ref_area * 0.12 or fg_area > t.ref_area * 5.0):
                    t.miss_streak += 1
                    if t.miss_streak >= 2:
                        t.visible = False
                        t.mask = None
                    continue
                # 再用新掩码区域校验颜色直方图，确保掩码没粘到异色背景上
                mb = _mask_bbox(m)
                hsim_init = 1.0
                if mb is not None:
                    mx1, my1, mx2, my2 = mb
                    crop = frame_bgr[my1:my2, mx1:mx2]
                    cm = m[my1:my2, mx1:mx2]
                    if crop.size > 0:
                        cur_hist = _calc_hsv_hist(crop, cm)
                        hsim_last = _hist_similarity(t.tpl_hist, cur_hist)
                        hsim_init = _hist_similarity(t.init_hist, cur_hist) if t.init_hist is not None else hsim_last
                        if max(hsim_last, hsim_init) < 0.30:
                            t.miss_streak += 1
                            if t.miss_streak >= 2:
                                t.visible = False
                                t.mask = None
                            continue
                    # 用掩码外接框微调跟踪框，贴合物体尺度变化
                    t.bbox = [
                        int(round(0.4 * cur_box[i] + 0.6 * mb[i]))
                        for i in range(4)
                    ]
                    # 高置信度且未偏离首帧外观锚点时，刷新近期模板以适应人物走动/转身
                    if hsim_init >= 0.35:
                        self._update_live_template(t, frame_bgr, gray, mb, m, w, h)
                t.mask = m
                t.visible = True

        masks = {nm: (t.mask if t.visible else None) for nm, t in self.targets.items()}
        visible = {nm: bool(t.visible and t.mask is not None) for nm, t in self.targets.items()}
        return masks, visible

    # ------------------------------------------------------------------
    # 外观指纹提取与模板匹配工具
    # ------------------------------------------------------------------
    def _build_template(self, crop_gray, crop_mask, bw, bh):
        """构建固定尺寸灰度模板与前景掩码（保留原始灰度，配合带掩码 matchTemplate 避免分母失真）。"""
        scale = min(1.0, self.TPL_MAX_SIDE / max(bw, bh))
        tw = max(8, int(round(bw * scale)))
        th = max(8, int(round(bh * scale)))
        tpl_g = cv2.resize(crop_gray, (tw, th), interpolation=cv2.INTER_AREA)
        tpl_m = (cv2.resize(crop_mask.astype(np.uint8) * 255, (tw, th),
                            interpolation=cv2.INTER_NEAREST) > 127).astype(np.uint8) * 255
        return tpl_g, tpl_m

    @staticmethod
    def _match_template_safe(search_gray, tpl_gray, tpl_mask=None):
        """执行带掩码的归一化互相关匹配，自动清洗平坦区域 NaN/Inf 并兜底弱纹理目标。"""
        use_mask = False
        if tpl_mask is not None and tpl_mask.shape == tpl_gray.shape:
            fg = tpl_mask > 127
            fg_ratio = float(fg.mean())
            if 0.10 <= fg_ratio < 0.98 and float(tpl_gray[fg].std()) >= 4.0:
                use_mask = True

        try:
            if use_mask:
                res = cv2.matchTemplate(
                    search_gray, tpl_gray, cv2.TM_CCOEFF_NORMED, mask=tpl_mask)
            elif float(tpl_gray.std()) >= 3.0:
                res = cv2.matchTemplate(search_gray, tpl_gray, cv2.TM_CCOEFF_NORMED)
            else:
                # 极平坦纯色目标（如纯黑板）：改用归一化平方差避免零方差 NaN
                sq = cv2.matchTemplate(search_gray, tpl_gray, cv2.TM_SQDIFF_NORMED)
                res = 1.0 - sq
            res = np.where(np.isfinite(res) & (res >= -1.05) & (res <= 1.05), res, -1.0)
            _, max_val, _, max_loc = cv2.minMaxLoc(res)
            if not np.isfinite(max_val) or max_val < -1.0:
                return -1.0, None
            return float(min(1.0, max_val)), max_loc
        except cv2.error:
            return -1.0, None

    def _update_live_template(self, t, frame_bgr, gray, mb, mask, w, h):
        """在确认跟踪稳定后温和更新近期模板，使人物走动/转身时保持高匹配度。"""
        x1, y1, x2, y2 = _clip_box(mb, w, h)
        bw, bh = max(2, x2 - x1), max(2, y2 - y1)
        crop_bgr = frame_bgr[y1:y2, x1:x2]
        crop_gray = gray[y1:y2, x1:x2]
        crop_mask = mask[y1:y2, x1:x2]
        if crop_gray.size == 0 or not np.any(crop_mask):
            return
        t.tpl_gray, t.tpl_mask = self._build_template(crop_gray, crop_mask, bw, bh)
        cur_hist = _calc_hsv_hist(crop_bgr, crop_mask)
        if t.tpl_hist is not None and t.tpl_hist.shape == cur_hist.shape:
            blended = 0.7 * t.tpl_hist + 0.3 * cur_hist
            cv2.normalize(blended, blended, 0, 1, cv2.NORM_MINMAX)
            t.tpl_hist = blended
        else:
            t.tpl_hist = cur_hist

    def _init_target_fingerprint(self, t, frame_bgr, gray, box, mask, w, h):
        if mask is None or not np.any(mask):
            mask = self._rect_mask(box, h, w)
        mb = _mask_bbox(mask) or box
        x1, y1, x2, y2 = _clip_box(mb, w, h)
        bw, bh = max(2, x2 - x1), max(2, y2 - y1)

        crop_bgr = frame_bgr[y1:y2, x1:x2]
        crop_gray = gray[y1:y2, x1:x2]
        crop_mask = mask[y1:y2, x1:x2]

        tpl_g, tpl_m = self._build_template(crop_gray, crop_mask, bw, bh)
        t.tpl_gray = tpl_g
        t.tpl_mask = tpl_m
        t.init_tpl_gray = tpl_g.copy()
        t.init_tpl_mask = tpl_m.copy()

        init_hist = _calc_hsv_hist(crop_bgr, crop_mask)
        t.tpl_hist = init_hist
        t.init_hist = init_hist.copy()

        # ORB 局部关键点（仅保留物体掩码区域内的特征点）
        kp, des = self._orb.detectAndCompute(crop_gray, crop_mask.astype(np.uint8) * 255)
        if not kp or des is None or len(kp) < 6:
            kp, des = self._orb.detectAndCompute(crop_gray, None)
        t.orb_kp = kp
        t.orb_des = des

        t.bbox = [x1, y1, x2, y2]
        t.mask = mask
        t.ref_area = int(mask.sum())
        t.ref_size = (bw, bh)
        t.visible = True
        t.miss_streak = 0
        t.frame_age = 0
        t.initialized = True

    # ------------------------------------------------------------------
    # 局部多尺度模板匹配 + 颜色直方图校验
    # ------------------------------------------------------------------
    def _track_local(self, t, frame_bgr, gray, w, h):
        if t.bbox is None or t.tpl_gray is None:
            return False, None
        x1, y1, x2, y2 = t.bbox
        bw, bh = max(8, x2 - x1), max(8, y2 - y1)
        cx, cy = (x1 + x2) * 0.5, (y1 + y2) * 0.5

        # 搜索窗向四周各扩 0.9 倍框宽高，足以跟上手持镜头移动
        pad_x = max(48, int(bw * 0.90))
        pad_y = max(48, int(bh * 0.90))
        sx1 = max(0, int(round(cx - bw * 0.5 - pad_x)))
        sy1 = max(0, int(round(cy - bh * 0.5 - pad_y)))
        sx2 = min(w, int(round(cx + bw * 0.5 + pad_x)))
        sy2 = min(h, int(round(cy + bh * 0.5 + pad_y)))
        sw, sh = sx2 - sx1, sy2 - sy1
        if sw < 12 or sh < 12:
            return False, None

        # 把搜索窗缩放到与模板一致的比例尺，单次匹配 ~1ms
        th, tw = t.tpl_gray.shape[:2]
        base_scale = tw / float(max(1, bw))
        search_crop = gray[sy1:sy2, sx1:sx2]

        best_score = -1.0
        best_box = None
        for sf in (0.92, 1.0, 1.08):
            sc = base_scale / sf
            rw = max(tw + 1, int(round(sw * sc)))
            rh = max(th + 1, int(round(sh * sc)))
            if rw <= tw or rh <= th or rw > 320 or rh > 320:
                continue
            resized = cv2.resize(search_crop, (rw, rh), interpolation=cv2.INTER_AREA)
            max_val, max_loc = self._match_template_safe(resized, t.tpl_gray, t.tpl_mask)
            if max_loc is None:
                continue
            if max_val > best_score:
                best_score = float(max_val)
                bx1 = sx1 + max_loc[0] / sc
                by1 = sy1 + max_loc[1] / sc
                nbw = bw * sf
                nbh = bh * sf
                best_box = [bx1, by1, bx1 + nbw, by1 + nbh]

        if best_box is None:
            return False, None

        # 检查留存在画面内的可见比例：若大部分已出画则判离开
        bx1, by1, bx2, by2 = best_box
        ix1, iy1 = max(0.0, bx1), max(0.0, by1)
        ix2, iy2 = min(float(w), bx2), min(float(h), by2)
        inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
        area = max(1.0, (bx2 - bx1) * (by2 - by1))
        if inter / area < 0.35:
            return False, None

        cbox = _clip_box(best_box, w, h)
        cand_bgr = frame_bgr[cbox[1]:cbox[3], cbox[0]:cbox[2]]
        if cand_bgr.size == 0:
            return False, None

        # 外观双重验证：前景掩码结构相关性 (NCC) + 同掩码口径颜色直方图相似度
        cand_mask = None
        if t.tpl_mask is not None and t.tpl_mask.size > 0:
            cm = cv2.resize(t.tpl_mask, (cand_bgr.shape[1], cand_bgr.shape[0]),
                            interpolation=cv2.INTER_NEAREST) > 127
            if np.any(cm):
                cand_mask = cm
        cand_hist = _calc_hsv_hist(cand_bgr, cand_mask)
        hsim_last = _hist_similarity(t.tpl_hist, cand_hist)
        hsim_init = _hist_similarity(t.init_hist, cand_hist) if t.init_hist is not None else hsim_last
        hsim = max(hsim_last, hsim_init)
        # 对纯色/弱纹理物体（如黑板）NCC 可能略低但颜色高度一致；对复杂物体两者皆高
        passed = (
            (best_score >= 0.45 and hsim >= 0.35)
            or (best_score >= 0.60 and hsim >= 0.25)
            or (best_score >= 0.32 and hsim >= 0.70)
        )
        if not passed:
            return False, None
        return True, cbox

    # ------------------------------------------------------------------
    # 全图重检（镜头急甩或物体离开画面后重新入画）
    # ------------------------------------------------------------------
    def _redetect_global(self, t, frame_bgr, gray, frame_kp, frame_des, w, h, strict=True):
        ref_hist = t.init_hist if t.init_hist is not None else t.tpl_hist
        ref_tpl = t.init_tpl_gray if t.init_tpl_gray is not None else t.tpl_gray
        ref_msk = t.init_tpl_mask if t.init_tpl_mask is not None else t.tpl_mask

        # 方式 A：ORB 局部特征匹配 + 几何中值定位
        if (t.orb_des is not None and frame_des is not None
                and len(t.orb_des) >= 6 and len(frame_des) >= 6):
            try:
                matches = self._bf.knnMatch(t.orb_des, frame_des, k=2)
                good = [m for pair in matches if len(pair) == 2
                        for m, n in [pair] if m.distance < 0.72 * n.distance]
                min_good = 10 if strict else 7
                if len(good) >= min_good:
                    src_pts = np.float32([t.orb_kp[m.queryIdx].pt for m in good]).reshape(-1, 1, 2)
                    dst_pts = np.float32([frame_kp[m.trainIdx].pt for m in good]).reshape(-1, 1, 2)
                    M, inliers = cv2.estimateAffinePartial2D(
                        src_pts, dst_pts, method=cv2.RANSAC, ransacReprojThreshold=5.0)
                    if M is not None and inliers is not None and int(inliers.sum()) >= (7 if strict else 5):
                        rw, rh = t.ref_size
                        corners = np.float32([[0, 0], [rw, 0], [rw, rh], [0, rh]]).reshape(-1, 1, 2)
                        proj = cv2.transform(corners, M).reshape(-1, 2)
                        bx1, by1 = float(proj[:, 0].min()), float(proj[:, 1].min())
                        bx2, by2 = float(proj[:, 0].max()), float(proj[:, 1].max())
                        if (bx2 - bx1) >= 12 and (by2 - by1) >= 12:
                            cbox = _clip_box([bx1, by1, bx2, by2], w, h)
                            crop = frame_bgr[cbox[1]:cbox[3], cbox[0]:cbox[2]]
                            if crop.size > 0:
                                cm = (cv2.resize(ref_msk, (crop.shape[1], crop.shape[0]),
                                                 interpolation=cv2.INTER_NEAREST) > 127
                                      if ref_msk is not None else None)
                                hsim = _hist_similarity(ref_hist, _calc_hsv_hist(crop, cm))
                                if hsim >= (0.45 if strict else 0.35):
                                    return True, cbox
            except cv2.error:
                pass

        # 方式 B：低分辨率全图带掩码模板匹配（对弱纹理物体如画框/黑板更有效）
        if ref_tpl is None or t.ref_size[0] <= 0:
            return False, None
        th, tw = ref_tpl.shape[:2]
        sc = tw / float(max(1, t.ref_size[0]))
        fw = max(tw + 2, int(round(w * sc)))
        fh = max(th + 2, int(round(h * sc)))
        tpl_use, msk_use = ref_tpl, ref_msk
        if fw > 360 or fh > 360:
            factor = 360.0 / max(fw, fh)
            ntw = max(8, int(round(tw * factor)))
            nth = max(8, int(round(th * factor)))
            tpl_use = cv2.resize(ref_tpl, (ntw, nth), interpolation=cv2.INTER_AREA)
            if ref_msk is not None:
                msk_use = (cv2.resize(ref_msk, (ntw, nth),
                                      interpolation=cv2.INTER_NEAREST) > 127).astype(np.uint8) * 255
            fw = max(ntw + 2, int(round(fw * factor)))
            fh = max(nth + 2, int(round(fh * factor)))
            sc = ntw / float(max(1, t.ref_size[0]))
            tw, th = ntw, nth
        if fw <= tw or fh <= th:
            return False, None

        small_gray = cv2.resize(gray, (fw, fh), interpolation=cv2.INTER_AREA)
        max_val, max_loc = self._match_template_safe(small_gray, tpl_use, msk_use)
        if max_loc is None:
            return False, None

        ncc_thr = 0.60 if strict else 0.50
        hist_thr = 0.55 if strict else 0.40
        if max_val < ncc_thr:
            return False, None

        bx1 = max_loc[0] / sc
        by1 = max_loc[1] / sc
        cbox = _clip_box([bx1, by1, bx1 + t.ref_size[0], by1 + t.ref_size[1]], w, h)
        crop = frame_bgr[cbox[1]:cbox[3], cbox[0]:cbox[2]]
        if crop.size == 0:
            return False, None
        cm = (cv2.resize(ref_msk, (crop.shape[1], crop.shape[0]),
                         interpolation=cv2.INTER_NEAREST) > 127
              if ref_msk is not None else None)
        hsim = _hist_similarity(ref_hist, _calc_hsv_hist(crop, cm))
        if hsim < hist_thr:
            return False, None
        return True, cbox

    # ------------------------------------------------------------------
    # 批量分割（MobileSAM 优先，GrabCut 兜底）
    # ------------------------------------------------------------------
    def _run_seg_batch(self, frame_bgr, names, px_boxes, h, w, fallback_rect=False):
        if self.sam_model is not None:
            try:
                return self._segment_sam(frame_bgr, names, px_boxes, h, w,
                                         fallback_rect=fallback_rect)
            except Exception as exc:                # noqa: BLE001
                print(f'[分割] MobileSAM 推理异常，临时改用 GrabCut：{exc}', flush=True)
        return self._segment_grabcut(frame_bgr, names, px_boxes, h, w,
                                     fallback_rect=fallback_rect)

    def _segment_sam(self, frame_bgr, names, px_boxes, h, w, fallback_rect=False):
        results = self.sam_model.predict(
            source=frame_bgr,
            bboxes=px_boxes,
            device=self.device,
            verbose=False,
        )
        out = {}
        masks_tensor = None
        if results and results[0].masks is not None:
            masks_tensor = results[0].masks.data.detach().cpu().numpy()

        for idx, (nm, box) in enumerate(zip(names, px_boxes)):
            mask = None
            if masks_tensor is not None and idx < len(masks_tensor):
                raw = masks_tensor[idx]
                if raw.shape[:2] != (h, w):
                    raw = cv2.resize(raw.astype(np.float32), (w, h),
                                     interpolation=cv2.INTER_LINEAR)
                mask = raw > 0.5
            out[nm] = self._validate_mask(mask, box, h, w, fallback_rect=fallback_rect)
        return out

    def _segment_grabcut(self, frame_bgr, names, px_boxes, h, w, fallback_rect=False):
        out = {}
        for nm, box in zip(names, px_boxes):
            x1, y1, x2, y2 = box
            bw, bh = x2 - x1, y2 - y1
            if bw < 6 or bh < 6:
                out[nm] = self._rect_mask(box, h, w) if fallback_rect else None
                continue

            pad_x = max(8, int(bw * 0.20))
            pad_y = max(8, int(bh * 0.20))
            cx1, cy1 = max(0, x1 - pad_x), max(0, y1 - pad_y)
            cx2, cy2 = min(w, x2 + pad_x), min(h, y2 + pad_y)
            crop = frame_bgr[cy1:cy2, cx1:cx2]
            ch, cw = crop.shape[:2]

            scale = min(1.0, 240.0 / max(cw, ch))
            sw, sh = max(8, int(round(cw * scale))), max(8, int(round(ch * scale)))
            small = cv2.resize(crop, (sw, sh), interpolation=cv2.INTER_AREA) if scale < 1.0 else crop

            rx = max(1, int(round((x1 - cx1) * scale)))
            ry = max(1, int(round((y1 - cy1) * scale)))
            rw = max(2, min(sw - rx - 1, int(round(bw * scale))))
            rh = max(2, min(sh - ry - 1, int(round(bh * scale))))

            mask = None
            if rw >= 2 and rh >= 2 and rx + rw < sw and ry + rh < sh:
                try:
                    gc_mask = np.zeros((sh, sw), dtype=np.uint8)
                    bgd = np.zeros((1, 65), dtype=np.float64)
                    fgd = np.zeros((1, 65), dtype=np.float64)
                    cv2.grabCut(small, gc_mask, (rx, ry, rw, rh),
                                bgd, fgd, 2, cv2.GC_INIT_WITH_RECT)
                    fg = np.where((gc_mask == cv2.GC_FGD) | (gc_mask == cv2.GC_PR_FGD),
                                  255, 0).astype(np.uint8)
                    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
                    fg = cv2.morphologyEx(fg, cv2.MORPH_CLOSE, k)
                    fg = cv2.morphologyEx(fg, cv2.MORPH_OPEN, k)
                    fg_full = cv2.resize(fg, (cw, ch), interpolation=cv2.INTER_NEAREST)
                    full = np.zeros((h, w), dtype=bool)
                    full[cy1:cy2, cx1:cx2] = fg_full > 127
                    mask = full
                except cv2.error:
                    mask = None

            out[nm] = self._validate_mask(mask, box, h, w, fallback_rect=fallback_rect)
        return out

    @staticmethod
    def _rect_mask(box, h, w):
        x1, y1, x2, y2 = box
        m = np.zeros((h, w), dtype=bool)
        m[y1:y2, x1:x2] = True
        return m

    def _validate_mask(self, mask, box, h, w, fallback_rect=False):
        x1, y1, x2, y2 = box
        box_area = max(1, (x2 - x1) * (y2 - y1))
        if mask is None or mask.shape[:2] != (h, w):
            return self._rect_mask(box, h, w) if fallback_rect else None
        pad_x = max(6, int((x2 - x1) * 0.14))
        pad_y = max(6, int((y2 - y1) * 0.14))
        clipped = np.zeros((h, w), dtype=bool)
        cy1, cy2 = max(0, y1 - pad_y), min(h, y2 + pad_y)
        cx1, cx2 = max(0, x1 - pad_x), min(w, x2 + pad_x)
        clipped[cy1:cy2, cx1:cx2] = mask[cy1:cy2, cx1:cx2]
        fg_area = int(clipped.sum())
        if fg_area < max(16, int(box_area * 0.05)):
            return self._rect_mask(box, h, w) if fallback_rect else None
        return clipped


def roi_bgr_color(index):
    """与前端 roiColor(i) / showModel.py 一致的黄金角配色（返回 OpenCV BGR）。"""
    hue = int((index * 137.508) % 180)
    hsv = np.uint8([[[hue, 235, 240]]])
    bgr = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)[0, 0]
    return int(bgr[0]), int(bgr[1]), int(bgr[2])


def draw_roi_masks(image_bgr, masks, names=None, alpha=0.28, put_texts_fn=None):
    """把各可见 ROI 的实时跟踪分割掩码叠加到右栏画面（已离开画面的物体掩码为 None，自动不绘制）。"""
    if image_bgr is None or not masks:
        return image_bgr

    h, w = image_bgr.shape[:2]
    out = image_bgr.copy()
    ordered = list(names) if names else list(masks.keys())
    labels = []

    for idx, nm in enumerate(ordered):
        m = masks.get(nm)
        if m is None:
            continue
        if m.shape[:2] != (h, w):
            m = cv2.resize(m.astype(np.uint8), (w, h),
                           interpolation=cv2.INTER_NEAREST) > 0
        if not np.any(m):
            continue

        col = roi_bgr_color(idx)
        roi_pixels = out[m]
        color_arr = np.array(col, dtype=np.float32)
        out[m] = np.clip(
            roi_pixels.astype(np.float32) * (1.0 - alpha) + color_arr * alpha,
            0, 255
        ).astype(np.uint8)

        m_u8 = m.astype(np.uint8) * 255
        contours, _ = cv2.findContours(m_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if contours:
            cv2.drawContours(out, contours, -1, col, 2, cv2.LINE_AA)
            largest = max(contours, key=cv2.contourArea)
            bx, by, bw, bh = cv2.boundingRect(largest)
            tx = max(4, min(w - 80, bx + 4))
            ty = max(4, by - 22) if by >= 24 else min(h - 24, by + 4)
            labels.append((nm, tx, ty, col))

    if labels:
        if put_texts_fn is not None:
            pil_items = []
            for nm, tx, ty, col in labels:
                est_w = max(44, len(nm) * 16 + 12)
                x2 = min(w - 1, tx + est_w)
                y2 = min(h - 1, ty + 22)
                sub = out[ty:y2, tx:x2]
                if sub.size:
                    out[ty:y2, tx:x2] = (sub.astype(np.float32) * 0.45).astype(np.uint8)
                cv2.rectangle(out, (tx, ty), (x2, y2), col, 1)
                # attention_run.put_texts 的项格式为 (text, (x, baseline_y), scale, bgr_color)
                pil_items.append((nm, (tx + 5, ty + 18), 0.42, col))
            out = put_texts_fn(out, pil_items)
        else:
            for nm, tx, ty, col in labels:
                cv2.putText(out, str(nm), (tx, ty + 16),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.55, col, 2, cv2.LINE_AA)
    return out
