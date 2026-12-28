# -*- coding: utf-8 -*-
"""排练/自检工具：用本地视频模拟手机推流，走完整推理链路（不经浏览器）。

三种用途：
  1. 演示前排练：不接手机，把视频灌进推理管线，看结果窗口 + 延迟统计
  2. 环境自检：验证 CUDA / 模型 / 打分链路是否正常
  3. 排障：浏览器画面异常时，用它确认是前端问题还是推理服务问题

用法（先启动 server.py，另开一个终端）：
    python 本地视频模拟手机.py                              # 读 sample.mp4，弹窗看结果
    python 本地视频模拟手机.py --video "D:\\x.mp4"           # 换视频
    python 本地视频模拟手机.py --frames 60                   # 只推前 60 帧
    python 本地视频模拟手机.py --roi "..\\业务统计层\\roi.json"   # 顺便验证打分
    python 本地视频模拟手机.py --save 结果.mp4               # 把处理结果存成视频
    python 本地视频模拟手机.py --no-show                     # 不弹窗（后台跑完看统计）

服务器默认 HTTPS 时需加 --insecure（本工具跳过证书校验，仅测试用）；
服务器以「调试模式.bat」（--http-only）启动时不需要。
"""
import argparse
import asyncio
import json
import ssl
import struct
import sys
import time
from pathlib import Path

import cv2
import numpy as np

try:
    from websockets.asyncio.client import connect
except ImportError:                                     # 兼容旧版 websockets
    from websockets import connect                      # type: ignore

HDR_OUT = struct.Struct('>2sQdd')                       # F2 结果帧头（26 字节）

DEFAULT_URL = 'ws://127.0.0.1:8443/session?room=rehearsal'
ROOT = Path(__file__).resolve().parent.parent
VIDEO_SRC_DIR = ROOT / '视频素材' / '视频源'
ROI_DIR = ROOT / '视频素材' / 'ROI标记'
DEFAULT_VIDEO = str(ROOT / 'sample.mp4')


def _resolve_video(v):
    p = Path(v)
    if p.exists():
        return str(p)
    cand = VIDEO_SRC_DIR / p.name
    return str(cand) if cand.exists() else str(p)


def _resolve_roi(r):
    p = Path(r)
    if p.exists():
        return str(p)
    cand = ROI_DIR / (p.name if p.suffix.lower() == '.json' else f'{p.name}.json')
    return str(cand) if cand.exists() else str(p)


async def amain(args):
    sslctx = None
    if args.url.startswith('wss'):
        sslctx = ssl._create_unverified_context() if args.insecure else True
    print(f'连接推理服务: {args.url}')

    lat = []
    n_results = [0]
    last_scores = [None]

    async with connect(args.url, ssl=sslctx, max_size=16 * 1024 * 1024) as ws:
        # ---- ROI（可选）----
        if args.roi:
            with open(_resolve_roi(args.roi), encoding='utf-8-sig') as f:
                rois = json.load(f)
            await ws.send(json.dumps({'type': 'roi', 'rois': rois},
                                     ensure_ascii=False))
            while True:                                 # 等回执，顺带吃掉 hello
                resp = json.loads(await ws.recv())
                if resp.get('type') in ('status', 'error'):
                    print('[ROI]', resp.get('text') or resp.get('msg'))
                    break
        else:
            resp = json.loads(await ws.recv())          # hello
            print(f'[服务] ready={resp.get("ready")} {resp.get("ready_msg")} '
                  f'ep={resp.get("ep")}')

        video_path = _resolve_video(args.video)
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            print('打不开视频:', video_path)
            return
        fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        fps = min(fps, 30.0)
        vw = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        vh = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        print(f'视频: {vw}x{vh} @ {fps:.1f}fps -> 压缩成 640 宽 JPEG 推流')

        writer = None
        quit_now = [False]

        # ---- 消息处理（在唯一的主任务里被轮询调用）----
        def handle_message(raw):
            nonlocal writer
            if isinstance(raw, str):
                m = json.loads(raw)
                if m.get('type') == 'scores':
                    last_scores[0] = m
                elif m.get('type') in ('status', 'error'):
                    print('[服务]', m.get('text') or m.get('msg'))
                return
            raw = bytes(raw)
            if len(raw) >= HDR_OUT.size and raw[:2] == b'F2':
                _, fid, sent_ts, proc_ms = HDR_OUT.unpack_from(raw, 0)
                e2e = (time.perf_counter() - sent_ts) * 1000.0
                lat.append(e2e)
                n_results[0] += 1
                img = cv2.imdecode(np.frombuffer(raw[HDR_OUT.size:], np.uint8),
                                   cv2.IMREAD_COLOR)
                if img is not None:
                    if args.save and writer is None:
                        writer = cv2.VideoWriter(
                            args.save, cv2.VideoWriter_fourcc(*'mp4v'),
                            15.0, (img.shape[1], img.shape[0]))
                    if writer is not None:
                        writer.write(img)
                    if not args.no_show:
                        cv2.imshow('处理结果（模拟手机推流）', img)
                        if cv2.waitKey(1) & 0xFF in (ord('q'), 27):
                            quit_now[0] = True
                print(f'  结果帧 #{fid}  端到端 {e2e:.0f} ms  推理 {proc_ms:.0f} ms',
                      flush=True)

        # ---- 单任务轮询：按视频节奏推帧 + 短超时收结果交替进行 ----
        # （websockets 15.0.1 的 asyncio 客户端在"另一个任务 recv + 本任务 send"
        #   并发时收不到消息，故收发都放在同一个任务里轮询，勿改回双任务结构）
        frame_id = 0
        sent = 0
        video_done = False
        next_send_t = time.perf_counter()
        while True:
            if quit_now[0]:
                break
            # 1) 到点推一帧
            if not video_done and time.perf_counter() >= next_send_t:
                ok, frame = cap.read()
                if ok and (not args.frames or frame_id < args.frames):
                    frame_id += 1
                    scale = 640.0 / frame.shape[1]
                    small = cv2.resize(frame, (640,
                                               max(2, int(frame.shape[0] * scale))))
                    ok, jpg = cv2.imencode('.jpg', small,
                                           [cv2.IMWRITE_JPEG_QUALITY, 85])
                    if ok:
                        head = struct.pack('>2sQd', b'F1', frame_id,
                                           time.perf_counter())
                        await ws.send(head + jpg.tobytes())
                        sent += 1
                    next_send_t = time.perf_counter() + 1.0 / fps
                else:
                    video_done = True
                    print(f'已推完 {sent} 帧，等待推理收尾…'
                          f'（首帧含 CUDA 预热会偏慢）')
            # 2) 轮询收结果（同时充当推流节奏）
            try:
                raw = await asyncio.wait_for(ws.recv(), timeout=0.05)
                handle_message(raw)
            except asyncio.TimeoutError:
                pass
            # 3) 视频推完且超过收尾等待时间就结束
            if video_done and time.perf_counter() - next_send_t > args.wait:
                break

    # ---- 统计 ----
    cap.release()
    if writer is not None:
        writer.release()
        print(f'结果视频 -> {args.save}')
    cv2.destroyAllWindows()
    print('=' * 60)
    print(f'发送帧数   : {sent}')
    print(f'收到结果帧 : {n_results[0]}（丢帧属正常，服务端只处理最新帧）')
    if lat:
        arr = np.array(lat)
        print(f'端到端延迟 : 平均 {arr.mean():.0f} ms  最小 {arr.min():.0f} ms  '
              f'最大 {arr.max():.0f} ms')
    m = last_scores[0]
    if m and m.get('mode'):
        if m['mode'] == 'classroom':
            name = list(m['realtime'])[0]
            print(f'场景: 课堂  实时分 {m["realtime"][name]:.4f}  '
                  f'累计 Score_class={m["class_score"]:.4f}  '
                  f'帧数 {m["n_frames"]}  人数 {m["n_heads"]}')
        else:
            print('场景: 展馆  最新排名:')
            for i, (name, v) in enumerate(m['ranking'], 1):
                print(f'  #{i:<3}{name:<12}{v:.4f}   实时 {m["realtime"].get(name, 0):.4f}')
    print('=' * 60)


def main():
    ap = argparse.ArgumentParser(description='本地视频模拟手机推流（排练/自检）')
    ap.add_argument('--video', default=DEFAULT_VIDEO)
    ap.add_argument('--url', default=DEFAULT_URL,
                    help='服务器 /session 地址（默认 %(default)s）')
    ap.add_argument('--insecure', action='store_true',
                    help='服务器为 HTTPS 时跳过证书校验（仅测试用）')
    ap.add_argument('--roi', default='',
                    help='ROI json 路径或文件名（例如 ..\\视频素材\\ROI标记\\课堂素材_3.json 或 课堂素材_3.json）')
    ap.add_argument('--frames', type=int, default=0, help='只推前 N 帧')
    ap.add_argument('--wait', type=float, default=20.0,
                    help='推完后等收尾的秒数（首帧 CUDA 预热慢，默认 20）')
    ap.add_argument('--save', default='', help='把处理结果存成 mp4')
    ap.add_argument('--no-show', action='store_true', help='不弹结果窗口')
    args = ap.parse_args()
    try:
        asyncio.run(amain(args))
    except KeyboardInterrupt:
        print('\n已中断')


if __name__ == '__main__':
    main()
