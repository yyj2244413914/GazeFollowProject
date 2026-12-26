# -*- coding: utf-8 -*-
"""跨端实时演示一体化服务器（方案 B）

一个进程搞定全部：
  1. HTTPS 静态页（web/ 目录）+ 手机接入二维码 /qr.png（自签名证书自动生成）
  2. WSS /ws          手机 <-> 电脑 WebRTC 信令（房间内转发 offer/answer/ICE）
  3. WSS /session     电脑网页 <-> 推理管线：上传帧(JPEG) / 下发结果帧 + 实时分数
  4. 后台线程跑 LivePipeline（CUDA 推理，丢旧帧只处理最新帧，事件循环不被阻塞）

浏览器所有连接都走 wss://<本机IP>:8443 同一来源，不涉及混合内容问题。

用法：
    python server.py                    # HTTPS 模式（默认端口 8443，演示用）
    python server.py --http-only        # 纯 HTTP，仅本机 localhost 调试用
    python server.py --ep tensorrt      # 换推理后端 cuda / tensorrt / cpu
    python server.py --port 9000        # 换端口
"""
import argparse
import asyncio
import itertools
import json
import socket
import ssl
import struct
import sys
import threading
import webbrowser
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import numpy as np

from websockets.asyncio.server import serve
from websockets.datastructures import Headers
from websockets.exceptions import ConnectionClosed
from websockets.http11 import Response

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
WEB_DIR = HERE / 'web'
CERT_DIR = HERE / 'cert'
CERT_PEM = CERT_DIR / 'cert.pem'
KEY_PEM = CERT_DIR / 'key.pem'
IP_TXT = CERT_DIR / 'ip.txt'
DEFAULT_PORT = 8443

GZ_DIR = ROOT / '模型参数' / 'gazelle-dinov3'
if not GZ_DIR.is_dir():
    GZ_DIR = ROOT / 'gazelle-dinov3'
sys.path.insert(0, str(GZ_DIR))
sys.path.insert(0, str(ROOT / '业务统计层'))
sys.path.insert(0, str(HERE))

from pipeline import LivePipeline                  # noqa: E402

# ---------------------------------------------------------------------------
# 帧协议（二进制）：
#   浏览器->服务器 : b'F1' + uint64BE frame_id + float64BE sent_ts + JPEG
#   服务器->浏览器 : b'F2' + uint64BE frame_id + float64BE sent_ts
#                        + float64BE proc_ms  + JPEG
# ---------------------------------------------------------------------------
HDR_IN = struct.Struct('>2sQd')     # 18 字节
HDR_OUT = struct.Struct('>2sQdd')   # 26 字节

MIME = {
    '.html': 'text/html; charset=utf-8',
    '.css': 'text/css; charset=utf-8',
    '.js': 'application/javascript; charset=utf-8',
    '.png': 'image/png',
    '.svg': 'image/svg+xml',
    '.json': 'application/json; charset=utf-8',
    '.ico': 'image/x-icon',
}

PIPE = None                     # LivePipeline（main 里创建）
SERVER_ORIGIN = ''              # 对外局域网 origin（如 https://192.168.1.8:8443）
ROOMS = {}                      # code -> {'pc': ws, 'phone': ws, 'sessions': [ws]}
SESSIONS = {}                   # sid -> ws
PENDING = {}                    # sid -> (frame_id, sent_ts, jpeg)  每会话只留最新帧
PENDING_EV = threading.Event()
PENDING_LOCK = threading.Lock()
SESSION_SEQ = itertools.count()
LOG_COUNTER = {'n': 0}


# ---------------------------------------------------------------------------
# 工具
# ---------------------------------------------------------------------------
def lan_ip():
    """探测本机局域网 IP（UDP 路由表技巧，不实际发包）。"""
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect(('10.255.255.255', 1))
        ip = s.getsockname()[0]
        s.close()
        if ip and not ip.startswith('127.'):
            return ip
    except OSError:
        pass
    try:
        return socket.gethostbyname(socket.gethostname())
    except OSError:
        return '127.0.0.1'


def ensure_cert(ip):
    """证书不存在、或局域网 IP 变了就重新生成。"""
    CERT_DIR.mkdir(parents=True, exist_ok=True)
    if CERT_PEM.exists() and KEY_PEM.exists():
        if IP_TXT.exists() and IP_TXT.read_text().strip() == ip:
            return
    from gen_cert import make_cert
    make_cert(CERT_PEM, KEY_PEM, ip)
    IP_TXT.write_text(ip)
    print(f'[证书] 已生成自签名证书 cert/cert.pem（SAN 含 {ip} / localhost / 127.0.0.1）')


def qr_png(url):
    """生成含指定 URL 的二维码 PNG。"""
    import io as _io
    import qrcode
    img = qrcode.make(url, box_size=8, border=2)
    buf = _io.BytesIO()
    img.save(buf, format='PNG')
    return buf.getvalue()


# ---------------------------------------------------------------------------
# HTTP 静态文件 + 二维码（websockets 的 process_request 机制，与 WSS 同端口）
# ---------------------------------------------------------------------------
def _resp(code, reason, headers, body):
    """websockets.http11.Response 要求 headers 是 Headers 对象。"""
    return Response(status_code=code, reason_phrase=reason,
                    headers=Headers(headers), body=body)


def static_response(request):
    raw_path = request.path
    path = raw_path.split('?', 1)[0]
    if path == '/qr.png':
        qs = parse_qs(urlparse(raw_path).query)
        url = qs.get('url', [''])[0]
        if not url:
            return _resp(404, 'Not Found', {'Content-Type': 'text/plain'},
                         b'missing url')
        try:
            body = qr_png(url)
            return _resp(200, 'OK',
                         {'Content-Type': 'image/png',
                          'Content-Length': str(len(body)),
                          'Cache-Control': 'no-store'}, body)
        except ImportError:
            return _resp(500, 'Error', {'Content-Type': 'text/plain'},
                         'qrcode 未安装，请运行 启动演示.bat'.encode('utf-8'))
        except Exception as exc:                    # noqa: BLE001
            return _resp(500, 'Error', {'Content-Type': 'text/plain'},
                         str(exc).encode('utf-8'))
    if path == '/':
        path = '/index.html'
    fp = (WEB_DIR / path.lstrip('/')).resolve()
    if WEB_DIR.resolve() not in fp.parents or not fp.is_file():
        return _resp(404, 'Not Found',
                     {'Content-Type': 'text/plain; charset=utf-8'}, b'404')
    body = fp.read_bytes()
    ct = MIME.get(fp.suffix.lower(), 'application/octet-stream')
    return _resp(200, 'OK',
                 {'Content-Type': ct,
                  'Content-Length': str(len(body)),
                  'Cache-Control': 'no-store'}, body)


async def process_request(connection, request):
    # /ws 与 /session 是 WebSocket 升级路径：返回 None 让握手继续；
    # 其余请求走静态文件（返回 Response 即按普通 HTTP 应答）
    if request.path.split('?', 1)[0] in ('/ws', '/session'):
        return None
    return static_response(request)


# ---------------------------------------------------------------------------
# 信令（/ws?role=pc|phone&room=XXXX）：房间内转发 WebRTC offer/answer/ICE
# ---------------------------------------------------------------------------
async def _notify(ws, obj):
    try:
        await ws.send(json.dumps(obj, ensure_ascii=False))
    except (ConnectionClosed, OSError):
        pass


async def handle_signaling(ws, code, role):
    room = ROOMS.setdefault(code, {'pc': None, 'phone': None, 'sessions': []})
    if role == 'pc':
        old = room['pc']
        room['pc'] = ws
        if old is not None:
            try:
                await old.close(1000, '被新的电脑端页面取代')
            except Exception:                       # noqa: BLE001
                pass
        await _notify(ws, {'type': 'status',
                           'text': f'房间 {code} 已创建，等待手机接入…'})
    elif role == 'phone':
        # 电脑端 handler 注册可能比本连接晚一点点（两端几乎同时连入），
        # 最多等 5 秒，避免误报「房间不存在」。
        waited = 0.0
        while room['pc'] is None and waited < 5.0:
            await asyncio.sleep(0.2)
            waited += 0.2
        if room['pc'] is None:
            await _notify(ws, {'type': 'error',
                               'msg': '房间不存在：请先在电脑上打开电脑模式页面'})
            return
        old = room['phone']
        room['phone'] = ws
        if old is not None:
            try:
                await old.close(1000, '被新的手机页面取代')
            except Exception:                       # noqa: BLE001
                pass
        await _notify(ws, {'type': 'status',
                           'text': '已连上电脑端，正在建立视频通道…'})
        await _notify(room['pc'], {'type': 'peer', 'role': 'phone',
                                   'event': 'joined'})
    else:
        await _notify(ws, {'type': 'error', 'msg': '角色参数错误（role=pc/phone）'})
        return

    try:
        async for raw in ws:
            if not isinstance(raw, str):
                continue
            try:
                msg = json.loads(raw)
            except ValueError:
                continue
            if msg.get('type') != 'relay':
                continue
            peer = room['pc'] if role == 'phone' else room['phone']
            if peer is not None:
                await _notify(peer, {'type': 'relay', 'from': role,
                                     'data': msg.get('data')})
    finally:
        if role == 'pc' and room['pc'] is ws:
            room['pc'] = None
        if role == 'phone' and room['phone'] is ws:
            room['phone'] = None
        if role == 'phone' and room['pc'] is not None:
            await _notify(room['pc'], {'type': 'peer', 'role': 'phone',
                                       'event': 'left'})
        if room['pc'] is None and room['phone'] is None and not room['sessions']:
            ROOMS.pop(code, None)


# ---------------------------------------------------------------------------
# 帧会话（/session?room=XXXX）：电脑网页 <-> 推理管线
# ---------------------------------------------------------------------------
def submit_frame(sid, frame_id, sent_ts, jpeg):
    with PENDING_LOCK:
        PENDING[sid] = (frame_id, sent_ts, jpeg)    # 覆盖旧帧 = 丢帧策略
    PENDING_EV.set()


def _schedule(loop, coro):
    """安全向主事件循环投递协程（主循环已关闭时安静忽略，避免退出刷屏报错）。"""
    if loop.is_closed():
        coro.close()
        return
    try:
        asyncio.run_coroutine_threadsafe(coro, loop)
    except RuntimeError:
        coro.close()


def worker_main(loop):
    """后台推理线程：模型加载与推理必须在同一线程（CUDA 上下文绑定创建线程，
    跨线程用不同会话会卡死）。只处理每个会话的最新帧，结果交回事件循环下发。"""
    global PIPE
    load_failed = False
    try:
        PIPE.load()
        print(f'[推理] 模型加载完成：{PIPE.ready_msg}', flush=True)
        _schedule(loop, _broadcast_ready())
    except BaseException as exc:                    # noqa: BLE001  含 SystemExit（GPU 守卫）
        load_failed = True
        PIPE.ready_msg = f'模型加载失败: {exc}'
        print(f'[推理] 模型加载失败: {exc}', flush=True)
        _schedule(loop, _notify_all({
            'type': 'status', 'ready': False, 'failed': True,
            'text': f'推理模型加载失败：{exc}',
        }))

    warned_not_ready = False
    while not loop.is_closed():
        PENDING_EV.wait(timeout=1.0)
        if loop.is_closed():
            break
        with PENDING_LOCK:
            items = list(PENDING.items())
            PENDING.clear()
            PENDING_EV.clear()
        for sid, (frame_id, sent_ts, jpeg) in items:
            if load_failed or PIPE is None or not PIPE.ready:
                if not warned_not_ready:
                    print('[推理] 模型未就绪（加载中/加载失败），暂缓处理帧',
                          flush=True)
                    warned_not_ready = True
                continue
            try:
                img = cv2_decode(jpeg)
                if img is None:
                    continue
                jpg, meta = PIPE.process(img)
                _schedule(loop, deliver_result(sid, frame_id, sent_ts, meta, jpg))
                LOG_COUNTER['n'] += 1
                if LOG_COUNTER['n'] % 30 == 0:
                    print(f'[推理] 已处理 {LOG_COUNTER["n"]} 帧, '
                          f'最近 {meta.get("ms_ema"):.0f} ms/帧, '
                          f'人数 {meta.get("n_heads")}', flush=True)
            except Exception as exc:                # noqa: BLE001
                print(f'[推理异常] {exc}', flush=True)


async def _notify_all(msg):
    for ws in list(SESSIONS.values()):
        await _notify(ws, msg)


async def _broadcast_ready():
    ep = getattr(PIPE, 'actual_ep', None) or PIPE.ep
    await _notify_all({'type': 'status', 'ready': True,
                       'ep': ep, 'gaze_batch': PIPE.gaze_batch,
                       'seg_backend': PIPE.segmenter.backend_name,
                       'enable_seg': PIPE.enable_seg,
                       'text': f'推理模型已就绪（{ep} · 跟踪分割 {PIPE.segmenter.backend_name}）'})


def cv2_decode(jpeg):
    import cv2
    return cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)


async def deliver_result(sid, frame_id, sent_ts, meta, jpg):
    ws = SESSIONS.get(sid)
    if ws is None:
        return
    proc_ms = float(meta.get('ms', 0.0))
    try:
        head = HDR_OUT.pack(b'F2', frame_id, sent_ts, proc_ms)
        await ws.send(head + jpg)
        scores = {'type': 'scores', 'frame_id': frame_id,
                  **{k: v for k, v in meta.items()}}
        await ws.send(json.dumps(scores, ensure_ascii=False))
    except (ConnectionClosed, OSError):
        pass
    except Exception as exc:                        # noqa: BLE001
        print(f'[下发异常] {exc}', flush=True)


async def apply_ctrl(ws, ctrl):
    t = ctrl.get('type')
    if t == 'roi':
        try:
            clean = {}
            for name, spec in (ctrl.get('rois') or {}).items():
                box = spec.get('box')
                clean[str(name)] = {'box': [float(x) for x in box[:4]]}
        except (AttributeError, TypeError, ValueError):
            await _notify(ws, {'type': 'error', 'msg': 'ROI 格式错误'})
            return
        mode = PIPE.set_rois(clean)
        label = '课堂注意力评估' if mode == 'classroom' else \
            '展馆艺术品关注度排行' if mode == 'museum' else '未标注'
        await _notify(ws, {'type': 'status', 'rois': clean, 'mode': mode,
                           'text': f'ROI 已应用：{len(clean)} 个框 -> {label}'})
    elif t == 'reset':
        PIPE.reset_scores()
        await _notify(ws, {'type': 'status', 'text': '累计分数已重置'})
    elif t == 'reset_heat':
        PIPE.reset_heat()
        await _notify(ws, {'type': 'status', 'text': '累积热力图已重置'})
    elif t == 'resegment':
        PIPE.trigger_resegment()
        await _notify(ws, {'type': 'status', 'text': '已触发 ROI 目标重新分割'})
    elif t == 'params':
        rm = ctrl.get('right_mode')
        if rm in ('mix', 'overlay', 'gaze'):
            PIPE.right_mode = rm
        if 'heat_alpha' in ctrl:
            PIPE.heat_alpha = max(0.05, min(0.95, float(ctrl['heat_alpha'])))
        if 'decay' in ctrl:
            PIPE.decay = max(0.5, min(0.99, float(ctrl['decay'])))
        if 'enable_seg' in ctrl:
            PIPE.set_seg_options(enable_seg=ctrl.get('enable_seg'))
        await _notify(ws, {'type': 'status',
                           'enable_seg': PIPE.enable_seg,
                           'seg_backend': PIPE.segmenter.backend_name,
                           'text': f'参数已更新（模式 {PIPE.right_mode}，跟踪分割 {"开" if PIPE.enable_seg else "关"}）'})
    else:
        await _notify(ws, {'type': 'error', 'msg': f'未知指令: {t}'})


async def handle_session(ws, code, role):
    room = ROOMS.setdefault(code, {'pc': None, 'phone': None, 'sessions': []})
    sid = next(SESSION_SEQ)
    SESSIONS[sid] = ws
    room['sessions'].append(ws)
    await _notify(ws, {
        'type': 'hello',
        'ready': PIPE.ready,
        'failed': (not PIPE.ready and '失败' in str(PIPE.ready_msg)),
        'ready_msg': PIPE.ready_msg,
        'ep': getattr(PIPE, 'actual_ep', None) or PIPE.ep,
        'gaze_batch': PIPE.gaze_batch,
        'rois': PIPE.rois,
        'mode': PIPE.scorer.mode if PIPE.scorer else None,
        'right_mode': PIPE.right_mode,
        'enable_seg': PIPE.enable_seg,
        'seg_backend': PIPE.segmenter.backend_name,
        'server_origin': SERVER_ORIGIN,
    })
    try:
        async for raw in ws:
            if isinstance(raw, str):
                try:
                    ctrl = json.loads(raw)
                except ValueError:
                    continue
                await apply_ctrl(ws, ctrl)
                continue
            if isinstance(raw, (bytes, bytearray)) and len(raw) >= HDR_IN.size:
                if bytes(raw[:2]) != b'F1':
                    continue
                _, frame_id, sent_ts = HDR_IN.unpack_from(bytes(raw), 0)
                submit_frame(sid, frame_id, sent_ts, bytes(raw[HDR_IN.size:]))
    finally:
        SESSIONS.pop(sid, None)
        if ws in room['sessions']:
            room['sessions'].remove(ws)
        if room['pc'] is None and room['phone'] is None and not room['sessions']:
            ROOMS.pop(code, None)


async def ws_handler(ws):
    req = ws.request
    path = req.path.split('?', 1)[0]
    qs = parse_qs(urlparse(req.path).query)
    code = (qs.get('room', [''])[0] or 'demo').strip()[:32]
    role = (qs.get('role', [''])[0] or '').strip()
    if path == '/ws':
        await handle_signaling(ws, code, role)
    elif path == '/session':
        await handle_session(ws, code, role)
    else:
        await ws.close(1008, 'unknown path')


# ---------------------------------------------------------------------------
# 启动
# ---------------------------------------------------------------------------
async def amain(args):
    global PIPE, SERVER_ORIGIN
    ip = args.host_ip or lan_ip()

    sslctx = None
    scheme = 'https'
    if not args.http_only:
        ensure_cert(ip)
        sslctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
        sslctx.load_cert_chain(str(CERT_PEM), str(KEY_PEM))
    else:
        scheme = 'http'

    PIPE = LivePipeline(ep=args.ep, detector=args.detector or None,
                        gazelle=args.gazelle or None,
                        gaze_batch=args.gaze_batch)

    loop = asyncio.get_running_loop()
    url = f'{scheme}://{ip}:{args.port}'
    SERVER_ORIGIN = url

    # 先绑定端口，成功后再启动 CUDA 加载线程和打开浏览器（避免端口冲突时白加载模型）
    try:
        server_cm = serve(ws_handler, '0.0.0.0', args.port, ssl=sslctx,
                          process_request=process_request,
                          compression=None, max_size=16 * 1024 * 1024)
        async with server_cm:
            print('=' * 66)
            print('  GazeFollow 跨端实时演示服务器（方案B：网页跨端 + 本地CUDA推理）')
            print('-' * 66)
            print(f'  电脑端页面 : {url}/')
            print(f'  手机端地址 : {url}/?role=phone&room=<电脑页面显示的房号>')
            print(f'  推理后端   : {args.ep}   端口 {args.port}')
            if not args.http_only:
                print('  证书提示   : 手机首次打开会提示证书不受信任，点「继续访问」即可')
                print('               （不点的话摄像头权限会被浏览器拦截）')
            else:
                print('  HTTP 调试  : 未启用 HTTPS，手机端摄像头不可用，仅供本机 localhost 测试')
            print('=' * 66, flush=True)

            # 模型加载 + 推理在同一个后台线程里完成（CUDA 上下文绑定创建线程）
            threading.Thread(target=worker_main, args=(loop,), daemon=True).start()
            if not args.no_browser:
                threading.Timer(1.2, lambda: webbrowser.open(f'{url}/')).start()

            await asyncio.Future()          # 一直运行，Ctrl+C 退出
    except OSError as exc:
        if getattr(exc, 'winerror', None) == 10048 or exc.errno in (98, 48, 10048):
            print(f'\n[错误] 端口 {args.port} 已被占用！')
            print('       请先关闭之前已打开的「GazeFollow 跨端实时演示服务器」黑窗口，')
            print(f'       或换个端口运行：python server.py --port {args.port + 1}\n',
                  flush=True)
            sys.exit(1)
        raise


def main():
    ap = argparse.ArgumentParser(description='跨端实时演示一体化服务器')
    ap.add_argument('--port', type=int, default=DEFAULT_PORT)
    ap.add_argument('--host-ip', default='', help='手动指定局域网 IP（默认自动探测）')
    ap.add_argument('--http-only', action='store_true',
                    help='不启用 HTTPS（仅本机 localhost 调试，手机摄像头不可用）')
    ap.add_argument('--no-browser', action='store_true',
                    help='启动时不自动打开电脑端页面')
    ap.add_argument('--ep', default='cuda', choices=['cuda', 'tensorrt', 'cpu'])
    ap.add_argument('--detector', default='',
                    help='DEIMv2 ONNX 路径（默认 gazelle-dinov3 目录）')
    ap.add_argument('--gazelle', default='',
                    help='Gazelle ONNX 路径（默认 gazelle-dinov3 目录）')
    ap.add_argument('--gaze-batch', type=int, default=4,
                    help='视线模型每批人头数（别调大，>=5 会慢 30 倍）')
    args = ap.parse_args()
    try:
        asyncio.run(amain(args))
    except KeyboardInterrupt:
        print('\n已停止服务器')


if __name__ == '__main__':
    main()
