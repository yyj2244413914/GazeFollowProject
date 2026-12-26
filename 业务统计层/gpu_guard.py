# -*- coding: utf-8 -*-
"""GPU 后端校验（供各调用方复用，不改动 gazelle-dinov3 原版代码）。

规则：请求了 cuda/tensorrt（GPU）后端、但模型会话实际只拿到 CPU 时，视为错误——
打印原因与修复方法后退出（脚本入口用 assert_gpu_or_exit）或抛异常（服务入口用
assert_gpu_or_raise）。显式 --ep cpu 时不做校验（那是用户主动选择 CPU）。
"""
import sys

GPU_PROVIDERS = (
    'CUDAExecutionProvider',
    'TensorrtExecutionProvider',
    'ROCMExecutionProvider',
    'DmlExecutionProvider',
)

_MSG = (
    '\n' + '=' * 66 + '\n'
    '[严重错误] 请求了 GPU 推理后端，但实际回落到 CPU，已中止运行。\n'
    + '-' * 66 + '\n'
    '  请求的后端 : {req}\n'
    '  实际的后端 : {act}\n'
    '  模型文件   : {model}\n'
    + '-' * 66 + '\n'
    '  常见原因与修复：\n'
    '  1) 装的是 CPU 版 onnxruntime -> 换成 GPU 版：\n'
    '       python -m pip uninstall -y onnxruntime\n'
    '       python -m pip install onnxruntime-gpu\n'
    '  2) 缺 cuDNN 运行时（CUDA 12.x 需 cuDNN 9.x）-> 装 cuDNN 并把 bin 加进 PATH\n'
    '  3) NVIDIA 驱动过旧 -> 用 nvidia-smi 查看驱动版本并更新\n'
    '  4) 确认 GPU 可用：\n'
    '       python -c "import onnxruntime as ort; print(ort.get_available_providers())"\n'
    '     列表里必须有 CUDAExecutionProvider（或 TensorrtExecutionProvider）\n'
    '  如果确实想用 CPU 跑（速度会慢很多），请显式加参数 --ep cpu。\n'
    + '=' * 66
)


def check_gpu(requested_ep, actual_providers, model_path=''):
    """正常返回 None；请求 GPU 却只拿到 CPU 时返回错误信息字符串。"""
    if requested_ep not in ('cuda', 'tensorrt'):
        return None
    actual = list(actual_providers or [])
    if any(p in actual for p in GPU_PROVIDERS):
        return None
    return _MSG.format(req=requested_ep,
                       act=sorted(actual) or ['<无>'],
                       model=model_path or '<未知>')


def assert_gpu_or_exit(requested_ep, actual_providers, model_path=''):
    msg = check_gpu(requested_ep, actual_providers, model_path)
    if msg:
        print(msg, file=sys.stderr, flush=True)
        sys.exit(1)


def assert_gpu_or_raise(requested_ep, actual_providers, model_path=''):
    msg = check_gpu(requested_ep, actual_providers, model_path)
    if msg:
        raise RuntimeError(msg)
