# -*- coding: utf-8 -*-
"""生成局域网自签名证书（手机摄像头权限必需 HTTPS）

为什么需要：getUserMedia 只在 secure context 下可用。手机通过局域网 IP 访问
http://192.168.x.x 不是 secure context，Chrome 会直接拒绝摄像头权限。
给服务器配上自签名 HTTPS 后，手机首次访问点一次「继续访问」即可正常使用。

用法：
    python gen_cert.py [局域网IP]      # 缺省自动探测本机局域网 IP

输出：
    cert/cert.pem   cert/key.pem       # server.py 启动时自动使用
"""
import datetime
import ipaddress
import socket
import sys
from pathlib import Path

from cryptography import x509
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import rsa
from cryptography.x509.oid import NameOID

HERE = Path(__file__).resolve().parent
CERT_DIR = HERE / 'cert'
CERT_PEM = CERT_DIR / 'cert.pem'
KEY_PEM = CERT_DIR / 'key.pem'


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


def make_cert(cert_path, key_path, ip, days=3650):
    """生成一张含 localhost / 127.0.0.1 / 局域网 IP 三个 SAN 的自签名证书。"""
    key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    name = x509.Name([
        x509.NameAttribute(NameOID.COMMON_NAME, f'GazeFollow Live Demo {ip}'),
    ])
    san = x509.SubjectAlternativeName([
        x509.DNSName('localhost'),
        x509.IPAddress(ipaddress.ip_address('127.0.0.1')),
        x509.IPAddress(ipaddress.ip_address(ip)),
    ])
    now = datetime.datetime.now(datetime.timezone.utc)
    cert = (
        x509.CertificateBuilder()
        .subject_name(name)
        .issuer_name(name)
        .public_key(key.public_key())
        .serial_number(x509.random_serial_number())
        .not_valid_before(now - datetime.timedelta(days=1))
        .not_valid_after(now + datetime.timedelta(days=days))
        .add_extension(san, critical=False)
        .sign(key, hashes.SHA256())
    )
    cert_path = Path(cert_path)
    key_path = Path(key_path)
    cert_path.parent.mkdir(parents=True, exist_ok=True)
    cert_path.write_bytes(cert.public_bytes(serialization.Encoding.PEM))
    key_path.write_bytes(key.private_bytes(
        serialization.Encoding.PEM,
        serialization.PrivateFormat.TraditionalOpenSSL,
        serialization.NoEncryption(),
    ))
    return str(cert_path), str(key_path)


if __name__ == '__main__':
    ip = sys.argv[1] if len(sys.argv) > 1 else lan_ip()
    c, k = make_cert(CERT_PEM, KEY_PEM, ip)
    print(f'局域网 IP : {ip}')
    print(f'证书已生成: {c}')
    print(f'私钥已生成: {k}')
