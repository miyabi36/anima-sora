"""Google 계정 로그인(기기 코드 방식)으로 받은 Drive 토큰을 관리한다.

- 표준 라이브러리만 사용한다 (Aaa.sh가 ComfyUI 시작 전에 CLI로도 호출).
- 로그인 정보(client_id/secret, refresh_token, email)는 ~/.anima_gauth/login.enc 에
  별도 키 파일(~/.anima_gauth/key)로 암호화해 저장한다.
- 적용 시 rclone 설정 파일의 [리모트] 섹션만 로그인 토큰으로 바꾸고,
  원래 섹션(내장 토큰)은 <conf>.orig 에 보관해 로그아웃 때 되돌린다.

CLI:
  python gauth.py apply <rclone_conf> <remote>   # 로그인 정보가 있으면 적용 (없으면 종료코드 3)
"""
from __future__ import annotations

import base64
import hashlib
import hmac
import json
import os
import secrets
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

SCOPE = "openid email https://www.googleapis.com/auth/drive.file"
DEVICE_URL = "https://oauth2.googleapis.com/device/code"
TOKEN_URL = "https://oauth2.googleapis.com/token"


def store_dir() -> Path:
    d = os.environ.get("ANIMA_GAUTH_DIR", "").strip()
    return Path(d) if d else Path.home() / ".anima_gauth"


def _key() -> bytes:
    d = store_dir()
    d.mkdir(mode=0o700, parents=True, exist_ok=True)
    kf = d / "key"
    if not kf.exists():
        kf.write_bytes(secrets.token_bytes(32))
        os.chmod(kf, 0o600)
    return kf.read_bytes()


def _stream(key: bytes, nonce: bytes, n: int) -> bytes:
    out = bytearray()
    ctr = 0
    while len(out) < n:
        out += hashlib.sha256(key + nonce + ctr.to_bytes(8, "big")).digest()
        ctr += 1
    return bytes(out[:n])


def _encrypt(data: bytes) -> bytes:
    key = _key()
    nonce = secrets.token_bytes(16)
    ct = bytes(a ^ b for a, b in zip(data, _stream(key, nonce, len(data))))
    mac = hmac.new(key, nonce + ct, hashlib.sha256).digest()
    return b"AG1" + nonce + mac + ct


def _decrypt(blob: bytes) -> bytes | None:
    if not blob.startswith(b"AG1") or len(blob) < 3 + 16 + 32:
        return None
    key = _key()
    nonce, mac, ct = blob[3:19], blob[19:51], blob[51:]
    if not hmac.compare_digest(mac, hmac.new(key, nonce + ct, hashlib.sha256).digest()):
        return None
    return bytes(a ^ b for a, b in zip(ct, _stream(key, nonce, len(ct))))


def load() -> dict | None:
    f = store_dir() / "login.enc"
    if not f.exists():
        return None
    try:
        raw = _decrypt(f.read_bytes())
        data = json.loads(raw.decode("utf-8")) if raw else None
    except Exception:
        return None
    if not isinstance(data, dict) or not data.get("refresh_token"):
        return None
    return data


def save(data: dict) -> None:
    d = store_dir()
    d.mkdir(mode=0o700, parents=True, exist_ok=True)
    f = d / "login.enc"
    tmp = d / "login.enc.tmp"
    tmp.write_bytes(_encrypt(json.dumps(data).encode("utf-8")))
    os.chmod(tmp, 0o600)
    tmp.replace(f)


def delete() -> None:
    f = store_dir() / "login.enc"
    try:
        f.unlink()
    except FileNotFoundError:
        pass


# ----------------------------------------------------------------- OAuth ----
def _post(url: str, fields: dict) -> tuple[int, dict]:
    body = urllib.parse.urlencode(fields).encode("utf-8")
    req = urllib.request.Request(url, data=body, headers={"Content-Type": "application/x-www-form-urlencoded"})
    try:
        with urllib.request.urlopen(req, timeout=20) as r:
            return r.status, json.loads(r.read().decode("utf-8") or "{}")
    except urllib.error.HTTPError as e:
        try:
            return e.code, json.loads(e.read().decode("utf-8") or "{}")
        except Exception:
            return e.code, {"error": f"http_{e.code}"}


def device_start(client_id: str) -> dict:
    status, data = _post(DEVICE_URL, {"client_id": client_id, "scope": SCOPE})
    if status != 200 or "device_code" not in data:
        err = data.get("error_description") or data.get("error") or f"HTTP {status}"
        if data.get("error") in ("invalid_client", "unauthorized_client"):
            err += " (OAuth 클라이언트 유형이 'TV 및 입력 제한 기기'인지 확인하세요)"
        raise RuntimeError(err)
    return data


def _email_from_id_token(tok: str) -> str:
    try:
        payload = tok.split(".")[1]
        payload += "=" * (-len(payload) % 4)
        return json.loads(base64.urlsafe_b64decode(payload)).get("email", "")
    except Exception:
        return ""


def device_poll(client_id: str, client_secret: str, device_code: str) -> tuple[str, dict]:
    """returns (state, info). state: done / pending / slow_down / denied / expired / error"""
    status, data = _post(TOKEN_URL, {
        "client_id": client_id,
        "client_secret": client_secret,
        "device_code": device_code,
        "grant_type": "urn:ietf:params:oauth:grant-type:device_code",
    })
    if status == 200 and data.get("refresh_token"):
        info = {
            "client_id": client_id,
            "client_secret": client_secret,
            "refresh_token": data["refresh_token"],
            "access_token": data.get("access_token", ""),
            "expires_at": int(time.time()) + int(data.get("expires_in", 0) or 0),
            "email": _email_from_id_token(data.get("id_token", "")),
            "saved_at": int(time.time()),
        }
        return "done", info
    err = data.get("error", "")
    if err == "authorization_pending":
        return "pending", {}
    if err == "slow_down":
        return "slow_down", {}
    if err == "access_denied":
        return "denied", {}
    if err == "expired_token":
        return "expired", {}
    return "error", {"message": data.get("error_description") or err or f"HTTP {status}"}


# ---------------------------------------------------------- rclone 설정 ----
def _split_sections(text: str) -> list[tuple[str | None, list[str]]]:
    sections: list[tuple[str | None, list[str]]] = [(None, [])]
    for line in text.splitlines():
        s = line.strip()
        if s.startswith("[") and s.endswith("]"):
            sections.append((s[1:-1].strip(), [line]))
        else:
            sections[-1][1].append(line)
    return sections


def _section_text(remote: str, data: dict) -> str:
    exp = data.get("expires_at", 0) or 0
    access = data.get("access_token", "") if exp > time.time() + 60 else ""
    expiry = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(exp if access else 946684800))
    token = json.dumps({
        "access_token": access,
        "token_type": "Bearer",
        "refresh_token": data["refresh_token"],
        "expiry": expiry,
    }, separators=(",", ":"))
    return "\n".join([
        f"[{remote}]",
        "type = drive",
        f"client_id = {data['client_id']}",
        f"client_secret = {data.get('client_secret', '')}",
        "scope = drive.file",
        f"token = {token}",
        "team_drive =",
    ])


def _write_private(path: Path, text: str) -> None:
    old = os.umask(0o077)
    try:
        path.write_text(text, encoding="utf-8")
    finally:
        os.umask(old)
    os.chmod(path, 0o600)


def apply(conf_path: str, remote: str, data: dict | None = None) -> bool:
    """로그인 토큰으로 rclone 설정의 [remote] 섹션을 바꾼다. 원래 섹션은 .orig 에 1회 보관."""
    data = data or load()
    if not data or not conf_path or not remote:
        return False
    conf = Path(conf_path)
    text = conf.read_text(encoding="utf-8") if conf.exists() else ""
    sections = _split_sections(text)
    orig = Path(conf_path + ".orig")
    if not orig.exists():
        old = [ln for name, lines in sections if name == remote for ln in lines]
        _write_private(orig, "\n".join(old) + ("\n" if old else ""))
    orig_name = f"{remote}_orig"
    kept = ["\n".join(lines) for name, lines in sections
            if name not in (remote, orig_name) and (name or any(l.strip() for l in lines))]
    kept.append(_section_text(remote, data))
    old_text = orig.read_text(encoding="utf-8").strip("\n")
    if old_text:
        # 내장 토큰 섹션을 이름만 바꿔 남긴다 → 기존 폴더(예전 업로드)를 보기 전용으로 읽을 때 사용
        old_lines = old_text.splitlines()
        old_lines[0] = f"[{orig_name}]"
        kept.append("\n".join(old_lines))
    _write_private(conf, "\n".join(k.strip("\n") for k in kept if k.strip()) + "\n")
    return True


def restore(conf_path: str, remote: str) -> bool:
    """로그아웃: [remote] 섹션을 원래(내장 토큰) 내용으로 되돌린다."""
    if not conf_path or not remote:
        return False
    conf = Path(conf_path)
    orig = Path(conf_path + ".orig")
    if not orig.exists():
        return False
    text = conf.read_text(encoding="utf-8") if conf.exists() else ""
    kept = ["\n".join(lines) for name, lines in _split_sections(text)
            if name not in (remote, f"{remote}_orig") and (name or any(l.strip() for l in lines))]
    old = orig.read_text(encoding="utf-8").strip("\n")
    if old:
        kept.append(old)
    _write_private(conf, "\n".join(k.strip("\n") for k in kept if k.strip()) + "\n")
    orig.unlink(missing_ok=True)
    return True


def active(conf_path: str, remote: str) -> bool:
    """현재 rclone 설정이 로그인 토큰을 쓰고 있는지."""
    data = load()
    if not data or not conf_path:
        return False
    try:
        text = Path(conf_path).read_text(encoding="utf-8")
    except Exception:
        return False
    for name, lines in _split_sections(text):
        if name == remote:
            return any(l.strip() == f"client_id = {data['client_id']}" for l in lines)
    return False


def has_orig_remote(conf_path: str, remote: str) -> bool:
    """로그인 토큰을 쓰는 중이고, 예전 내장 토큰 섹션(<remote>_orig)이 남아 있는지."""
    if not active(conf_path, remote):
        return False
    try:
        text = Path(conf_path).read_text(encoding="utf-8")
    except Exception:
        return False
    return any(name == f"{remote}_orig" for name, _ in _split_sections(text))


if __name__ == "__main__":
    if len(sys.argv) >= 4 and sys.argv[1] == "apply":
        d = load()
        if not d:
            sys.exit(3)
        ok = apply(sys.argv[2], sys.argv[3], d)
        print(d.get("email", "") if ok else "")
        sys.exit(0 if ok else 1)
    print(__doc__)
    sys.exit(2)
