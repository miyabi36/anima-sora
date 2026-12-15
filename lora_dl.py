#!/usr/bin/env python3
import os
import re
import sys
import json
import shutil
import zipfile
import tempfile
import subprocess
import urllib.request
from pathlib import Path

def download_url(url: str, dest_dir: Path, headers: dict | None = None):
    req = urllib.request.Request(url, headers=headers or {"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req) as resp:
        if "text/html" in resp.headers.get("Content-Type", "").lower():
            # 로그인 페이지 같은 웹 페이지를 LoRA 파일로 저장하지 않는다
            raise ValueError("파일 대신 웹 페이지가 왔어요 (Civitai 로그인/API 키가 필요하거나 키가 틀려요)")
        cd = resp.headers.get("Content-Disposition", "")
        m = re.search(r'filename\*?=(?:UTF-8\'\')?"?([^";\r\n]+)"?', cd)
        if m:
            filename = os.path.basename(m.group(1).strip('"'))
        else:
            filename = os.path.basename(resp.geturl().split("?")[0]) or "downloaded_lora.safetensors"
        if not any(filename.lower().endswith(ext) for ext in (".safetensors", ".pt", ".ckpt", ".zip")):
            filename += ".safetensors"
        out_path = dest_dir / filename
        print(f"[INFO] 다운로드 중 -> {out_path}")
        with open(out_path, "wb") as f:
            shutil.copyfileobj(resp, f)
    return out_path

def handle_civitai(url: str, dest_dir: Path, api_key: str):
    headers = {"User-Agent": "Mozilla/5.0"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    if "/api/download/models/" in url:
        dl_url = url
        if api_key and "token=" not in dl_url:
            sep = "&" if "?" in dl_url else "?"
            dl_url = f"{dl_url}{sep}token={api_key}"
        return download_url(dl_url, dest_dir, headers)

    m_ver = re.search(r"modelVersionId=(\d+)", url)
    if m_ver:
        ver_id = m_ver.group(1)
        dl_url = f"https://civitai.com/api/download/models/{ver_id}"
        if api_key:
            dl_url += f"?token={api_key}"
        return download_url(dl_url, dest_dir, headers)

    m_id = re.search(r"/models/(\d+)", url)
    if not m_id:
        raise ValueError("Civitai 모델 ID를 링크에서 찾을 수 없습니다.")
    model_id = m_id.group(1)
    api_url = f"https://civitai.com/api/v1/models/{model_id}"
    req = urllib.request.Request(api_url, headers=headers)
    with urllib.request.urlopen(req) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    ver_id = data["modelVersions"][0]["id"]
    dl_url = f"https://civitai.com/api/download/models/{ver_id}"
    if api_key:
        dl_url += f"?token={api_key}"
    return download_url(dl_url, dest_dir, headers)

def handle_gdrive(url: str, dest_dir: Path):
    if "/folders/" in url:
        subprocess.run([sys.executable, "-m", "gdown", "--folder", url, "-O", str(dest_dir)], check=True)
        return None
    tmp_dir = Path(tempfile.mkdtemp())
    try:
        subprocess.run(
            [sys.executable, "-m", "gdown", url, "-O", str(tmp_dir) + "/"],
            check=True,
        )
        for p in tmp_dir.iterdir():
            if p.suffix.lower() == ".zip" or zipfile.is_zipfile(p):
                with zipfile.ZipFile(p) as zf:
                    zf.extractall(tmp_dir / "unzipped")
                for f in (tmp_dir / "unzipped").rglob("*"):
                    if f.is_file() and f.suffix.lower() in (".safetensors", ".pt", ".ckpt"):
                        shutil.copy2(f, dest_dir / f.name)
                        print(f"[OK] LoRA 압축 해제 및 배치: {f.name}")
            else:
                shutil.copy2(p, dest_dir / p.name)
                print(f"[OK] LoRA 저장: {p.name}")
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)
    return None

def main():
    if len(sys.argv) < 3:
        print("사용법: add_lora.py <LORA_DIR> <URL> [CIVITAI_API_KEY]")
        sys.exit(1)
    dest_dir = Path(sys.argv[1])
    url = sys.argv[2].strip()
    api_key = sys.argv[3].strip() if len(sys.argv) > 3 else os.environ.get("CIVITAI_API_KEY", "")
    dest_dir.mkdir(parents=True, exist_ok=True)

    if "drive.google.com" in url:
        handle_gdrive(url, dest_dir)
    elif "civitai.com" in url or "civitai.red" in url:
        handle_civitai(url, dest_dir, api_key)
    else:
        if "huggingface.co" in url and "/blob/" in url:
            url = url.replace("/blob/", "/resolve/")
        download_url(url, dest_dir)
    print("[OK] 추가 LoRA 설정 완료!")

if __name__ == "__main__":
    main()
