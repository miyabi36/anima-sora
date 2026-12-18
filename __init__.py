"""
ComfyUI-AnimaMobileUI (v3 - NAI-SORA + Dynamic Wildcard Manager & Generator)
Serves a mobile-first block prompt & dynamic wildcard studio on ComfyUI's
existing port (8188) at `/mobile` and `/mobile/`, compatible with reverse
proxies such as code-server `/proxy/8188/mobile`.
"""

import asyncio
import base64
import io
import threading
import urllib.request
import csv
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
import uuid
import re
import tempfile
import zipfile
from pathlib import Path
from aiohttp import web, ClientSession, ClientTimeout

import folder_paths
import nodes
from server import PromptServer

try:
    import yaml as _pyyaml
except Exception:
    _pyyaml = None

EXT_DIR = Path(__file__).resolve().parent
WEB_DIR = EXT_DIR / "web"
DEFAULT_PRESETS_PATH = EXT_DIR / "default_presets.json"
USER_PRESETS_PATH = EXT_DIR / "user_presets.json"
DRIVE_RESTORED_FLAG = EXT_DIR / ".drive_presets_restored"

NODE_CLASS_MAPPINGS = {}
NODE_DISPLAY_NAME_MAPPINGS = {}

# /ipad 세션 캐시: 생성 직후 사본을 RAM(/dev/shm)에 잠깐 두고, UI가 가져가면 즉시 삭제.
# output 폴더 밖이라 cloud_watcher(업로드·즉시 삭제) 대상이 아니다.
import time as _time
UI_CACHE_DIR = Path("/dev/shm/.anima_ui_cache") if os.path.isdir("/dev/shm") and os.access("/dev/shm", os.W_OK) \
    else Path(__import__("tempfile").gettempdir()) / ".anima_ui_cache"
UI_CACHE_TTL = 15 * 60  # UI가 가져가지 않은 사본은 15분 뒤 정리
NOSTAMP_DIR = UI_CACHE_DIR.parent / ".anima_nostamp"


def _prune_ui_cache() -> None:
    try:
        now = _time.time()
        for f in UI_CACHE_DIR.glob("*"):
            if f.is_file() and now - f.stat().st_mtime > UI_CACHE_TTL:
                f.unlink(missing_ok=True)
    except Exception:
        pass


CLOUD_SAVE_PATH = EXT_DIR / "cloud_save.json"


def _cloud_save_on() -> bool:
    """클라우드(구글 드라이브) 저장 스위치. 꺼져 있는 동안 만든 사진은 업로드하지 않는다. 기본 켜짐."""
    try:
        return bool(json.loads(CLOUD_SAVE_PATH.read_text(encoding="utf-8")).get("on", True))
    except Exception:
        return True


def _pose_dir() -> Path:
    """포즈 시트 전용 저장 폴더. output 밖이라 cloud_watcher(업로드·즉시 삭제) 대상이 아니다."""
    d = Path(folder_paths.get_output_directory()).resolve().parent / "pose_sheets"
    d.mkdir(parents=True, exist_ok=True)
    return d


class AnimaSaveImage:
    """다이나믹 프롬프트가 풀린 최종 긍정 프롬프트만 메타데이터로 저장하는 저장 노드.
    워크플로·{a|b}·__와일드카드__ 원문은 저장하지 않으며 --disable-metadata 와 무관하게 동작한다."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "images": ("IMAGE",),
                "filename_prefix": ("STRING", {"default": "anima_random"}),
                "format": (["webp", "png"],),
                "quality": ("INT", {"default": 90, "min": 1, "max": 100}),
            },
            "optional": {
                "positive": ("STRING", {"multiline": True, "default": ""}),
                "negative": ("STRING", {"multiline": True, "default": ""}),
                "settings": ("STRING", {"multiline": False, "default": ""}),
                "add_counter": ("BOOLEAN", {"default": True}),
                "drive_stamp": ("BOOLEAN", {"default": True}),
                "overwrite": ("BOOLEAN", {"default": False}),
                "keep_local": ("BOOLEAN", {"default": False}),
            },
        }

    RETURN_TYPES = ()
    FUNCTION = "save"
    OUTPUT_NODE = True
    CATEGORY = "image/AnimaMobileUI"

    def save(self, images, filename_prefix="anima_random", format="webp", quality=90, positive="", negative="", settings="", add_counter=True, drive_stamp=True, overwrite=False, keep_local=False):
        import numpy as np
        from PIL import Image
        from PIL.PngImagePlugin import PngInfo

        params = (positive or "").strip()
        neg = (negative or "").strip()
        if neg:
            # A1111 형식: 대부분의 뷰어·태그 리더가 이 줄을 부정 프롬프트로 읽는다
            params = f"{params}\nNegative prompt: {neg}" if params else f"Negative prompt: {neg}"
        st = " ".join((settings or "").split())
        if st:
            # A1111 형식의 마지막 줄: Steps / Sampler / CFG / Seed / Size / Model / LoRA ...
            params = f"{params}\n{st}" if params else st
        # keep_local: output 폴더 밖(ComfyUI/pose_sheets)에 저장 -> cloud_watcher 가 올리거나 지우지 않는다 (포즈 시트용)
        out_dir = str(_pose_dir()) if keep_local else folder_paths.get_output_directory()
        h, w = images[0].shape[0], images[0].shape[1]
        full_folder, filename, counter, subfolder, _ = folder_paths.get_save_image_path(filename_prefix, out_dir, w, h)
        ext = "png" if format == "png" else "webp"
        results = []
        for img in images:
            arr = img.cpu().numpy() if hasattr(img, "cpu") else np.asarray(img)
            pil = Image.fromarray(np.clip(arr * 255.0, 0, 255).astype(np.uint8))
            if add_counter:
                fname = f"{filename}_{counter:05}_.{ext}"
            else:
                fname, k = f"{filename}.{ext}", 2          # 번호 없이: 같은 이름이 있으면 -2, -3 … (overwrite 면 그대로 덮어씀)
                while not overwrite and os.path.exists(os.path.join(full_folder, fname)):
                    fname = f"{filename}-{k}.{ext}"; k += 1
            path = os.path.join(full_folder, fname)
            if not keep_local and not _cloud_save_on():
                # 클라우드 저장 꺼짐: 업로드 감시자가 이 사진을 올리지 않고 건너뛰게 표식 (사이트 캐시에만 남음)
                try:
                    _skip = Path("/dev/shm/.anima_skipupload") if Path("/dev/shm").is_dir() else Path(tempfile.gettempdir()) / ".anima_skipupload"
                    _skip.mkdir(parents=True, exist_ok=True)
                    (_skip / fname).touch()
                    (_skip / Path(fname).with_suffix(".webp").name).touch()
                except Exception:
                    pass
            if not keep_local and not drive_stamp:
                # 업로드 감시자에게 "드라이브 이름에 시각을 붙이지 말 것"을 알리는 표식
                try:
                    NOSTAMP_DIR.mkdir(parents=True, exist_ok=True)
                    (NOSTAMP_DIR / fname).touch()
                except Exception:
                    pass
            if ext == "png":
                info = PngInfo()
                if params:
                    info.add_text("parameters", params)
                pil.save(path, pnginfo=info, compress_level=4)
            else:
                kw = {"format": "WEBP", "quality": int(quality), "method": 4}
                if params:
                    exif = Image.Exif()
                    exif.get_ifd(0x8769)[0x9286] = b"UNICODE\x00" + params.encode("utf-16-be")
                    kw["exif"] = exif.tobytes()
                pil.save(path, **kw)
            entry = {"filename": fname, "subfolder": subfolder, "type": "pose" if keep_local else "output"}
            try:
                if keep_local:
                    raise RuntimeError("no ui cache for pose sheets")
                UI_CACHE_DIR.mkdir(parents=True, exist_ok=True)
                _prune_ui_cache()
                cache_name = f"{int(_time.time() * 1000)}_{fname}"
                shutil.copyfile(path, UI_CACHE_DIR / cache_name)
                entry["cache"] = cache_name
            except Exception:
                pass
            results.append(entry)
            counter += 1
        return {"ui": {"images": results}}


NODE_CLASS_MAPPINGS["AnimaSaveImage"] = AnimaSaveImage
NODE_DISPLAY_NAME_MAPPINGS["AnimaSaveImage"] = "Anima Save Image (최종 프롬프트만)"

FALLBACK_TAGS = [
    ("1girl", 0, 5000000), ("solo", 0, 4200000), ("long_hair", 0, 3900000),
    ("looking_at_viewer", 0, 2800000), ("blush", 0, 2600000), ("smile", 0, 2500000),
    ("short_hair", 0, 2200000), ("open_mouth", 0, 2100000), ("blue_eyes", 0, 1800000),
    ("blonde_hair", 0, 1750000), ("brown_hair", 0, 1700000), ("black_hair", 0, 1650000),
    ("red_eyes", 0, 1500000), ("white_hair", 0, 1400000), ("silver_hair", 0, 1200000),
    ("twintails", 0, 1100000), ("school_uniform", 0, 1050000), ("dress", 0, 1000000),
    ("upper_body", 0, 950000), ("full_body", 0, 900000), ("masterpiece", 5, 900000),
    ("best_quality", 5, 880000), ("highres", 5, 3500000), ("absurdres", 5, 1600000),
    ("newest", 5, 700000), ("year2024", 5, 650000), ("score_7", 5, 500000),
    ("cinematic_lighting", 0, 450000), ("depth_of_field", 0, 420000),
    ("cherry_blossoms", 0, 400000), ("sunset", 0, 380000), ("night_sky", 0, 360000),
    ("cat_ears", 0, 720000), ("animal_ears", 0, 850000), ("sitting", 0, 1300000),
    ("standing", 0, 1250000), ("looking_back", 0, 520000), ("dutch_angle", 0, 310000),
    ("hatsune_miku", 4, 340000), ("vocaloid", 3, 410000),
]

_TAG_DB: list[tuple[str, str, int, int]] | None = None
_TAG_DB_SOURCE: str = "fallback"


def _get_dp_wildcards_dir() -> Path:
    """Locate ComfyUI/custom_nodes/comfyui-dynamicprompts/wildcards (or case-variant)."""
    custom_nodes = EXT_DIR.parent
    for name in ("comfyui-dynamicprompts", "ComfyUI-DynamicPrompts"):
        cand = custom_nodes / name
        if cand.is_dir():
            wc = cand / "wildcards"
            wc.mkdir(parents=True, exist_ok=True)
            return wc
    wc = custom_nodes / "comfyui-dynamicprompts" / "wildcards"
    wc.mkdir(parents=True, exist_ok=True)
    return wc


def _parse_yaml_fallback(text: str) -> dict:
    """Pure-Python fallback parser for 2-level wildcard YAML files."""
    out: dict = {}
    ct = None
    cs = None
    for line in text.splitlines():
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        if not line.startswith(" ") and line.rstrip().endswith(":"):
            ct = line.rstrip()[:-1].strip().strip('"').strip("'")
            out.setdefault(ct, {})
            cs = None
            continue
        if line.startswith("  ") and not line.startswith("    ") and line.rstrip().endswith(":") and ct:
            cs = line.strip()[:-1].strip().strip('"').strip("'")
            out[ct].setdefault(cs, [])
            continue
        stripped = line.lstrip()
        if stripped.startswith("- ") and ct:
            val = stripped[2:].strip()
            if (val.startswith('"') and val.endswith('"')) or (val.startswith("'") and val.endswith("'")):
                try:
                    val = json.loads(val) if val.startswith('"') else val[1:-1]
                except Exception:
                    val = val[1:-1]
            if cs is None:
                if isinstance(out[ct], dict):
                    out[ct] = []
                out[ct].append(val)
            else:
                out[ct][cs].append(val)
    return out


def _flatten_yaml_tree(obj: object, prefix: str = "") -> dict[str, dict[str, list[str]]]:
    """Normalize arbitrary nested YAML dicts into {top_group: {sub_key: [str, ...]}}."""
    result: dict[str, dict[str, list[str]]] = {}

    def walk(node: object, path_parts: list[str]) -> None:
        if isinstance(node, list):
            items = [str(x).strip() for x in node if x is not None and str(x).strip()]
            if not items:
                return
            if len(path_parts) >= 2:
                top = path_parts[0]
                sub = "/".join(path_parts[1:])
            elif len(path_parts) == 1:
                top = path_parts[0]
                sub = "all"
            else:
                top, sub = "default", "all"
            result.setdefault(top, {})[sub] = items
        elif isinstance(node, dict):
            for k, v in node.items():
                walk(v, path_parts + [str(k)])

    walk(obj, [prefix] if prefix else [])
    return result


def _load_dynamic_wildcards() -> dict:
    wc_dir = _get_dp_wildcards_dir()
    tree: dict[str, dict[str, list[str]]] = {}
    files_info: list[dict] = []

    if wc_dir.is_dir():
        for p in sorted(wc_dir.rglob("*")):
            if not p.is_file() or p.name.startswith("."):
                continue
            rel = p.relative_to(wc_dir).as_posix()
            ext = p.suffix.lower()
            files_info.append({"name": rel, "size": p.stat().st_size})
            if ext in (".yaml", ".yml"):
                text = p.read_text(encoding="utf-8", errors="ignore")
                parsed = None
                if _pyyaml is not None:
                    try:
                        parsed = _pyyaml.safe_load(text)
                    except Exception:
                        parsed = None
                if not isinstance(parsed, dict):
                    parsed = _parse_yaml_fallback(text)
                norm = _flatten_yaml_tree(parsed)
                for top, subs in norm.items():
                    tree.setdefault(top, {}).update(subs)
            elif ext == ".txt":
                lines = [
                    ln.strip()
                    for ln in p.read_text(encoding="utf-8", errors="ignore").splitlines()
                    if ln.strip() and not ln.strip().startswith("#")
                ]
                if lines:
                    parts = Path(rel).with_suffix("").parts
                    top = parts[0] if len(parts) > 1 else "txt_wildcards"
                    sub = "/".join(parts[1:]) if len(parts) > 1 else parts[0]
                    tree.setdefault(top, {})[sub] = lines

    return {
        "dir": str(wc_dir),
        "files": files_info,
        "tree": tree,
    }


def _find_danbooru_csv() -> Path | None:
    comfy_root = EXT_DIR.parent.parent
    candidates = [
        EXT_DIR / "danbooru.csv",
        comfy_root / "user" / "__easyuse_anima" / "autocomplete" / "danbooru.csv",
        comfy_root / "custom_nodes" / "ComfyUI-Custom-Scripts" / "web" / "js" / "assets" / "danbooru.csv",
        comfy_root / "custom_nodes" / "ComfyUI-EasyUseAnima" / "danbooru.csv",
    ]
    for p in candidates:
        if p.exists() and p.stat().st_size > 1024:
            return p
    return None


def _ensure_tag_db() -> list[tuple[str, str, int, int]]:
    global _TAG_DB, _TAG_DB_SOURCE
    if _TAG_DB is not None:
        return _TAG_DB
    csv_path = _find_danbooru_csv()
    rows: list[tuple[str, str, int, int]] = []
    if csv_path is not None:
        try:
            with csv_path.open("r", encoding="utf-8", errors="ignore") as f:
                for row in csv.reader(f):
                    if not row:
                        continue
                    tag = row[0].strip()
                    if not tag:
                        continue
                    cat = int(row[1]) if len(row) > 1 and row[1].strip().isdigit() else 0
                    cnt = int(row[2]) if len(row) > 2 and row[2].strip().isdigit() else 0
                    aliases = row[3].strip().lower() if len(row) > 3 else ""
                    rows.append((tag, aliases, cat, cnt))
            rows.sort(key=lambda x: x[3], reverse=True)
            _TAG_DB = rows
            _TAG_DB_SOURCE = csv_path.name
            print(f"[AnimaMobileUI] Loaded {len(rows):,} Danbooru tags from {csv_path}")
            return _TAG_DB
        except Exception as exc:
            print(f"[AnimaMobileUI] Failed to read {csv_path}: {exc}")
    _TAG_DB = [(t, "", c, n) for (t, c, n) in FALLBACK_TAGS]
    _TAG_DB_SOURCE = "fallback"
    return _TAG_DB


def _search_tags(query: str, limit: int = 20) -> list[dict]:
    db = _ensure_tag_db()
    q_raw = query.strip().lower()
    if not q_raw:
        return []
    q_under = q_raw.replace(" ", "_")
    q_space = q_raw.replace("_", " ")
    prefix_hits: list[dict] = []
    sub_hits: list[dict] = []
    for tag, aliases, cat, cnt in db:
        tl = tag.lower()
        if tl.startswith(q_under) or tl.startswith(q_space):
            prefix_hits.append({"tag": tag, "category": cat, "count": cnt})
            if len(prefix_hits) >= limit:
                break
        elif len(sub_hits) < limit:
            if (q_under in tl) or (aliases and (q_under in aliases or q_space in aliases)):
                sub_hits.append({"tag": tag, "category": cat, "count": cnt})
    return (prefix_hits + sub_hits)[:limit]


def _list_wildcard_keys() -> list[str]:
    data = _load_dynamic_wildcards()
    keys: set[str] = set()
    for top, subs in data["tree"].items():
        for sub in subs.keys():
            keys.add(f"__{top}/{sub}__")
    return sorted(keys)


def _merge_new_defaults(user: dict, default: dict) -> bool:
    """새 버전 기본 예시 중 사용자가 아직 받아본 적 없는 것만 추가한다.
    사용자가 지운 예시는 다시 넣지 않고, 사용자가 만든 블록·수정 내용은 건드리지 않는다."""
    import re as _re
    changed = False
    meta_keys = ("seeded_default_ids", "retired_applied")
    seeded = set(user.get("seeded_default_ids") or default.get("legacy_default_ids") or [])
    retired = set(default.get("retired_default_ids") or []) - set(user.get("retired_applied") or [])
    base = lambda n: _re.sub(r"\s*\(\d+\)$", "", n or "")
    ucats = {c.get("id"): c for c in user.setdefault("categories", [])}
    for dc in default.get("categories", []):
        uc = ucats.get(dc.get("id"))
        if uc is None:
            # 새 카테고리는 기본 순서대로 바로 앞 카테고리 뒤에 끼운다
            pos = len(user["categories"])
            dids = [c.get("id") for c in default.get("categories", [])]
            for prev in reversed(dids[:dids.index(dc.get("id"))]):
                hit = [i for i, c in enumerate(user["categories"]) if c.get("id") == prev]
                if hit:
                    pos = hit[0] + 1
                    break
            user["categories"].insert(pos, json.loads(json.dumps(dc)))
            ucats[dc.get("id")] = user["categories"][pos]
            changed = True
            continue
        have = {b.get("id") for b in uc.setdefault("blocks", [])}
        fresh = [dict(b) for b in dc.get("blocks", []) if b.get("id") not in have and b.get("id") not in seeded]
        if fresh:
            # 이번에 새로 들어온 예시는 카테고리 맨 위에 (기본 파일에 적힌 순서 그대로)
            uc["blocks"][:0] = fresh
            changed = True
        if uc.get("name") != dc.get("name") and base(uc.get("name")) == base(dc.get("name")):
            uc["name"] = dc.get("name")   # 예: "자세 (170)" -> "자세"
            changed = True
    # 기본 예시 이름·설명 수정: 이름을 옛 기본값 그대로 둔 블록만 바꾼다
    for bid, upd in (default.get("default_block_updates") or {}).items():
        for uc in user["categories"]:
            for ub in uc.get("blocks", []):
                if ub.get("id") != bid:
                    continue
                if ub.get("label") == upd.get("from_label"):
                    ub["label"] = upd.get("label", ub["label"])
                    changed = True
                if upd.get("desc") and not ub.get("desc") and ub.get("label") == upd.get("label"):
                    ub["desc"] = upd["desc"]
                    changed = True
    # 기본 예시 태그 수정: 사용자가 손대지 않은(옛 기본값 그대로인) 블록만 새 값으로 바꾼다
    for bid, upd in (default.get("default_tag_updates") or {}).items():
        for uc in user["categories"]:
            for ub in uc.get("blocks", []):
                if ub.get("id") == bid and ub.get("tags") == upd.get("from"):
                    ub["tags"] = upd.get("to", ub["tags"])
                    changed = True
                if ub.get("id") == bid and upd.get("uc_from") is not None and ub.get("uc") == upd.get("uc_from"):
                    ub["uc"] = upd.get("uc_to", ub["uc"])
                    changed = True
    if retired:
        for uc in user["categories"]:
            n = len(uc.get("blocks", []))
            uc["blocks"] = [b for b in uc.get("blocks", []) if b.get("id") not in retired]
            changed = changed or len(uc["blocks"]) != n
        user["retired_applied"] = sorted(set(user.get("retired_applied") or []) | retired)
        changed = True
    # 예전 기본값에서 별표가 붙어 나왔던 예시는 한 번만 별표 해제 (사용자가 직접 단 별표는 유지)
    unfav = set(default.get("default_unfav_ids") or [])
    if unfav and not user.get("default_unfav_applied"):
        for uc in user["categories"]:
            for b in uc.get("blocks", []):
                if b.get("id") in unfav and b.get("fav"):
                    b["fav"] = False
        user["default_unfav_applied"] = True
        changed = True
    all_ids = {b.get("id") for c in default.get("categories", []) for b in c.get("blocks", [])}
    if not all_ids <= set(user.get("seeded_default_ids") or []):
        user["seeded_default_ids"] = sorted(set(user.get("seeded_default_ids") or []) | all_ids | seeded)
        changed = True
    return changed


# 드라이브에는 내 것만: 손대지 않은 내장 블록은 번호(id)만 적고 내용은 default_presets.json 에서 되살린다
def _default_blocks() -> dict:
    default = json.loads(DEFAULT_PRESETS_PATH.read_text(encoding="utf-8"))
    return {b["id"]: b for c in default.get("categories", []) for b in c.get("blocks", []) if b.get("id")}


def _pack_presets(data: dict) -> dict:
    base = _default_blocks()
    cats = [{**c, "blocks": [b["id"] if isinstance(b, dict) and base.get(b.get("id")) == b else b for b in c.get("blocks", [])]}
            for c in data.get("categories", [])]
    return {**data, "categories": cats, "compact_defaults": 1}


def _unpack_presets(data: dict) -> dict:
    if not data.get("compact_defaults"):
        return data
    base = _default_blocks()
    cats = [{**c, "blocks": [b if isinstance(b, dict) else base[b] for b in c.get("blocks", []) if isinstance(b, dict) or b in base]}
            for c in data.get("categories", [])]
    return {**{k: v for k, v in data.items() if k != "compact_defaults"}, "categories": cats}


def _packed_bytes(data: dict) -> bytes:
    packed = _pack_presets(data)
    if _unpack_presets(packed) != data:     # 그대로 되살아나지 않으면 통째로 올림
        packed = data
    return json.dumps(packed, ensure_ascii=False).encode("utf-8")


def _load_presets() -> dict:
    if USER_PRESETS_PATH.exists():
        try:
            user = _unpack_presets(json.loads(USER_PRESETS_PATH.read_text(encoding="utf-8")))
            try:
                default = json.loads(DEFAULT_PRESETS_PATH.read_text(encoding="utf-8"))
                if DRIVE_RESTORED_FLAG.exists():
                    # 설치 스크립트가 드라이브(구글 로그인으로 저장한 사본)에서 프리셋을 통째로 가져온 직후:
                    # 기본 예시를 합치지 않고 그 파일 그대로 쓴다 (이후 업데이트부터 새 기본 예시를 합침)
                    ids = {b.get("id") for c in default.get("categories", []) for b in c.get("blocks", [])}
                    if not ids <= set(user.get("seeded_default_ids") or []):
                        user["seeded_default_ids"] = sorted(set(user.get("seeded_default_ids") or []) | ids)
                        _save_presets(user)
                    DRIVE_RESTORED_FLAG.unlink(missing_ok=True)
                elif _merge_new_defaults(user, default):
                    _save_presets(user)
                    _sync_presets_to_gdrive()
            except Exception:
                pass
            return user
        except Exception:
            pass
    if DEFAULT_PRESETS_PATH.exists():
        try:
            return json.loads(DEFAULT_PRESETS_PATH.read_text(encoding="utf-8"))
        except Exception:
            pass
    return {"categories": [], "saved_sets": [], "wildcards": {}}


def _save_presets(data: dict) -> None:
    USER_PRESETS_PATH.write_text(
        json.dumps(data, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


# ---- 프리셋 보호: 오래된 화면이 최신 블록을 덮어쓰지 못하게 (rev 검사) + 자동 백업 ----
_PRESETS_LOCK = threading.Lock()
PRESET_BACKUP_DIR = EXT_DIR / "preset_backups"
_PRESET_BACKUP_EVERY = 600     # 같은 10분 안에서는 백업을 새로 만들지 않음
_PRESET_BACKUP_KEEP = 30


def _backup_user_presets() -> None:
    """저장으로 덮어쓰기 전에 현재 파일을 10분에 한 번 복사해 둔다 (최근 30개 보관)"""
    try:
        if not USER_PRESETS_PATH.exists():
            return
        PRESET_BACKUP_DIR.mkdir(exist_ok=True)
        olds = sorted(PRESET_BACKUP_DIR.glob("user_presets_*.json"))
        if olds and time.time() - olds[-1].stat().st_mtime < _PRESET_BACKUP_EVERY:
            return
        shutil.copy2(USER_PRESETS_PATH, PRESET_BACKUP_DIR / time.strftime("user_presets_%Y%m%d_%H%M%S.json"))
        for f in olds[: max(0, len(olds) + 1 - _PRESET_BACKUP_KEEP)]:
            f.unlink(missing_ok=True)
    except Exception as exc:
        print(f"[AnimaMobileUI] preset backup failed: {exc}")


def _safe_list(folder_name: str) -> list[str]:
    try:
        items = folder_paths.get_filename_list(folder_name)
        return sorted(items) if items else []
    except Exception:
        return []


def _inspect_rtx_schema() -> dict:
    cls = nodes.NODE_CLASS_MAPPINGS.get("RTXVideoSuperResolution")
    if cls is None:
        return {"installed": False, "is_v3_combo": True}
    is_v3_combo = hasattr(cls, "define_schema") or hasattr(cls, "GET_SCHEMA")
    try:
        inp = cls.INPUT_TYPES()
        req = inp.get("required", {})
        if "resize_type" in req and isinstance(req["resize_type"], tuple):
            if req["resize_type"][0] == "COMFY_DYNAMICCOMBO_V3":
                is_v3_combo = True
    except Exception:
        pass
    return {"installed": True, "is_v3_combo": is_v3_combo}


def _get_ksampler_choices() -> tuple[list[str], list[str]]:
    samplers = ["er_sde", "euler", "euler_ancestral", "dpmpp_2m", "dpmpp_2m_sde", "res_multistep"]
    schedulers = ["simple", "normal", "karras", "sgm_uniform", "beta", "ddim_uniform"]
    cls = nodes.NODE_CLASS_MAPPINGS.get("KSampler")
    if cls is not None:
        try:
            req = cls.INPUT_TYPES().get("required", {})
            if "sampler_name" in req and isinstance(req["sampler_name"][0], (list, tuple)):
                samplers = list(req["sampler_name"][0])
            if "scheduler" in req and isinstance(req["scheduler"][0], (list, tuple)):
                schedulers = list(req["scheduler"][0])
        except Exception:
            pass
    return samplers, schedulers



def _rclone_base_cmd() -> list[str] | None:
    target = os.environ.get("ANIMA_RCLONE_TARGET", "").strip()
    if not target:
        return None
    cmd = ["rclone"]
    conf = os.environ.get("ANIMA_RCLONE_CONF", "").strip()
    if conf and Path(conf).exists():
        cmd += ["--config", conf]
    return cmd


_PRESET_SYNC = {"ok": None, "at": 0.0, "err": ""}
_DRIVE_GUARD = {"checked": False}


def _guard_drive_presets(cmd: list, target: str, local: dict) -> None:
    """이 서버가 켜진 뒤 처음 드라이브에 올릴 때 한 번: 드라이브 쪽이 더 크거나(rev) 블록이 더 많으면
    덮어쓰기 전에 user_presets.before-<시각>.json 으로 보관한다 (새 PC가 빈 블록으로 덮어쓰는 사고 방지)."""
    if _DRIVE_GUARD["checked"]:
        return
    try:
        r = subprocess.run(cmd + ["cat", f"{target}/user_presets.json"], capture_output=True, timeout=60)
        if r.returncode != 0 or not r.stdout:
            _DRIVE_GUARD["checked"] = True   # 드라이브에 아직 없음
            return
        drive = _unpack_presets(json.loads(r.stdout.decode("utf-8")))
        count = lambda d: sum(len(c.get("blocks") or []) for c in d.get("categories") or [])
        if int(drive.get("rev") or 0) > int(local.get("rev") or 0) or count(drive) > count(local):
            name = time.strftime("user_presets.before-%Y%m%d-%H%M%S.json")
            b = subprocess.run(cmd + ["copyto", f"{target}/user_presets.json", f"{target}/{name}"], capture_output=True, timeout=120)
            if b.returncode != 0:
                raise RuntimeError("드라이브 블록 보관 실패")
            print(f"[AnimaMobileUI] 드라이브 블록이 더 많아 덮어쓰기 전에 {name} 으로 보관했습니다")
        _DRIVE_GUARD["checked"] = True
    except Exception as exc:
        print(f"[AnimaMobileUI] 드라이브 블록 확인 실패: {exc}")
        raise


def _sync_presets_to_gdrive(wait: bool = False) -> None:
    """프리셋을 바꿀 때마다 구글 드라이브(_mobile_sync/user_presets.json)에 백그라운드로 저장한다."""
    cmd = _rclone_base_cmd()
    target = os.environ.get("ANIMA_RCLONE_TARGET", "").strip().rstrip("/")
    if not cmd or not target or not USER_PRESETS_PATH.exists():
        return

    def _run() -> None:
        try:
            data = json.loads(USER_PRESETS_PATH.read_text(encoding="utf-8"))
            _guard_drive_presets(cmd, target, data)
            r = subprocess.run(
                cmd + ["rcat", f"{target}/user_presets.json"], input=_packed_bytes(_unpack_presets(data)),
                stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, timeout=60,
            )
            if r.returncode == 0:
                _PRESET_SYNC.update(ok=True, at=time.time(), err="")
            else:
                msg = (r.stderr or b"").decode("utf-8", "replace").strip().splitlines()
                _PRESET_SYNC.update(ok=False, at=time.time(), err=(msg[-1] if msg else "rclone 오류")[:200])
        except Exception as exc:
            _PRESET_SYNC.update(ok=False, at=time.time(), err=str(exc)[:200])

    import threading
    th = threading.Thread(target=_run, daemon=True)
    th.start()
    if wait:
        th.join(30)


def _sync_wildcards_to_gdrive() -> None:
    cmd = _rclone_base_cmd()
    target = os.environ.get("ANIMA_RCLONE_TARGET", "").strip().rstrip("/")
    if not cmd or not target:
        return
    wc_dir = _get_dp_wildcards_dir()
    try:
        subprocess.run(
            cmd + ["sync", str(wc_dir), f"{target}/wildcards", "--quiet"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=25,
        )
    except Exception:
        pass


async def _schedule_restart(delay: float = 0.7) -> None:
    await asyncio.sleep(delay)
    print("[AnimaMobileUI] Restarting ComfyUI in-place to reload wildcards...")
    sys.stdout.flush()
    sys.stderr.flush()
    os.execv(sys.executable, [sys.executable] + sys.argv)


routes = PromptServer.instance.routes


# ----------------------------------------------------- Google 계정 로그인 ----
try:
    from . import gauth as _gauth
except Exception:
    import importlib.util as _ilu
    _spec = _ilu.spec_from_file_location("anima_gauth", str(EXT_DIR / "gauth.py"))
    _gauth = _ilu.module_from_spec(_spec)
    _spec.loader.exec_module(_gauth)

_GAUTH_PENDING: dict = {}


def _gauth_conf_remote() -> tuple[str, str]:
    conf = os.environ.get("ANIMA_RCLONE_CONF", "").strip()
    target = os.environ.get("ANIMA_GDRIVE_OUTPUTS", "").strip() or os.environ.get("ANIMA_RCLONE_TARGET", "").strip()
    remote = target.split(":", 1)[0] if ":" in target else ""
    return conf, remote


def _gauth_client() -> tuple[str, str]:
    data = _gauth.load() or {}
    cid = data.get("client_id") or os.environ.get("ANIMA_GOAUTH_CLIENT_ID", "").strip()
    sec = data.get("client_secret") or os.environ.get("ANIMA_GOAUTH_CLIENT_SECRET", "").strip()
    return cid, sec


def _gauth_status() -> dict:
    conf, remote = _gauth_conf_remote()
    data = _gauth.load()
    cid, _ = _gauth_client()
    return {
        "drive_enabled": bool(conf and remote),
        "logged_in": bool(data),
        "email": (data or {}).get("email", ""),
        "active": bool(data) and _gauth.active(conf, remote),
        "has_client": bool(cid),
        "client_hint": (cid[:12] + "…") if cid else "",
    }


try:
    _c, _r = _gauth_conf_remote()
    if _c and _r and _gauth.load() and not _gauth.active(_c, _r):
        _gauth.apply(_c, _r)
        print("[AnimaMobileUI] Google 로그인 토큰으로 드라이브 백업을 연결했습니다.")
except Exception as _e:
    print(f"[AnimaMobileUI] Google 로그인 토큰 적용 실패: {_e}")


RANDOM_ARTISTS_DEFAULT = EXT_DIR / "random_artists.txt"
RANDOM_ARTISTS_USER = EXT_DIR / "user_random_artists.txt"


def _read_artist_list(path: Path) -> list[str]:
    try:
        return [ln.strip() for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    except Exception:
        return []


@routes.get("/mobile_api/random_artists")
async def get_random_artists(request: web.Request) -> web.Response:
    user = _read_artist_list(RANDOM_ARTISTS_USER)
    if user:
        return web.json_response({"artists": user, "source": "user"})
    return web.json_response({"artists": _read_artist_list(RANDOM_ARTISTS_DEFAULT), "source": "default"})


@routes.get("/mobile_api/artists")
async def get_artist_samples(request: web.Request) -> web.Response:
    """작가 고르기 창의 [이름, [예시 그림 파일]] 목록. 그림 자체는 서버에 두지 않는다."""
    return web.FileResponse(WEB_DIR / "artists.json", headers={"Cache-Control": "no-cache"})


@routes.post("/mobile_api/random_artists")
async def save_random_artists(request: web.Request) -> web.Response:
    try:
        body = await request.json()
    except Exception:
        body = {}
    if body.get("reset"):
        RANDOM_ARTISTS_USER.unlink(missing_ok=True)
        return web.json_response({"status": "reset", "count": len(_read_artist_list(RANDOM_ARTISTS_DEFAULT))})
    names = [str(x).strip() for x in (body.get("artists") or []) if str(x).strip()]
    names = list(dict.fromkeys(names))[:20000]
    if not names:
        return web.json_response({"error": "작가 목록이 비어 있습니다."}, status=400)
    RANDOM_ARTISTS_USER.write_text("\n".join(names) + "\n", encoding="utf-8")
    return web.json_response({"status": "ok", "count": len(names)})


@routes.get("/mobile_api/gauth/status")
async def gauth_status(request: web.Request) -> web.Response:
    return web.json_response(_gauth_status())


@routes.post("/mobile_api/gauth/start")
async def gauth_start(request: web.Request) -> web.Response:
    try:
        body = await request.json()
    except Exception:
        body = {}
    cid = str(body.get("client_id") or "").strip()
    sec = str(body.get("client_secret") or "").strip()
    if not cid:
        cid, sec2 = _gauth_client()
        sec = sec or sec2
    if not cid or not sec:
        return web.json_response({"error": "client_id와 client_secret을 먼저 입력하세요"}, status=400)
    try:
        dev = await asyncio.to_thread(_gauth.device_start, cid)
    except Exception as e:
        return web.json_response({"error": f"로그인 시작 실패: {e}"}, status=502)
    _GAUTH_PENDING.clear()
    _GAUTH_PENDING.update({
        "client_id": cid, "client_secret": sec,
        "device_code": dev["device_code"],
        "deadline": time.time() + int(dev.get("expires_in", 1800)),
    })
    return web.json_response({
        "user_code": dev.get("user_code", ""),
        "verification_url": dev.get("verification_url") or dev.get("verification_uri") or "https://www.google.com/device",
        "interval": int(dev.get("interval", 5)),
        "expires_in": int(dev.get("expires_in", 1800)),
    })


@routes.post("/mobile_api/gauth/poll")
async def gauth_poll(request: web.Request) -> web.Response:
    p = dict(_GAUTH_PENDING)
    if not p:
        return web.json_response({"state": "none"})
    if time.time() > p.get("deadline", 0):
        _GAUTH_PENDING.clear()
        return web.json_response({"state": "expired"})
    state, info = await asyncio.to_thread(_gauth.device_poll, p["client_id"], p["client_secret"], p["device_code"])
    if state == "done":
        _GAUTH_PENDING.clear()
        _gauth.save(info)
        conf, remote = _gauth_conf_remote()
        applied = False
        if conf and remote:
            try:
                applied = _gauth.apply(conf, remote, info)
            except Exception as e:
                return web.json_response({"state": "done", "email": info.get("email", ""), "warn": f"토큰 적용 실패: {e}"})
        return web.json_response({"state": "done", "email": info.get("email", ""), "applied": applied})
    if state in ("denied", "expired", "error"):
        _GAUTH_PENDING.clear()
    return web.json_response({"state": state, "message": info.get("message", "")})


# ----------------------------------------------- 기존 폴더 → 로그인 폴더 이동 ----
_MIGRATE: dict = {"state": "idle", "msg": "", "total": 0, "left": 0}


def _migrate_paths() -> tuple[list[str] | None, str, str]:
    cmd = _rclone_base_cmd()
    target = os.environ.get("ANIMA_GDRIVE_OUTPUTS", "").strip() or os.environ.get("ANIMA_RCLONE_TARGET", "").strip()
    old = _gdrive_old_target(target)
    return cmd, old, target


def _rclone_count(cmd: list[str], path: str) -> tuple[int, int]:
    import subprocess
    r = subprocess.run(cmd + ["size", "--json", path], capture_output=True, text=True, timeout=300)
    if r.returncode != 0:
        # 폴더가 아예 없으면 0개로 본다
        if "directory not found" in (r.stderr or "").lower():
            return 0, 0
        raise RuntimeError((r.stderr or "rclone size 실패").strip().splitlines()[-1][:200])
    d = json.loads(r.stdout or "{}")
    return int(d.get("count", 0)), int(d.get("bytes", 0))


def _migrate_worker(cmd: list[str], old: str, target: str) -> None:
    import subprocess
    try:
        _MIGRATE.update(state="running", msg="옮길 파일 확인 중...")
        total, _ = _rclone_count(cmd, old)
        _MIGRATE.update(total=total, left=total)
        if total == 0:
            _MIGRATE.update(state="done", msg="옮길 파일이 없습니다")
            return
        _MIGRATE.update(msg=f"{total}개 이동 중...")
        # 프리셋/와일드카드 동기화 폴더는 건드리지 않고, 이미 있는 파일은 덮어쓰지 않는다
        r = subprocess.run(
            cmd + ["move", old, target, "--exclude", "_mobile_sync/**", "--ignore-existing",
                   "--delete-empty-src-dirs", "--transfers", "4", "--retries", "3"],
            capture_output=True, text=True, timeout=6 * 3600)
        if r.returncode != 0:
            raise RuntimeError((r.stderr or "rclone move 실패").strip().splitlines()[-1][:250])
        try:
            left, _ = _rclone_count(cmd, old)
        except Exception:
            left = 0
        _MIGRATE.update(state="done", left=left, msg=f"{total - left}개 이동 완료" + (f" · 남은 파일 {left}개(이미 있는 파일/동기화 폴더)" if left else ""))
    except Exception as exc:
        _MIGRATE.update(state="error", msg=f"{type(exc).__name__}: {exc}"[:300])


@routes.get("/mobile_api/gauth/migrate/status")
async def gauth_migrate_status(request: web.Request) -> web.Response:
    cmd, old, target = _migrate_paths()
    info = {"available": bool(cmd and old), "job": dict(_MIGRATE), "old": old, "target": target}
    if info["available"] and _MIGRATE["state"] != "running" and request.query.get("count") == "1":
        try:
            n, b = await asyncio.to_thread(_rclone_count, cmd, old)
            info["count"], info["bytes"] = n, b
        except Exception as exc:
            info["count_error"] = str(exc)[:200]
    return web.json_response(info)


@routes.post("/mobile_api/gauth/migrate")
async def gauth_migrate(request: web.Request) -> web.Response:
    cmd, old, target = _migrate_paths()
    if not (cmd and old):
        return web.json_response({"error": "Google 로그인 중이고 예전 토큰 폴더가 있을 때만 쓸 수 있습니다"}, status=400)
    if _MIGRATE["state"] == "running":
        return web.json_response({"error": "이미 이동 중입니다"}, status=409)
    _MIGRATE.update(state="running", msg="시작 중...", total=0, left=0)
    threading.Thread(target=_migrate_worker, args=(cmd, old, target), daemon=True).start()
    return web.json_response({"ok": True})


@routes.post("/mobile_api/gauth/logout")
async def gauth_logout(request: web.Request) -> web.Response:
    _GAUTH_PENDING.clear()
    _gauth.delete()
    conf, remote = _gauth_conf_remote()
    restored = False
    try:
        restored = _gauth.restore(conf, remote)
    except Exception:
        pass
    return web.json_response({"ok": True, "restored": restored})



@routes.get("/mobile")
async def serve_mobile_no_slash(request: web.Request) -> web.StreamResponse:
    index_file = WEB_DIR / "index.html"
    if not index_file.exists():
        return web.Response(text="index.html not found", status=404)
    return web.FileResponse(index_file, headers={"Cache-Control": "no-cache"})


@routes.get("/mobile/")
async def serve_mobile_with_slash(request: web.Request) -> web.StreamResponse:
    index_file = WEB_DIR / "index.html"
    if not index_file.exists():
        return web.Response(text="index.html not found", status=404)
    return web.FileResponse(index_file, headers={"Cache-Control": "no-cache"})



@routes.get("/pose")
@routes.get("/pose/")
async def serve_pose_sheet(request: web.Request) -> web.StreamResponse:
    f = WEB_DIR / "pose.html"
    if not f.exists():
        return web.Response(text="pose.html not found", status=404)
    return web.FileResponse(f, headers={"Cache-Control": "no-cache"})


_POSE_IMG_RE = re.compile(r"^chars/[a-z0-9_-]+/(?:_c/)?[a-z0-9_-]+\.(webp|png)$")


@routes.get("/mobile_api/pose/img")
async def pose_img(request: web.Request) -> web.StreamResponse:
    """포즈 시트 사진 보기: ComfyUI/pose_sheets/chars/<id>/<역할>.webp (경로 형식이 맞는 것만)."""
    rel = request.query.get("p", "")
    if not _POSE_IMG_RE.match(rel):
        return web.Response(status=400, text="bad path")
    f = (_pose_dir() / rel).resolve()
    if _pose_dir().resolve() not in f.parents or not f.is_file():
        return web.Response(status=404, text="not found")
    return web.FileResponse(f, headers={"Cache-Control": "no-store"})


@routes.post("/mobile_api/pose/clear")
async def pose_clear(request: web.Request) -> web.Response:
    """포즈 시트 '전체 지우기': output/chars/<id>/ 안의 사진(.webp/.png)만 지운다."""
    try:
        data = await request.json()
    except Exception:
        data = {}
    cid = re.sub(r"[^a-z0-9_-]", "", str(data.get("id", "")).lower())
    if not cid:
        return web.json_response({"error": "bad id"}, status=400)
    base = (_pose_dir() / "chars").resolve()
    d = (base / cid).resolve()
    if d.parent != base or not d.is_dir():
        return web.json_response({"ok": True, "deleted": 0})
    n = 0
    for sub in (d / "_c", d):
        if not sub.is_dir():
            continue
        for f in sub.iterdir():
            if f.is_file() and f.suffix.lower() in (".webp", ".png"):
                try:
                    f.unlink()
                    n += 1
                except Exception:
                    pass
        try:
            sub.rmdir()
        except Exception:
            pass
    return web.json_response({"ok": True, "deleted": n})


# ---- 포즈 시트: 서버가 직접 큐에 제출 (페이지를 나가도 끝까지 제출됨) ----
_POSE_BATCHES: dict = {}


async def _pose_run_batch(st: dict, jobs: list, front: bool) -> None:
    import aiohttp
    port = getattr(PromptServer.instance, "port", None) or 8188
    try:
        async with aiohttp.ClientSession() as sess:
            for j in jobs:
                if st.get("cancel"):
                    break
                key = str(j.get("key", ""))
                try:
                    async with sess.post(f"http://127.0.0.1:{port}/prompt",
                                         json={"prompt": j.get("workflow"), "client_id": st["cid"], "front": front}) as r:
                        d = await r.json(content_type=None)
                    if isinstance(d, dict) and d.get("prompt_id"):
                        st["res"][key] = {"prompt_id": d["prompt_id"]}
                    else:
                        err = (d or {}).get("error") if isinstance(d, dict) else None
                        msg = (err or {}).get("message") if isinstance(err, dict) else str(err or d)[:200]
                        st["res"][key] = {"error": str(msg)[:200]}
                except Exception as exc:
                    st["res"][key] = {"error": type(exc).__name__}
    finally:
        st["done"] = True


@routes.post("/mobile_api/pose/batch")
async def pose_batch(request: web.Request) -> web.Response:
    """여러 장의 생성 요청을 한 번에 받아, 서버가 ComfyUI 큐에 차례로 넣는다 (브라우저가 닫혀도 계속)."""
    try:
        data = await request.json()
    except Exception:
        return web.json_response({"error": "bad json"}, status=400)
    if data.get("cancel"):
        c = _POSE_BATCHES.get(str(data.get("cancel")))
        if c:
            c["cancel"] = True
        return web.json_response({"ok": True})
    jobs = data.get("jobs") or []
    if not isinstance(jobs, list) or not jobs:
        return web.json_response({"error": "no jobs"}, status=400)
    now = time.time()
    for k in [k for k, v in _POSE_BATCHES.items() if now - v["ts"] > 6 * 3600]:
        _POSE_BATCHES.pop(k, None)
    bid = uuid.uuid4().hex[:12]
    st = {"ts": now, "total": len(jobs), "res": {}, "done": False, "cid": "pose-" + bid}
    _POSE_BATCHES[bid] = st
    asyncio.get_event_loop().create_task(_pose_run_batch(st, jobs, bool(data.get("front"))))
    return web.json_response({"id": bid, "total": len(jobs)})


@routes.get("/mobile_api/pose/batch")
async def pose_batch_get(request: web.Request) -> web.Response:
    st = _POSE_BATCHES.get(request.query.get("id", ""))
    if not st:
        return web.json_response({"error": "unknown"}, status=404)
    return web.json_response({"total": st["total"], "res": st["res"], "done": st["done"]})


@routes.get("/mobile_api/pose/stat")
async def pose_stat(request: web.Request) -> web.Response:
    """사진 파일이 있는지·언제 만들어졌는지 (기록이 사라져도 완료를 알 수 있게)."""
    rel = request.query.get("p", "")
    if not _POSE_IMG_RE.match(rel):
        return web.json_response({"exists": False})
    f = (_pose_dir() / rel).resolve()
    if _pose_dir().resolve() not in f.parents or not f.is_file():
        return web.json_response({"exists": False})
    return web.json_response({"exists": True, "mtime": int(f.stat().st_mtime * 1000)})


@routes.post("/mobile_api/pose/pick")
async def pose_pick(request: web.Request) -> web.Response:
    """9장 후보 중 하나를 최종본(<포즈>.webp)으로 확정하고 나머지 후보 파일은 지운다."""
    try:
        data = await request.json()
    except Exception:
        data = {}
    cid = re.sub(r"[^a-z0-9_-]", "", str(data.get("id", "")).lower())
    pose = re.sub(r"[^a-z0-9_-]", "", str(data.get("pose", "")).lower())
    slot = re.sub(r"[^a-z0-9_-]", "", str(data.get("slot", "")).lower())
    if not (cid and pose and slot):
        return web.json_response({"error": "bad args"}, status=400)
    base = (_pose_dir() / "chars").resolve()
    d = (base / cid).resolve()
    cdir = d / "_c"
    src = cdir / f"{pose}_{slot}.webp"
    if d.parent != base or not src.is_file():
        return web.json_response({"error": "후보 파일이 없어요"}, status=404)
    dst = d / f"{pose}.webp"
    tmp = d / f".{pose}.pick.tmp"
    shutil.copyfile(src, tmp)
    os.replace(tmp, dst)
    n = 0
    for f in cdir.glob(f"{pose}_*.webp"):
        try:
            f.unlink()
            n += 1
        except Exception:
            pass
    try:
        cdir.rmdir()
    except Exception:
        pass
    return web.json_response({"ok": True, "removed": n, "mtime": int(dst.stat().st_mtime * 1000)})


@routes.get("/ipad")
async def serve_ipad_no_slash(request: web.Request) -> web.StreamResponse:
    index_file = WEB_DIR / "index.html"
    if not index_file.exists():
        return web.Response(text="index.html not found", status=404)
    return web.FileResponse(index_file, headers={"Cache-Control": "no-cache"})


@routes.get("/ipad/")
async def serve_ipad_with_slash(request: web.Request) -> web.StreamResponse:
    index_file = WEB_DIR / "index.html"
    if not index_file.exists():
        return web.Response(text="index.html not found", status=404)
    return web.FileResponse(index_file, headers={"Cache-Control": "no-cache"})


@routes.get("/mobile/manifest.json")
async def serve_manifest(request: web.Request) -> web.Response:
    return web.json_response({
        "name": "Anima MUI",
        "short_name": "Anima MUI",
        "start_url": "./",
        "display": "standalone",
        "background_color": "#0f1117",
        "theme_color": "#0f1117",
    })


try:
    from . import prompt_opt as _popt
except Exception:
    import importlib.util as _ilu2
    _spec2 = _ilu2.spec_from_file_location("anima_prompt_opt", str(EXT_DIR / "prompt_opt.py"))
    _popt = _ilu2.module_from_spec(_spec2)
    _spec2.loader.exec_module(_popt)
_OPTIMIZER = None


@routes.post("/mobile_api/optimize_prompt")
async def optimize_prompt_api(request: web.Request) -> web.Response:
    """Anima Prompting 가이드대로 순서·표기·@작가·권장 태그를 정리한 프롬프트를 돌려준다."""
    global _OPTIMIZER
    try:
        body = await request.json()
    except Exception:
        body = {}
    if _OPTIMIZER is None:
        _OPTIMIZER = await asyncio.to_thread(lambda: _popt.Optimizer(_ensure_tag_db()))
    try:
        res = _OPTIMIZER.optimize(str(body.get("positive") or ""), str(body.get("negative") or ""), str(body.get("model") or ""))
    except Exception as exc:
        return web.json_response({"error": f"최적화 실패: {exc}"}, status=500)
    return web.json_response(res)


@routes.get("/mobile_api/tags")
async def search_tags_api(request: web.Request) -> web.Response:
    q = request.rel_url.query.get("q", "").strip()
    try:
        limit = min(50, max(1, int(request.rel_url.query.get("limit", "20"))))
    except Exception:
        limit = 20
    if q.startswith("__"):
        q_low = q.lower()
        wcs = [w for w in _list_wildcard_keys() if q_low in w.lower()][:limit]
        return web.json_response({"items": [{"tag": w, "category": 9, "count": 0} for w in wcs]})
    return web.json_response({"items": _search_tags(q, limit)})


@routes.get("/mobile_api/wildcards_data")
async def get_wildcards_data(request: web.Request) -> web.Response:
    return web.json_response(_load_dynamic_wildcards())


def _wc_list_files(wc_dir: Path) -> list[str]:
    out = []
    for p in sorted(wc_dir.rglob("*")):
        if p.is_file() and not p.name.startswith("."):
            out.append(p.relative_to(wc_dir).as_posix())
    return out


@routes.get("/mobile_api/wildcards/files")
async def list_wildcard_files(request: web.Request) -> web.Response:
    wc_dir = _get_dp_wildcards_dir()
    files = []
    for rel in _wc_list_files(wc_dir):
        try:
            files.append({"name": rel, "size": (wc_dir / rel).stat().st_size})
        except Exception:
            pass
    return web.json_response({"files": files})


@routes.post("/mobile_api/wildcards/upload")
async def upload_wildcards(request: web.Request) -> web.Response:
    """업로드한 와일드카드 파일을 저장하고 (선택) ComfyUI 를 재시작한다.
    mode:
      add        기존 파일은 그대로 두고 새 파일만 추가 (같은 이름이 이미 있으면 건너뜀)
      overwrite  기존 파일은 그대로 두고, 같은 이름만 덮어쓰고 나머지는 추가 (기본)
      pick       delete 로 고른 기존 파일만 지우고 업로드한 파일 저장
      all        wildcards 폴더를 전부 비운 뒤 업로드한 파일로 교체"""
    try:
        reader = await request.multipart()
        uploaded: list[tuple[str, bytes]] = []
        do_restart = True
        mode = "overwrite"
        to_delete: list[str] = []

        while True:
            part = await reader.next()
            if part is None:
                break
            if part.name == "restart":
                val = (await part.text()).strip().lower()
                do_restart = val not in ("0", "false", "no")
            elif part.name == "mode":
                mode = (await part.text()).strip().lower()
            elif part.name == "delete":
                to_delete.append((await part.text()).strip())
            elif part.filename:
                fname = Path(part.filename).name
                if not fname:
                    continue
                data = await part.read(decode=False)
                uploaded.append((fname, data))

        if mode not in ("add", "overwrite", "pick", "all"):
            return web.json_response({"error": "알 수 없는 모드입니다."}, status=400)
        if not uploaded:
            return web.json_response({"error": "업로드된 파일이 없습니다."}, status=400)

        wc_dir = _get_dp_wildcards_dir()
        root = wc_dir.resolve()
        deleted: list[str] = []
        if mode == "all":
            for child in list(wc_dir.iterdir()):
                if child.is_dir():
                    shutil.rmtree(child, ignore_errors=True)
                else:
                    child.unlink(missing_ok=True)
                deleted.append(child.name)
        elif mode == "pick":
            for rel in to_delete:
                t = (wc_dir / rel).resolve()
                if root in t.parents and t.is_file():
                    t.unlink(missing_ok=True)
                    deleted.append(rel)

        saved_names: list[str] = []
        skipped: list[str] = []

        def _put(rel: Path, data: bytes) -> None:
            target = wc_dir / rel
            if mode == "add" and target.exists():
                skipped.append(rel.as_posix())
                return
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(data)
            saved_names.append(rel.as_posix())

        for fname, data in uploaded:
            if Path(fname).suffix.lower() == ".zip":
                tmp_zip = wc_dir / f".tmp_{fname}"
                tmp_zip.write_bytes(data)
                try:
                    with zipfile.ZipFile(tmp_zip, "r") as zf:
                        for info in zf.infolist():
                            if info.is_dir():
                                continue
                            parts = [x for x in Path(info.filename).parts if x not in ("..", "/", "\\")]
                            if parts:
                                _put(Path(*parts), zf.read(info))
                finally:
                    tmp_zip.unlink(missing_ok=True)
            else:
                _put(Path(fname), data)

        _sync_wildcards_to_gdrive()

        if do_restart:
            asyncio.create_task(_schedule_restart(0.7))

        return web.json_response({
            "status": "ok",
            "mode": mode,
            "saved": saved_names,
            "skipped": skipped,
            "deleted": deleted,
            "restarting": do_restart,
            "dir": str(wc_dir),
        })
    except Exception as exc:
        return web.json_response({"error": str(exc)}, status=500)


# ----------------------------------------------- LoRA 링크로 받기 ----
_LORA_JOB: dict = {"state": "idle", "log": [], "new": [], "error": "", "total": 0, "idx": 0, "cur": "", "failed": [], "trained": []}
_LORA_EXTS = (".safetensors", ".pt", ".ckpt")


def _lora_dir() -> Path:
    try:
        return Path(folder_paths.get_folder_paths("loras")[0])
    except Exception:
        return Path(folder_paths.models_dir) / "loras"


def _lora_files(d: Path) -> set[str]:
    try:
        return {str(p.relative_to(d)).replace("\\", "/") for p in d.rglob("*") if p.is_file() and p.suffix.lower() in _LORA_EXTS}
    except Exception:
        return set()


async def _run_lora_job(url: str, key: str) -> None:
    d = _lora_dir()
    d.mkdir(parents=True, exist_ok=True)
    before = _lora_files(d)
    _LORA_JOB.update(state="running", log=[], new=[], error="", trained=[])
    try:
        if "civitai" in url:
            _LORA_JOB["trained"] = await _civitai_trained(url)   # 모델 페이지에 적힌 트리거 워드 (있으면)
            key = key or _civitai_key()
        if "drive.google.com" in url:
            chk = await asyncio.create_subprocess_exec(sys.executable, "-c", "import gdown",
                                                       stdout=asyncio.subprocess.DEVNULL, stderr=asyncio.subprocess.DEVNULL)
            if await chk.wait() != 0:
                _LORA_JOB["log"].append("gdown 설치 중")
                pip = await asyncio.create_subprocess_exec(sys.executable, "-m", "pip", "install", "-q", "gdown",
                                                           stdout=asyncio.subprocess.DEVNULL, stderr=asyncio.subprocess.DEVNULL)
                await pip.wait()
        proc = await asyncio.create_subprocess_exec(
            sys.executable, str(EXT_DIR / "lora_dl.py"), str(d), url, key,
            stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.STDOUT,
        )
        assert proc.stdout is not None
        async for raw in proc.stdout:
            line = raw.decode("utf-8", errors="ignore").strip()
            if line:
                _LORA_JOB["log"] = (_LORA_JOB["log"] + [line[-200:]])[-6:]
        rc = await proc.wait()
        new = sorted(_lora_files(d) - before)
        _LORA_JOB["new"] = new
        if rc != 0 or not new:
            tail = " / ".join(_LORA_JOB["log"][-2:])
            _LORA_JOB.update(state="error", error=("새 LoRA 파일이 생기지 않았습니다" if rc == 0 else "다운로드 실패") + (f": {tail}" if tail else ""))
        else:
            _LORA_JOB["state"] = "done"
    except Exception as exc:
        _LORA_JOB.update(state="error", error=str(exc)[:300])


@routes.post("/mobile_api/lora/download")
async def lora_download(request: web.Request) -> web.Response:
    try:
        body = await request.json()
    except Exception:
        body = {}
    url = str(body.get("url") or "").strip()
    if not re.match(r"^https?://", url):
        return web.json_response({"error": "http(s) 링크를 넣어 주세요."}, status=400)
    if _LORA_JOB.get("state") == "running":
        return web.json_response({"error": "다른 LoRA를 받는 중입니다."}, status=409)
    key = str(body.get("civitai_key") or "").strip()
    if "civitai" in url and not (key or _civitai_key()):
        return web.json_response({"error": "Civitai는 로그인해야 받을 수 있어요. 위의 'Civitai에서 찾아서 받기' 칸에 API 키를 먼저 저장해 주세요"}, status=400)
    asyncio.create_task(_run_lora_job(url, key))
    return web.json_response({"status": "started"})


@routes.get("/mobile_api/lora/status")
async def lora_status(request: web.Request) -> web.Response:
    mb = 0
    try:
        if _LORA_JOB.get("state") == "running" and _LORA_JOB.get("cur"):
            mb = round((_lora_dir() / (str(_LORA_JOB["cur"]) + ".part")).stat().st_size / 1048576)
    except Exception:
        pass
    return web.json_response({**_LORA_JOB, "part_mb": mb, "all": sorted(_lora_files(_lora_dir()))})


# ----------------------------------------------- Civitai 연동 (키 · 검색 · 받기) ----
# Civitai 는 다른 앱에 로그인 창을 빌려 주지 않아서 API 키로 로그인한다. 키는 서버 파일에만 두고 화면으로는 돌려주지 않는다.
CIVITAI_KEY_PATH = EXT_DIR / ".civitai_key"
_CIVITAI_SORTS = {"Most Downloaded", "Highest Rated", "Newest"}


def _civitai_key() -> str:
    try:
        k = CIVITAI_KEY_PATH.read_text(encoding="utf-8").strip()
    except Exception:
        k = ""
    return k or os.environ.get("CIVITAI_API_KEY", "").strip()


async def _civitai_get(path: str, params: dict | None = None, key: str | None = None):
    import aiohttp
    headers = {"User-Agent": "Mozilla/5.0"}
    k = _civitai_key() if key is None else key
    if k:
        headers["Authorization"] = f"Bearer {k}"
    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=25)) as sess:
        async with sess.get("https://civitai.com/api/v1/" + path, params=params, headers=headers) as r:
            if r.status != 200:
                raise RuntimeError(f"HTTP {r.status}")
            return await r.json(content_type=None)


def _civitai_words(v: dict) -> list:
    return [str(w).strip()[:120] for w in (v.get("trainedWords") or []) if str(w).strip()][:20]


async def _civitai_trained(url: str) -> list:
    try:
        mv = re.search(r"modelVersionId=(\d+)", url) or re.search(r"/api/download/models/(\d+)", url)
        mm = re.search(r"/models/(\d+)", url)
        if mv:
            return _civitai_words(await _civitai_get(f"model-versions/{mv.group(1)}"))
        if mm:
            d = await _civitai_get(f"models/{mm.group(1)}")
            return _civitai_words((d.get("modelVersions") or [{}])[0])
    except Exception:
        pass
    return []


async def _civitai_key_ok(k: str):
    """True 맞음 · False 틀림 · None 확인 못 함 (로그인해야만 열리는 목록으로 시험)"""
    try:
        await _civitai_get("models", {"limit": 1, "favorites": "true"}, key=k)
        return True
    except RuntimeError as exc:
        return False if "401" in str(exc) else None
    except Exception:
        return None


@routes.get("/mobile_api/civitai/status")
async def civitai_status(request: web.Request) -> web.Response:
    k = _civitai_key()
    return web.json_response({"has_key": bool(k), "valid": (await _civitai_key_ok(k)) if k else None})


@routes.post("/mobile_api/civitai/key")
async def civitai_set_key(request: web.Request) -> web.Response:
    try:
        body = await request.json()
    except Exception:
        body = {}
    k = str(body.get("key") or "").strip()
    if not k:
        CIVITAI_KEY_PATH.unlink(missing_ok=True)
        return web.json_response({"has_key": bool(_civitai_key()), "valid": None})
    if not re.fullmatch(r"[A-Za-z0-9_\-]{16,128}", k):
        return web.json_response({"error": "키 모양이 아니에요. Civitai 계정 설정의 API Keys에서 만든 키를 그대로 붙여 넣어 주세요"}, status=400)
    ok = await _civitai_key_ok(k)
    if ok is False:
        return web.json_response({"error": "Civitai가 이 키를 받아 주지 않아요. 키를 다시 확인해 주세요"}, status=400)
    if ok is None:
        return web.json_response({"error": "Civitai에 연결하지 못해 키를 확인하지 못했어요. 잠시 뒤에 다시 해 주세요"}, status=502)
    CIVITAI_KEY_PATH.write_text(k, encoding="utf-8")
    try:
        os.chmod(CIVITAI_KEY_PATH, 0o600)
    except Exception:
        pass
    return web.json_response({"has_key": True, "valid": True})


@routes.get("/mobile_api/civitai/search")
async def civitai_search(request: web.Request) -> web.Response:
    q = request.query.get("q", "").strip()[:80]
    sort = request.query.get("sort", "")
    params = {"types": "LORA", "limit": 12, "nsfw": "false", "sort": sort if sort in _CIVITAI_SORTS else "Most Downloaded"}
    if q:
        params["query"] = q
    if request.query.get("anima", "1") != "0":
        params["baseModels"] = "Anima"
    cur = request.query.get("cursor", "").strip()[:200]
    if cur:
        params["cursor"] = cur
    try:
        d = await _civitai_get("models", params)
    except Exception as exc:
        return web.json_response({"error": f"Civitai에 연결하지 못했어요 ({exc})"}, status=502)
    items = []
    for m in d.get("items") or []:
        vers, thumb = [], ""
        for v in (m.get("modelVersions") or [])[:4]:
            fl = next((f for f in (v.get("files") or []) if f.get("type") == "Model"), None) or {}
            vers.append({"id": v.get("id"), "name": str(v.get("name") or "")[:60], "base": str(v.get("baseModel") or "")[:30],
                         "words": _civitai_words(v), "mb": round((fl.get("sizeKB") or 0) / 1024)})
            if not thumb:
                for im in v.get("images") or []:
                    if im.get("type", "image") == "image" and im.get("nsfwLevel") == 1 and str(im.get("url") or "").startswith("https://image.civitai.com/"):
                        thumb = im["url"]
                        break
        if vers:
            items.append({"id": m.get("id"), "name": str(m.get("name") or "")[:80], "by": str((m.get("creator") or {}).get("username") or "")[:40],
                          "dl": (m.get("stats") or {}).get("downloadCount") or 0, "thumb": thumb, "vers": vers})
    return web.json_response({"items": items, "next": (d.get("metadata") or {}).get("nextCursor")})

# ----------------------------- 구글 드라이브 폴더에서 LoRA 골라 받기 ----
LORA_DRIVE_FOLDER = "1x6Mdkbub5Wt1poJkTNaJxFQl6a5a8JrD"
_DRIVE_ID_RE = re.compile(r"[A-Za-z0-9_-]{10,}")


def _drive_folder_id(raw: str) -> str:
    raw = (raw or "").strip()
    m = re.search(r"/folders/([A-Za-z0-9_-]{10,})", raw)
    if m:
        return m.group(1)
    return raw if _DRIVE_ID_RE.fullmatch(raw) else LORA_DRIVE_FOLDER


def _drive_list(folder: str) -> list[dict]:
    import gdown
    res = gdown.download_folder(id=folder, skip_download=True, quiet=True, use_cookies=False)
    out = []
    for x in res or []:
        p = str(getattr(x, "path", "") or "").replace("\\", "/")
        fid = str(getattr(x, "id", "") or "")
        if fid and p.lower().endswith(_LORA_EXTS):
            out.append({"id": fid, "name": p.rsplit("/", 1)[-1], "dir": p.rsplit("/", 1)[0] if "/" in p else ""})
    out.sort(key=lambda o: (o["dir"].lower(), o["name"].lower()))
    return out


async def _ensure_gdown() -> bool:
    async def _has() -> bool:
        p = await asyncio.create_subprocess_exec(sys.executable, "-c", "import gdown",
                                                 stdout=asyncio.subprocess.DEVNULL, stderr=asyncio.subprocess.DEVNULL)
        return await p.wait() == 0
    if await _has():
        return True
    pip = await asyncio.create_subprocess_exec(sys.executable, "-m", "pip", "install", "-q", "gdown",
                                               stdout=asyncio.subprocess.DEVNULL, stderr=asyncio.subprocess.DEVNULL)
    await pip.wait()
    return await _has()


@routes.get("/mobile_api/lora/drive_list")
async def lora_drive_list(request: web.Request) -> web.Response:
    folder = _drive_folder_id(request.query.get("folder", ""))
    if not await _ensure_gdown():
        return web.json_response({"error": "gdown을 설치하지 못했습니다."}, status=500)
    try:
        items = await asyncio.wait_for(asyncio.to_thread(_drive_list, folder), 60)
    except asyncio.TimeoutError:
        return web.json_response({"error": "드라이브 응답이 없습니다. 잠시 뒤 다시 눌러 주세요."}, status=504)
    except Exception as exc:
        return web.json_response({"error": ("목록을 못 가져왔습니다: " + str(exc))[:240]}, status=502)
    have = {n.rsplit("/", 1)[-1].lower() for n in _lora_files(_lora_dir())}
    for it in items:
        it["have"] = it["name"].lower() in have
    return web.json_response({"folder": folder, "items": items})


async def _run_drive_job(items: list) -> None:
    d = _lora_dir()
    d.mkdir(parents=True, exist_ok=True)
    before = _lora_files(d)
    _LORA_JOB.update(state="running", log=[], new=[], error="", total=len(items), idx=0, cur="", failed=[])
    try:
        if not await _ensure_gdown():
            _LORA_JOB.update(state="error", error="gdown을 설치하지 못했습니다.")
            return
        fails = []
        for i, (fid, name) in enumerate(items, 1):
            _LORA_JOB.update(idx=i, cur=name)
            dest = d / name
            if dest.exists() and dest.stat().st_size > 0:
                continue
            part = d / (name + ".part")
            proc = await asyncio.create_subprocess_exec(
                sys.executable, "-m", "gdown", "-q", f"https://drive.google.com/uc?id={fid}", "-O", str(part),
                stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.STDOUT,
            )
            assert proc.stdout is not None
            tail = (await proc.stdout.read()).decode("utf-8", errors="ignore").strip()
            rc = await proc.wait()
            ok = rc == 0 and part.exists() and part.stat().st_size > 1024
            if ok:
                with open(part, "rb") as fh:
                    head = fh.read(64).lower()
                ok = b"<html" not in head and b"<!doctype" not in head
            if ok:
                os.replace(part, dest)
            else:
                try:
                    part.unlink()
                except OSError:
                    pass
                fails.append(name)
                if tail:
                    _LORA_JOB["log"] = (_LORA_JOB["log"] + [tail[-200:]])[-4:]
        new = sorted(_lora_files(d) - before)
        _LORA_JOB.update(new=new, failed=fails)
        if fails and not new:
            _LORA_JOB.update(state="error", error="받기 실패: " + ", ".join(fails[:3]) + (" / " + _LORA_JOB["log"][-1] if _LORA_JOB["log"] else ""))
        else:
            _LORA_JOB["state"] = "done"
    except Exception as exc:
        _LORA_JOB.update(state="error", error=str(exc)[:300])


@routes.post("/mobile_api/lora/drive_get")
async def lora_drive_get(request: web.Request) -> web.Response:
    try:
        body = await request.json()
    except Exception:
        body = {}
    items = []
    for it in (body.get("items") or [])[:60]:
        if not isinstance(it, dict):
            continue
        fid = str(it.get("id") or "")
        name = os.path.basename(str(it.get("name") or "").replace("\\", "/"))
        if _DRIVE_ID_RE.fullmatch(fid) and name.lower().endswith(_LORA_EXTS) and not name.startswith("."):
            items.append((fid, name))
    if not items:
        return web.json_response({"error": "받을 LoRA를 골라 주세요."}, status=400)
    if _LORA_JOB.get("state") == "running":
        return web.json_response({"error": "다른 LoRA를 받는 중입니다."}, status=409)
    asyncio.create_task(_run_drive_job(items))
    return web.json_response({"status": "started", "total": len(items)})



@routes.post("/mobile_api/restart")
async def trigger_restart(request: web.Request) -> web.Response:
    asyncio.create_task(_schedule_restart(0.6))
    return web.json_response({"status": "restarting"})

async def _schedule_shutdown(delay: float = 0.5) -> None:
    import signal
    await asyncio.sleep(delay)
    try:
        _sync_presets_to_gdrive(wait=True)
    except Exception:
        pass
    try:
        os.kill(os.getpid(), signal.SIGTERM)
    except Exception:
        os._exit(0)


@routes.post("/mobile_api/shutdown")
async def trigger_shutdown(request: web.Request) -> web.Response:
    asyncio.create_task(_schedule_shutdown(0.5))
    return web.json_response({"status": "shutting_down"})




def _rclone_err(raw: bytes | str, default: str) -> str:
    """rclone 오류는 끝부분에 진짜 원인이 있다 → NOTICE 줄을 빼고, 길면 앞뒤를 남긴다."""
    t = raw.decode("utf-8", errors="ignore") if isinstance(raw, (bytes, bytearray)) else str(raw or "")
    lines = [ln for ln in t.splitlines() if ln.strip() and "NOTICE:" not in ln]
    t = " ".join(lines).strip() or default
    t = re.sub(r"https://www\.googleapis\.com/\S+", "googleapis", t)
    return t if len(t) <= 300 else t[:90] + " … " + t[-200:]


def _gdrive_outputs_cmd() -> tuple[list[str] | None, str]:
    target = os.environ.get("ANIMA_GDRIVE_OUTPUTS", "").strip().rstrip("/")
    if not target:
        return None, ""
    cmd = ["rclone"]
    conf = os.environ.get("ANIMA_RCLONE_CONF", "").strip()
    if conf and Path(conf).exists():
        cmd += ["--config", conf]
    return cmd, target



GDRIVE_SUBFOLDER_FILE = Path("/dev/shm/.anima_gdrive_subfolder.txt")

# Google 로그인 토큰(drive.file)은 예전에 내장 토큰으로 올린 파일을 볼 수 없다.
# 그래서 로그인 중에는 갤러리 맨 위에 "@old" 가상 폴더를 두고, 그 아래 경로는
# 예전 내장 토큰(<remote>_orig 섹션)으로 읽는다. 보기 전용(폴더 생성·저장 위치 지정 불가).
GDRIVE_OLD_PREFIX = "@old"
GDRIVE_OLD_LABEL = "기존 폴더 (예전 업로드)"


def _gdrive_old_target(target: str) -> str:
    conf = os.environ.get("ANIMA_RCLONE_CONF", "").strip()
    if not target or ":" not in target or not conf:
        return ""
    remote, rest = target.split(":", 1)
    try:
        if _gauth.has_orig_remote(conf, remote):
            return f"{remote}_orig:{rest}"
    except Exception:
        pass
    return ""


def _gdrive_resolve(rel: str) -> tuple[list[str] | None, str, str, bool]:
    """rel 경로 → (rclone cmd, 실제 원격 경로, 안쪽 rel, 기존폴더 여부)"""
    cmd, target = _gdrive_outputs_cmd()
    if not cmd:
        return None, "", rel, False
    if rel == GDRIVE_OLD_PREFIX or rel.startswith(GDRIVE_OLD_PREFIX + "/"):
        old = _gdrive_old_target(target)
        if not old:
            return None, "", rel, True
        inner = rel[len(GDRIVE_OLD_PREFIX):].strip("/")
        return cmd, (f"{old}/{inner}" if inner else old), inner, True
    return cmd, (f"{target}/{rel}" if rel else target), rel, False


async def _gdrive_cat(rel: str) -> bytes:
    cmd, remote_path, _, _ = _gdrive_resolve(rel)
    if not cmd:
        raise ValueError("Google Drive not configured")
    proc = await asyncio.create_subprocess_exec(
        *cmd, "cat", remote_path,
        stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE,
    )
    data, _ = await asyncio.wait_for(proc.communicate(), timeout=30)
    if proc.returncode != 0 or not data:
        raise FileNotFoundError("Google Drive image not found")
    return data


def _clean_rel_path(raw: str) -> str:
    """Normalize a relative Google Drive path safely (allow nested folders, block traversal)."""
    s = (raw or "").replace("\\", "/").strip().strip("/")
    if not s or "\x00" in s:
        return ""
    parts = []
    for seg in s.split("/"):
        seg = seg.strip()
        if not seg or seg == ".":
            continue
        if seg == "..":
            return ""
        parts.append(seg)
    return "/".join(parts)


def _get_active_gdrive_subfolder() -> str:
    try:
        if GDRIVE_SUBFOLDER_FILE.exists():
            return _clean_rel_path(GDRIVE_SUBFOLDER_FILE.read_text(encoding="utf-8"))
    except Exception:
        pass
    return ""


@routes.get("/mobile_api/gdrive/status")
async def gdrive_upload_status(request: web.Request) -> web.Response:
    target = os.environ.get("ANIMA_GDRIVE_OUTPUTS", "").strip().rstrip("/")
    active_sub = _get_active_gdrive_subfolder()
    info = {
        "enabled": bool(target),
        "target": target,
        "active_subfolder": active_sub,
        "uploaded_count": 0,
        "failed_count": 0,
        "last_file": "",
        "last_error": "",
        "mode": "",
        "updated_at": "",
    }
    st_file = Path("/dev/shm/.anima_cloud_status.json")
    if st_file.exists():
        try:
            loaded = json.loads(st_file.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                info.update(loaded)
        except Exception:
            pass
    info["active_subfolder"] = active_sub
    return web.json_response(info)


@routes.post("/mobile_api/gdrive/subfolder")
async def set_gdrive_upload_subfolder(request: web.Request) -> web.Response:
    cmd, target = _gdrive_outputs_cmd()
    if not cmd:
        return web.json_response({"error": "Google Drive not configured"}, status=400)
    try:
        body = await request.json()
        sub = _clean_rel_path(body.get("subfolder", ""))
        if sub == GDRIVE_OLD_PREFIX or sub.startswith(GDRIVE_OLD_PREFIX + "/"):
            return web.json_response({"error": "기존 폴더는 보기 전용이라 저장 위치로 지정할 수 없습니다."}, status=400)
        if sub.startswith("_mobile_sync"):
            return web.json_response({"error": "_mobile_sync는 시스템 예약 폴더입니다."}, status=400)
        if sub:
            proc = await asyncio.create_subprocess_exec(
                *cmd, "mkdir", f"{target}/{sub}",
                stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE,
            )
            _, stderr = await asyncio.wait_for(proc.communicate(), timeout=20)
            if proc.returncode != 0:
                err = _rclone_err(stderr, "mkdir failed")
                return web.json_response({"error": err}, status=500)
        GDRIVE_SUBFOLDER_FILE.write_text(sub, encoding="utf-8")
        return web.json_response({"status": "ok", "active_subfolder": sub})
    except Exception as exc:
        return web.json_response({"error": str(exc)}, status=500)


@routes.post("/mobile_api/gdrive/mkdir")
async def mkdir_gdrive_folder(request: web.Request) -> web.Response:
    cmd, target = _gdrive_outputs_cmd()
    if not cmd:
        return web.json_response({"error": "Google Drive not configured"}, status=400)
    try:
        body = await request.json()
        parent = _clean_rel_path(body.get("parent", ""))
        name = _clean_rel_path(body.get("name", ""))
        if not name:
            return web.json_response({"error": "폴더 이름을 입력하세요."}, status=400)
        full_rel = f"{parent}/{name}" if parent else name
        if full_rel == GDRIVE_OLD_PREFIX or full_rel.startswith(GDRIVE_OLD_PREFIX + "/"):
            return web.json_response({"error": "기존 폴더는 보기 전용이라 폴더를 만들 수 없습니다."}, status=400)
        if full_rel.startswith("_mobile_sync"):
            return web.json_response({"error": "_mobile_sync는 예약된 이름입니다."}, status=400)
        proc = await asyncio.create_subprocess_exec(
            *cmd, "mkdir", f"{target}/{full_rel}",
            stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE,
        )
        _, stderr = await asyncio.wait_for(proc.communicate(), timeout=20)
        if proc.returncode != 0:
            err = _rclone_err(stderr, "rclone mkdir failed")
            return web.json_response({"error": err}, status=500)
        return web.json_response({"status": "ok", "path": full_rel})
    except Exception as exc:
        return web.json_response({"error": str(exc)}, status=500)


@routes.get("/mobile_api/gdrive/list")
async def list_gdrive_images(request: web.Request) -> web.Response:
    cmd, target = _gdrive_outputs_cmd()
    if not cmd:
        return web.json_response({"enabled": False, "items": [], "folders": [], "current_path": "", "active_subfolder": ""})
    try:
        limit = min(200, max(1, int(request.rel_url.query.get("limit", "60"))))
    except Exception:
        limit = 60
    rel_path = _clean_rel_path(request.rel_url.query.get("path", ""))
    recursive = request.rel_url.query.get("recursive", "0") == "1"
    active_sub = _get_active_gdrive_subfolder()
    old_target = _gdrive_old_target(target)

    async def _ls(remote_dir: str) -> tuple[list, str]:
        args = ["lsjson", "--no-mimetype"]
        if recursive:
            args += ["-R", "--files-only", "--fast-list"]
        args.append(remote_dir)
        proc = await asyncio.create_subprocess_exec(
            *cmd, *args, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE,
        )
        stdout, stderr = await asyncio.wait_for(proc.communicate(), timeout=30)
        if proc.returncode != 0:
            return [], _rclone_err(stderr, "rclone lsjson failed")
        return json.loads(stdout.decode("utf-8", errors="ignore") or "[]"), ""

    exts = {".png", ".webp", ".jpg", ".jpeg"}

    def _collect(raw: list, base_rel: str, prefix: str, folders: list, imgs: list) -> None:
        # base_rel: 실제 원격 기준 rel, prefix: 화면용 경로 앞부분("@old" 또는 "")
        for x in raw:
            entry_path = (x.get("Path") or x.get("Name") or "").replace("\\", "/").strip("/")
            if not entry_path:
                continue
            inner = f"{base_rel}/{entry_path}" if base_rel else entry_path
            if inner == "_mobile_sync" or inner.startswith("_mobile_sync/"):
                continue
            full_rel = f"{prefix}/{inner}" if prefix else inner
            if x.get("IsDir"):
                folders.append({"name": x.get("Name", entry_path), "path": full_rel})
            elif Path(entry_path).suffix.lower() in exts:
                imgs.append({
                    "name": full_rel,
                    "basename": Path(full_rel).name,
                    "folder": "/".join(full_rel.split("/")[:-1]),
                    "size": x.get("Size", 0),
                    "mtime": x.get("ModTime", ""),
                    "old": bool(prefix),
                })

    try:
        folders: list = []
        imgs: list = []
        errors: list = []
        _, remote_dir, inner_rel, is_old = _gdrive_resolve(rel_path)
        if is_old and not old_target:
            return web.json_response({
                "enabled": True, "items": [], "folders": [], "current_path": rel_path,
                "active_subfolder": active_sub, "read_only": True,
                "error": "기존 폴더를 읽을 내장 토큰이 없습니다.",
            })
        raw, err = await _ls(remote_dir)
        if err:
            errors.append(err)
        _collect(raw, inner_rel, GDRIVE_OLD_PREFIX if is_old else "", folders, imgs)
        if not rel_path and old_target:
            if recursive:
                # 전체 보기: 로그인 계정 폴더 + 기존 폴더를 날짜순으로 합쳐서 보여 준다
                raw_old, err_old = await _ls(old_target)
                if err_old:
                    errors.append("기존 폴더: " + err_old)
                _collect(raw_old, "", GDRIVE_OLD_PREFIX, folders, imgs)
            else:
                folders.insert(0, {"name": GDRIVE_OLD_LABEL, "path": GDRIVE_OLD_PREFIX, "old": True})
        rest = [f for f in folders if not f.get("old")]
        rest.sort(key=lambda f: f["name"].lower())
        folders = [f for f in folders if f.get("old")] + rest
        imgs.sort(key=lambda x: x["mtime"], reverse=True)
        payload = {
            "enabled": True,
            "current_path": rel_path,
            "active_subfolder": active_sub,
            "recursive": recursive,
            "read_only": is_old,
            "old_available": bool(old_target),
            "old_label": GDRIVE_OLD_LABEL,
            "folders": folders,
            "items": imgs[:limit],
        }
        if errors and not imgs and not folders:
            payload["error"] = errors[0]
        elif errors:
            payload["warn"] = errors[0]
        return web.json_response(payload)
    except Exception as exc:
        return web.json_response({
            "enabled": True, "items": [], "folders": [],
            "current_path": rel_path, "active_subfolder": active_sub, "error": str(exc),
        })


GDRIVE_SKIP_DIR = Path("/dev/shm/.anima_skipupload") if Path("/dev/shm").is_dir() else Path(tempfile.gettempdir()) / ".anima_skipupload"
GDRIVE_UPLOAD_MAP = Path("/dev/shm/.anima_upload_map.json") if Path("/dev/shm").is_dir() else Path(tempfile.gettempdir()) / ".anima_upload_map.json"


async def _gdrive_deletefile(remote_path: str) -> tuple[bool, str]:
    cmd, _ = _gdrive_outputs_cmd()
    if not cmd:
        return False, "Google Drive not configured"
    proc = await asyncio.create_subprocess_exec(
        *cmd, "deletefile", remote_path,
        stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE,
    )
    _, stderr = await asyncio.wait_for(proc.communicate(), timeout=30)
    if proc.returncode != 0:
        return False, _rclone_err(stderr, "deletefile failed")
    return True, ""


@routes.post("/mobile_api/gdrive/forget")
async def gdrive_forget_image(request: web.Request) -> web.Response:
    """이 사진을 구글 드라이브에 남기지 않는다.
    - gdrive_name: 드라이브 갤러리의 사진 → 바로 삭제
    - filename: 방금 생성한 사진 → 아직 안 올라갔으면 업로드를 막고, 이미 올라갔으면 올라간 파일을 삭제"""
    cmd, target = _gdrive_outputs_cmd()
    if not cmd:
        return web.json_response({"error": "구글 드라이브 연동이 꺼져 있습니다."}, status=400)
    try:
        body = await request.json()
    except Exception:
        body = {}
    gname = _clean_rel_path(body.get("gdrive_name", "")) if body.get("gdrive_name") else ""
    if gname:
        if gname == GDRIVE_OLD_PREFIX or gname.startswith(GDRIVE_OLD_PREFIX + "/"):
            return web.json_response({"error": "기존 폴더 사진은 보기 전용이라 여기서 지울 수 없습니다."}, status=400)
        _, remote_path, _, _ = _gdrive_resolve(gname)
        ok, err = await _gdrive_deletefile(remote_path)
        if not ok:
            return web.json_response({"error": err}, status=500)
        return web.json_response({"status": "deleted", "name": gname})

    fname = Path(str(body.get("filename") or "")).name
    if not fname:
        return web.json_response({"error": "filename 또는 gdrive_name이 필요합니다."}, status=400)
    names = {fname, str(Path(fname).with_suffix(".webp"))}
    # 1) 업로드 감시자가 아직 안 올렸으면 건너뛰게 표시
    try:
        GDRIVE_SKIP_DIR.mkdir(parents=True, exist_ok=True)
        for n in names:
            (GDRIVE_SKIP_DIR / n).touch()
    except Exception:
        pass
    # 2) 이미 올라갔으면 올라간 파일을 지운다
    try:
        upmap = json.loads(GDRIVE_UPLOAD_MAP.read_text(encoding="utf-8")) if GDRIVE_UPLOAD_MAP.exists() else {}
    except Exception:
        upmap = {}
    remote = next((upmap[n] for n in names if n in upmap), "")
    status = "skipped"
    if remote:
        ok, err = await _gdrive_deletefile(remote)
        if not ok:
            return web.json_response({"error": err}, status=500)
        status = "deleted"
        # 이미 올라간 파일을 지웠으니 건너뛰기 표시는 필요 없다 (같은 이름의 다음 그림이 막히지 않게)
        for n in names:
            try:
                (GDRIVE_SKIP_DIR / n).unlink(missing_ok=True)
            except Exception:
                pass
        try:
            upmap = {k: v for k, v in upmap.items() if v != remote}
            GDRIVE_UPLOAD_MAP.write_text(json.dumps(upmap, ensure_ascii=False), encoding="utf-8")
        except Exception:
            pass
    # 3) 로컬 output 에 남아 있으면 같이 지운다 (기록 남기지 않기 의도와 같게)
    try:
        out_dir = Path(folder_paths.get_output_directory())
        for p in out_dir.rglob("*"):
            if p.is_file() and p.name in names:
                p.unlink(missing_ok=True)
    except Exception:
        pass
    return web.json_response({"status": status, "remote": remote.split("/")[-1] if remote else ""})


@routes.get("/mobile_api/gdrive/image")
async def stream_gdrive_image(request: web.Request) -> web.Response:
    """Stream image directly from Google Drive (including nested subfolders) via rclone cat."""
    cmd, target = _gdrive_outputs_cmd()
    if not cmd:
        return web.Response(text="Google Drive not configured", status=404)
    rel_name = _clean_rel_path(request.rel_url.query.get("name", ""))
    if not rel_name:
        return web.Response(text="name required", status=400)
    try:
        try:
            data = await _gdrive_cat(rel_name)
        except (FileNotFoundError, ValueError):
            return web.Response(text="Image not found on Google Drive", status=404)
        if request.rel_url.query.get("thumb", "0") == "1":
            try:
                from PIL import Image
                import io
                with Image.open(io.BytesIO(data)) as im:
                    im.thumbnail((360, 360))
                    buf = io.BytesIO()
                    im.save(buf, format="WEBP", quality=76, method=3)
                    return web.Response(
                        body=buf.getvalue(),
                        content_type="image/webp",
                        headers={"Cache-Control": "private, max-age=7200"},
                    )
            except Exception:
                pass
        ext = Path(rel_name).suffix.lower()
        mime = {
            ".webp": "image/webp",
            ".png": "image/png",
            ".jpg": "image/jpeg",
            ".jpeg": "image/jpeg",
        }.get(ext, "application/octet-stream")
        return web.Response(
            body=data,
            content_type=mime,
            headers={"Cache-Control": "private, max-age=3600"},
        )
    except Exception as exc:
        return web.Response(text=str(exc), status=500)

@routes.post("/mobile_api/copy_to_input")
async def copy_output_to_input(request: web.Request) -> web.Response:
    try:
        body = await request.json()
        gdrive_name = _clean_rel_path(body.get("gdrive_name", "")) if body.get("gdrive_name") else ""
        in_dir = Path(folder_paths.get_input_directory())
        in_dir.mkdir(parents=True, exist_ok=True)
        cached = _decode_image_b64(body)
        if cached:
            data, name = cached
            dst_name = f"i2i_{Path(name).stem}.png"
            from PIL import Image
            Image.open(io.BytesIO(data)).convert("RGB").save(in_dir / dst_name, format="PNG")
            return web.json_response({"status": "ok", "input_name": dst_name})
        if gdrive_name:
            try:
                data = await _gdrive_cat(gdrive_name)
            except ValueError:
                return web.json_response({"error": "Google Drive not configured"}, status=400)
            except FileNotFoundError:
                return web.json_response({"error": "Failed to fetch image from Google Drive"}, status=404)
            dst_name = f"i2i_{Path(gdrive_name).name}"
            (in_dir / dst_name).write_bytes(data)
            return web.json_response({"status": "ok", "input_name": dst_name})

        filename = Path(body.get("filename", "")).name
        subfolder = body.get("subfolder", "").strip("/\\")
        if not filename:
            return web.json_response({"error": "filename required"}, status=400)
        out_dir = Path(folder_paths.get_output_directory())
        src = (out_dir / subfolder / filename) if subfolder else (out_dir / filename)
        if not src.exists():
            return web.json_response({"error": "Source image not found"}, status=404)
        dst_name = f"i2i_{filename}"
        dst = in_dir / dst_name
        dst.write_bytes(src.read_bytes())
        return web.json_response({"status": "ok", "input_name": dst_name})
    except Exception as exc:
        return web.json_response({"error": str(exc)}, status=500)



SORA_MODEL_URL = "https://huggingface.co/yeshunguang12/NAI-SORA/resolve/main/censor/sora_engine.onnx"
SORA_MODEL_PATH = EXT_DIR / "models" / "sora_engine.onnx"
_SORA_SESSION = None


def _get_sora_session():
    global _SORA_SESSION
    if _SORA_SESSION is not None:
        return _SORA_SESSION
    import onnxruntime as ort
    if not SORA_MODEL_PATH.exists():
        raise FileNotFoundError("sora_engine.onnx 모델이 아직 다운로드되지 않았습니다.")
    _SORA_SESSION = ort.InferenceSession(str(SORA_MODEL_PATH), providers=["CPUExecutionProvider"])
    return _SORA_SESSION


def _decode_image_b64(body: dict) -> tuple[bytes, str] | None:
    raw = body.get("image_b64") or ""
    if not raw:
        return None
    if "," in raw:
        raw = raw.split(",", 1)[1]
    data = base64.b64decode(raw)
    if not data:
        raise ValueError("이미지 데이터가 비어 있습니다.")
    name = Path(str(body.get("filename") or "cached.png")).name or "cached.png"
    return data, name


async def _load_image_bytes_from_req(body: dict) -> tuple[bytes, str]:
    cached = _decode_image_b64(body)
    if cached:
        return cached
    gdrive_name = _clean_rel_path(body.get("gdrive_name", "")) if body.get("gdrive_name") else ""
    if gdrive_name:
        return await _gdrive_cat(gdrive_name), gdrive_name

    filename = Path(body.get("filename", "")).name
    subfolder = body.get("subfolder", "").strip("/\\")
    if not filename:
        raise ValueError("filename required")
    out_dir = Path(folder_paths.get_output_directory())
    src = (out_dir / subfolder / filename) if subfolder else (out_dir / filename)
    if not src.exists():
        raise FileNotFoundError("Local image not found")
    return src.read_bytes(), filename


def _run_sora_inference(img_bytes: bytes, threshold: float = 0.35) -> list[dict]:
    import numpy as np
    from PIL import Image

    sess = _get_sora_session()
    inp_meta = sess.get_inputs()[0]
    shape = inp_meta.shape
    in_h = int(shape[2]) if len(shape) >= 4 and isinstance(shape[2], int) else 560
    in_w = int(shape[3]) if len(shape) >= 4 and isinstance(shape[3], int) else 560

    im = Image.open(io.BytesIO(img_bytes)).convert("RGB")
    orig_w, orig_h = im.size
    resized = im.resize((in_w, in_h), Image.Resampling.BILINEAR)
    arr = np.asarray(resized, dtype=np.float32) / 255.0
    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
    std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
    arr = (arr - mean) / std
    tensor = np.transpose(arr, (2, 0, 1))[None, ...]

    outputs = sess.run(None, {inp_meta.name: tensor})
    # RF-DETR ONNX standard outputs: dets/boxes [1, N, 4] (cx, cy, w, h normalized), labels/logits [1, N, C], optional masks [1, N, Hm, Wm]
    boxes = None
    logits = None
    for out in outputs:
        if out.ndim == 3 and out.shape[-1] == 4 and boxes is None:
            boxes = out[0]
        elif out.ndim == 3 and out.shape[-1] != 4 and logits is None:
            logits = out[0]

    if boxes is None or logits is None:
        return []

    # Sigmoid on logits
    probs = 1.0 / (1.0 + np.exp(-np.clip(logits, -20, 20)))
    scores = probs.max(axis=-1)
    class_ids = probs.argmax(axis=-1)

    detections = []
    for idx in range(len(scores)):
        sc = float(scores[idx])
        if sc < threshold:
            continue
        cx, cy, bw, bh = [float(v) for v in boxes[idx]]
        # Handle both normalized [0..1] and pixel coordinates
        if max(abs(cx), abs(cy), abs(bw), abs(bh)) <= 1.5:
            x1 = int(max(0, (cx - bw / 2.0) * orig_w))
            y1 = int(max(0, (cy - bh / 2.0) * orig_h))
            x2 = int(min(orig_w, (cx + bw / 2.0) * orig_w))
            y2 = int(min(orig_h, (cy + bh / 2.0) * orig_h))
        else:
            sx, sy = orig_w / float(in_w), orig_h / float(in_h)
            x1 = int(max(0, (cx - bw / 2.0) * sx))
            y1 = int(max(0, (cy - bh / 2.0) * sy))
            x2 = int(min(orig_w, (cx + bw / 2.0) * sx))
            y2 = int(min(orig_h, (cy + bh / 2.0) * sy))
        if x2 <= x1 + 2 or y2 <= y1 + 2:
            continue
        detections.append({
            "id": len(detections),
            "class_id": int(class_ids[idx]),
            "score": round(sc, 3),
            "box": [x1, y1, x2, y2],
        })
    detections.sort(key=lambda d: d["score"], reverse=True)
    return detections[:24]


# ----- 로컬 LLM (~/llm 의 gateway.py): 레퍼런스 태그 추출·캐릭터 조사를 API 키 없이 처리, /llm/ 채팅 화면 중계 -----
LLM_DIR = Path.home() / "llm"
LLM_URL = "http://127.0.0.1:8090"


LLM_FILES = {"gemma": "gemma-4-26b-a4b-heretic-trial-232-Q6_K.gguf", "qwen": "RVN-Q6_K-multilingual.gguf"}


def _local_models():
    """설치가 끝난 모델 목록. 받는 중인 파일(mmproj 가 아직 없음)은 빼야 해서 mmproj 도 본다."""
    if not (LLM_DIR / "gateway.py").is_file():
        return []
    return [k for k, f in LLM_FILES.items()
            if (LLM_DIR / "models" / f).is_file() and any((LLM_DIR / "models").glob(f"mmproj-*{'gemma' if k == 'gemma' else 'Qwen'}*.gguf"))]


def _local_llm_installed():
    return bool(_local_models())


def _llm_start_gateway():
    subprocess.run(["bash", str(LLM_DIR / "llm.sh"), "start"], stdin=subprocess.DEVNULL,
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=30)


def _llm_http(path, data, timeout):
    req = urllib.request.Request(LLM_URL + path, data=data, headers={"Content-Type": "application/json"}, method="POST")
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


async def _local_llm(content, model, system=None, max_tokens=1500):
    """model = 화면에서 고른 값(local = Gemma, local-qwen = Qwen). content = OpenAI 형식 메시지 내용. 모델이 아직 올라오는 중이면 {"status": "starting"}."""
    if not _local_llm_installed():
        return web.json_response({"error": "이 서버에는 로컬 모델이 설치돼 있지 않습니다. (설치 스크립트에서 'Gemma 챗봇' 선택)"}, status=400)

    want = "qwen" if model == "local-qwen" else "gemma"

    def _call():
        try:
            st = _llm_http("/ping", b"", 10)
        except OSError:
            _llm_start_gateway()
            st = _llm_http("/ping", b"", 10)
        if st.get("model", "gemma") != want:
            try:
                st = _llm_http("/switch", want.encode("ascii"), 40)
            except urllib.error.HTTPError as e:
                if e.code == 409:          # 다른 답변을 만드는 중: 끝날 때까지 기다린다
                    return {"status": "starting"}
                return {"error": "이 모델은 아직 설치돼 있지 않거나 채팅 게이트웨이가 옛 버전입니다."}
        if st.get("error"):
            return {"error": st["error"]}
        if st.get("state") != "on":
            return {"status": "starting"}
        res = _llm_http("/v1/chat/completions", json.dumps({
            "messages": ([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": content}],
            "temperature": 0.2,
            "max_tokens": max_tokens,
            "chat_template_kwargs": {"enable_thinking": False},
        }).encode("utf-8"), 180)
        text = (res["choices"][0]["message"].get("content") or "").strip()
        return {"status": "ok", "text": text} if text else {"error": "로컬 모델 응답이 비어 있습니다."}

    try:
        out = await asyncio.to_thread(_call)
    except Exception as exc:
        return web.json_response({"error": f"로컬 모델 오류: {exc}"}, status=500)
    return web.json_response(out, status=503 if out.get("error") else 200)


@routes.get("/llm")
async def llm_page_redirect(request: web.Request) -> web.Response:
    raise web.HTTPFound("llm/")


@routes.route("*", "/llm/{tail:.*}")
async def llm_proxy(request: web.Request) -> web.StreamResponse:
    tail = request.match_info["tail"]
    if tail not in ("", "index.html", "status", "ping", "switch", "extract", "search", "v1/chat/completions") and not tail.startswith("katex/"):
        return web.Response(status=404)
    if not _local_llm_installed():
        return web.Response(status=404, text="local model is not installed")
    body = await request.read()
    out = None
    for attempt in (1, 2):
        try:
            async with ClientSession(timeout=ClientTimeout(total=None, sock_connect=5, sock_read=600)) as session:
                async with session.request(request.method, f"{LLM_URL}/{tail}", data=body or None,
                                           headers={"Content-Type": request.content_type}) as res:
                    out = web.StreamResponse(status=res.status, headers={
                        "Content-Type": res.headers.get("Content-Type", "application/json"), "Cache-Control": "no-store"})
                    await out.prepare(request)
                    async for chunk in res.content.iter_any():
                        await out.write(chunk)
                    return out
        except OSError:
            if out is not None or attempt == 2:
                break
            await asyncio.to_thread(_llm_start_gateway)
    return out if out is not None else web.Response(status=502, text="local model gateway is not running")


SITUATION_PROMPT_PATH = EXT_DIR / "situation_prompt.txt"


@routes.get("/mobile_api/situation_prompt")
async def situation_rules(request: web.Request) -> web.Response:
    text = SITUATION_PROMPT_PATH.read_text(encoding="utf-8") if SITUATION_PROMPT_PATH.is_file() else ""
    return web.json_response({"instruction": text})


@routes.post("/mobile_api/situation_prompt")
async def situation_to_prompt(request: web.Request) -> web.Response:
    """상황 설명(한글) + 지시문 → 영문 프롬프트. 설정의 AI 모델(로컬 또는 Gemini)을 쓴다."""
    try:
        body = await request.json()
        situation = (body.get("situation") or "").strip()[:4000]
        rules = (body.get("instruction") or "").strip()[:20000]
        model = (body.get("model") or "gemini-2.5-flash").strip()
        api_key = (body.get("api_key") or "").strip()
        if not situation:
            return web.json_response({"error": "상황을 적어 주세요."}, status=400)
        if not rules and SITUATION_PROMPT_PATH.is_file():
            rules = SITUATION_PROMPT_PATH.read_text(encoding="utf-8")
        if model.startswith("local"):
            res = await _local_llm(situation, model, system=rules, max_tokens=3000)
            out = json.loads(res.text)
            if out.get("status") != "ok":
                return res
            text = out["text"]
        else:
            if not api_key:
                return web.json_response({"error": "설정 탭에서 Google AI API 키를 먼저 입력하세요."}, status=400)
            url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent?key={api_key}"
            payload = json.dumps({"systemInstruction": {"parts": [{"text": rules}]},
                                  "contents": [{"parts": [{"text": situation}]}]}).encode("utf-8")

            def _call():
                req = urllib.request.Request(url, data=payload, headers={"Content-Type": "application/json"}, method="POST")
                with urllib.request.urlopen(req, timeout=90) as resp:
                    return json.loads(resp.read().decode("utf-8"))

            data = await asyncio.to_thread(_call)
            parts = (data.get("candidates") or [{}])[0].get("content", {}).get("parts", [])
            text = "".join(p.get("text", "") for p in parts).strip()
        fence = re.search(r"```[^\n]*\n(.*?)```", text, re.S)
        text = (fence.group(1) if fence else text).strip()
        if not text:
            return web.json_response({"error": "AI 응답이 비어 있습니다."}, status=502)
        return web.json_response({"status": "ok", "text": text})
    except urllib.error.HTTPError as he:
        return web.json_response({"error": f"Gemini API 오류 ({he.code})"}, status=502)
    except Exception as exc:
        return web.json_response({"error": str(exc)}, status=500)


@routes.post("/mobile_api/gemini_char")
async def gemini_character_lookup(request: web.Request) -> web.Response:
    """Proxy Google AI Gemini API call with Google Search grounding (API key is never written to disk)."""
    try:
        body = await request.json()
        api_key = (body.get("api_key") or "").strip()
        prompt = (body.get("prompt") or "").strip()
        model = (body.get("model") or "gemini-2.5-flash").strip()
        if model.startswith("local") and prompt:
            return await _local_llm(prompt, model)
        if not api_key:
            return web.json_response({"error": "설정 탭에서 Google AI API 키를 먼저 입력하세요."}, status=400)
        if not prompt:
            return web.json_response({"error": "프롬프트가 비어 있습니다."}, status=400)

        url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent?key={api_key}"
        payload = json.dumps({
            "contents": [{"parts": [{"text": prompt}]}],
            "tools": [{"google_search": {}}],
        }).encode("utf-8")

        def _call():
            req = urllib.request.Request(
                url, data=payload,
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=45) as resp:
                return json.loads(resp.read().decode("utf-8"))

        res_json = await asyncio.to_thread(_call)
        candidates = res_json.get("candidates") or []
        if not candidates:
            return web.json_response({"error": "Gemini 응답이 비어 있습니다."}, status=502)
        parts = candidates[0].get("content", {}).get("parts", [])
        text = "\n".join(p.get("text", "") for p in parts if p.get("text")).strip()
        return web.json_response({"status": "ok", "text": text})
    except urllib.error.HTTPError as he:
        detail = he.read().decode("utf-8", errors="ignore")
        return web.json_response({"error": f"Gemini API 오류 ({he.code}): {detail[:240]}"}, status=he.code)
    except Exception as exc:
        return web.json_response({"error": str(exc)}, status=500)


@routes.get("/mobile_api/sora/status")
async def sora_status(request: web.Request) -> web.Response:
    has_ort = True
    try:
        import onnxruntime  # noqa: F401
    except Exception:
        has_ort = False
    return web.json_response({
        "onnxruntime": has_ort,
        "model_ready": SORA_MODEL_PATH.exists() and SORA_MODEL_PATH.stat().st_size > 1_000_000,
    })


@routes.post("/mobile_api/sora/download")
async def sora_download(request: web.Request) -> web.Response:
    try:
        SORA_MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
        def _dl():
            req = urllib.request.Request(SORA_MODEL_URL, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=180) as resp:
                with SORA_MODEL_PATH.open("wb") as f:
                    shutil.copyfileobj(resp, f)
        await asyncio.to_thread(_dl)
        return web.json_response({"status": "ok", "size": SORA_MODEL_PATH.stat().st_size})
    except Exception as exc:
        return web.json_response({"error": str(exc)}, status=500)


@routes.post("/mobile_api/sora/detect")
async def sora_detect(request: web.Request) -> web.Response:
    try:
        body = await request.json()
        threshold = float(body.get("threshold", 0.35))
        img_bytes, _ = await _load_image_bytes_from_req(body)
        dets = await asyncio.to_thread(_run_sora_inference, img_bytes, threshold)
        return web.json_response({"status": "ok", "detections": dets})
    except Exception as exc:
        return web.json_response({"error": str(exc)}, status=500)


@routes.post("/mobile_api/sora/censor")
async def sora_censor(request: web.Request) -> web.Response:
    """Apply mosaic, blur, or black bar to selected boxes in memory and return PNG data URL."""
    try:
        from PIL import Image, ImageDraw, ImageFilter

        body = await request.json()
        mode = body.get("mode", "mosaic")
        boxes = body.get("boxes") or []
        strength = max(4, min(48, int(body.get("strength", 16))))
        img_bytes, fname = await _load_image_bytes_from_req(body)

        im = Image.open(io.BytesIO(img_bytes)).convert("RGB")
        draw = ImageDraw.Draw(im)
        for box in boxes:
            x1, y1, x2, y2 = [int(v) for v in box]
            if x2 <= x1 or y2 <= y1:
                continue
            region = im.crop((x1, y1, x2, y2))
            if mode == "mosaic":
                w, h = region.size
                sw = max(1, w // strength)
                sh = max(1, h // strength)
                pix = region.resize((sw, sh), Image.Resampling.NEAREST).resize((w, h), Image.Resampling.NEAREST)
                im.paste(pix, (x1, y1))
            elif mode == "blur":
                im.paste(region.filter(ImageFilter.GaussianBlur(radius=strength)), (x1, y1))
            else:
                draw.rectangle([x1, y1, x2, y2], fill=(10, 10, 14))

        buf = io.BytesIO()
        im.save(buf, format="PNG")
        b64 = base64.b64encode(buf.getvalue()).decode("ascii")
        return web.json_response({"status": "ok", "data_url": f"data:image/png;base64,{b64}", "filename": f"censored_{Path(fname).stem}.png"})
    except Exception as exc:
        return web.json_response({"error": str(exc)}, status=500)


@routes.post("/mobile_api/sora/inpaint_mask")
async def sora_inpaint_mask(request: web.Request) -> web.Response:
    """Save source image + alpha mask PNG into ComfyUI/input/ for 1-tap SORA region inpainting."""
    try:
        from PIL import Image, ImageDraw

        body = await request.json()
        boxes = body.get("boxes") or []
        pad = int(body.get("pad", 16))
        img_bytes, fname = await _load_image_bytes_from_req(body)

        im = Image.open(io.BytesIO(img_bytes)).convert("RGB")
        w, h = im.size
        mask = Image.new("RGBA", (w, h), (0, 0, 0, 255))
        draw = ImageDraw.Draw(mask)
        for box in boxes:
            x1, y1, x2, y2 = [int(v) for v in box]
            draw.rectangle([max(0, x1 - pad), max(0, y1 - pad), min(w, x2 + pad), min(h, y2 + pad)], fill=(255, 255, 255, 0))

        in_dir = Path(folder_paths.get_input_directory())
        in_dir.mkdir(parents=True, exist_ok=True)
        stem = Path(fname).stem
        src_name = f"inpaint_src_{stem}.png"
        msk_name = f"inpaint_msk_{stem}.png"
        im.save(in_dir / src_name, format="PNG")
        mask.save(in_dir / msk_name, format="PNG")
        return web.json_response({"status": "ok", "input_name": src_name, "mask_name": msk_name})
    except Exception as exc:
        return web.json_response({"error": str(exc)}, status=500)



TOONOUT_MODEL_URL = "https://huggingface.co/yeshunguang12/NAI-SORA/resolve/main/censor/bg/toonout.onnx"
TOONOUT_MODEL_PATH = EXT_DIR / "models" / "toonout.onnx"
_TOONOUT_SESSION = None


def _get_toonout_session():
    global _TOONOUT_SESSION
    if _TOONOUT_SESSION is not None:
        return _TOONOUT_SESSION
    import onnxruntime as ort
    if not TOONOUT_MODEL_PATH.exists():
        raise FileNotFoundError("toonout.onnx 모델이 아직 다운로드되지 않았습니다.")
    _TOONOUT_SESSION = ort.InferenceSession(str(TOONOUT_MODEL_PATH), providers=["CPUExecutionProvider"])
    return _TOONOUT_SESSION


def _run_toonout_matte(img_bytes: bytes):
    """Run toonout.onnx (BiRefNet) and return (RGB PIL Image, L-mode alpha mask PIL Image)."""
    import numpy as np
    from PIL import Image

    sess = _get_toonout_session()
    inp = sess.get_inputs()[0]
    shape = inp.shape
    in_h = int(shape[2]) if len(shape) >= 4 and isinstance(shape[2], int) else 1024
    in_w = int(shape[3]) if len(shape) >= 4 and isinstance(shape[3], int) else 1024

    orig = Image.open(io.BytesIO(img_bytes)).convert("RGB")
    ow, oh = orig.size
    resized = orig.resize((in_w, in_h), Image.Resampling.BILINEAR)
    arr = np.asarray(resized, dtype=np.float32) / 255.0
    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
    std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
    arr = (arr - mean) / std
    dtype = np.float16 if "float16" in (inp.type or "") else np.float32
    tensor = np.transpose(arr, (2, 0, 1))[None, ...].astype(dtype)

    out = sess.run(None, {inp.name: tensor})[0]
    pred = np.squeeze(out).astype(np.float32)
    if pred.min() < 0.0 or pred.max() > 1.0:
        pred = 1.0 / (1.0 + np.exp(-np.clip(pred, -20.0, 20.0)))
    pred = (pred - pred.min()) / (pred.max() - pred.min() + 1e-8)
    mask = Image.fromarray((pred * 255.0).clip(0, 255).astype(np.uint8), mode="L").resize((ow, oh), Image.Resampling.BILINEAR)
    return orig, mask


@routes.get("/mobile_api/bg/status")
async def bg_status(request: web.Request) -> web.Response:
    has_ort = True
    try:
        import onnxruntime  # noqa: F401
    except Exception:
        has_ort = False
    return web.json_response({
        "onnxruntime": has_ort,
        "model_ready": TOONOUT_MODEL_PATH.exists() and TOONOUT_MODEL_PATH.stat().st_size > 1_000_000,
    })


@routes.post("/mobile_api/bg/download")
async def bg_download(request: web.Request) -> web.Response:
    try:
        TOONOUT_MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
        def _dl():
            req = urllib.request.Request(TOONOUT_MODEL_URL, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=240) as resp:
                with TOONOUT_MODEL_PATH.open("wb") as f:
                    shutil.copyfileobj(resp, f)
        await asyncio.to_thread(_dl)
        return web.json_response({"status": "ok", "size": TOONOUT_MODEL_PATH.stat().st_size})
    except Exception as exc:
        return web.json_response({"error": str(exc)}, status=500)


@routes.post("/mobile_api/bg/remove")
async def bg_remove(request: web.Request) -> web.Response:
    """Remove background with toonout.onnx and return transparent PNG data URL."""
    try:
        body = await request.json()
        img_bytes, fname = await _load_image_bytes_from_req(body)
        def _proc():
            orig, mask = _run_toonout_matte(img_bytes)
            rgba = orig.convert("RGBA")
            rgba.putalpha(mask)
            buf = io.BytesIO()
            rgba.save(buf, format="PNG")
            return base64.b64encode(buf.getvalue()).decode("ascii")
        b64 = await asyncio.to_thread(_proc)
        return web.json_response({"status": "ok", "data_url": f"data:image/png;base64,{b64}", "filename": f"nobg_{Path(fname).stem}.png"})
    except Exception as exc:
        return web.json_response({"error": str(exc)}, status=500)


@routes.post("/mobile_api/parallax")
async def make_parallax_webp(request: web.Request) -> web.Response:
    """Generate a smooth 2.5D parallax animated WebP (3s loop) using toonout matte if available."""
    try:
        import math
        from PIL import Image, ImageFilter

        body = await request.json()
        img_bytes, fname = await _load_image_bytes_from_req(body)
        frames_count = max(16, min(48, int(body.get("frames", 28))))

        def _render():
            orig = Image.open(io.BytesIO(img_bytes)).convert("RGB")
            # Scale down to mobile-friendly size for fast encoding
            max_side = 768
            if max(orig.size) > max_side:
                ratio = max_side / float(max(orig.size))
                orig = orig.resize((int(orig.width * ratio), int(orig.height * ratio)), Image.Resampling.LANCZOS)
            w, h = orig.size

            fg_rgba = None
            bg_img = orig
            if TOONOUT_MODEL_PATH.exists():
                try:
                    buf0 = io.BytesIO()
                    orig.save(buf0, format="PNG")
                    _, mask = _run_toonout_matte(buf0.getvalue())
                    fg_rgba = orig.convert("RGBA")
                    fg_rgba.putalpha(mask)
                    bg_img = orig.filter(ImageFilter.GaussianBlur(radius=3))
                except Exception:
                    fg_rgba = None

            # Prepare slightly oversized canvas for parallax margin
            pad_x = max(14, int(w * 0.045))
            pad_y = max(10, int(h * 0.03))
            bg_big = bg_img.resize((w + pad_x * 2, h + pad_y * 2), Image.Resampling.BILINEAR)
            fg_big = fg_rgba.resize((w + pad_x * 2, h + pad_y * 2), Image.Resampling.BILINEAR) if fg_rgba else None

            out_frames = []
            for i in range(frames_count):
                ang = (2.0 * math.pi * i) / frames_count
                dx_bg = int(math.cos(ang) * pad_x * 0.55)
                dy_bg = int(math.sin(ang) * pad_y * 0.45)
                frame = bg_big.crop((pad_x + dx_bg, pad_y + dy_bg, pad_x + dx_bg + w, pad_y + dy_bg + h)).convert("RGBA")
                if fg_big is not None:
                    dx_fg = int(-math.cos(ang) * pad_x * 0.45)
                    dy_fg = int(-math.sin(ang) * pad_y * 0.35)
                    fg_crop = fg_big.crop((pad_x + dx_fg, pad_y + dy_fg, pad_x + dx_fg + w, pad_y + dy_fg + h))
                    frame.alpha_composite(fg_crop)
                out_frames.append(frame.convert("RGB"))

            buf = io.BytesIO()
            out_frames[0].save(
                buf, format="WEBP", save_all=True, append_images=out_frames[1:],
                duration=85, loop=0, quality=84, method=4,
            )
            return base64.b64encode(buf.getvalue()).decode("ascii")

        b64 = await asyncio.to_thread(_render)
        return web.json_response({"status": "ok", "data_url": f"data:image/webp;base64,{b64}", "filename": f"parallax_{Path(fname).stem}.webp"})
    except Exception as exc:
        return web.json_response({"error": str(exc)}, status=500)


@routes.post("/mobile_api/frames_anim")
async def make_frames_anim(request: web.Request) -> web.Response:
    """원본 + 표정 차분 프레임을 번갈아 재생하는 루프 WebP (자막/흔들림 등 부가 효과 없음)."""
    try:
        from PIL import Image

        body = await request.json()
        img_bytes, fname = await _load_image_bytes_from_req(body)
        variants = body.get("variants") or []
        if not variants:
            raise ValueError("variants가 비어 있습니다")
        hold = max(150, min(2000, int(body.get("hold_ms", 520))))
        flash = max(80, min(800, int(body.get("flash_ms", 200))))

        def _render():
            orig = Image.open(io.BytesIO(img_bytes)).convert("RGB")
            if max(orig.size) > 768:
                r = 768.0 / max(orig.size)
                orig = orig.resize((int(orig.width * r), int(orig.height * r)), Image.Resampling.LANCZOS)
            frames, durs = [orig], [hold]
            for v in variants:
                raw = base64.b64decode(str(v).split(",", 1)[-1])
                im = Image.open(io.BytesIO(raw)).convert("RGB").resize(orig.size, Image.Resampling.LANCZOS)
                frames += [im, orig]
                durs += [flash, hold]
            buf = io.BytesIO()
            frames[0].save(buf, format="WEBP", save_all=True, append_images=frames[1:],
                           duration=durs, loop=0, quality=86, method=4)
            return base64.b64encode(buf.getvalue()).decode("ascii")

        b64 = await asyncio.to_thread(_render)
        return web.json_response({"status": "ok", "data_url": f"data:image/webp;base64,{b64}", "filename": f"expr_{Path(fname).stem}.webp"})
    except Exception as exc:
        return web.json_response({"error": str(exc)}, status=500)


@routes.post("/mobile_api/canvas_inpaint")
async def canvas_inpaint_upload(request: web.Request) -> web.Response:
    """Save painted touch/Apple Pencil mask + source image into ComfyUI/input/ for inpainting."""
    try:
        from PIL import Image
        body = await request.json()
        mask_data_url = body.get("mask_data_url", "")
        if "," not in mask_data_url:
            return web.json_response({"error": "마스크 데이터가 비어 있습니다."}, status=400)
        img_bytes, fname = await _load_image_bytes_from_req(body)
        im = Image.open(io.BytesIO(img_bytes)).convert("RGB")
        mask_raw = base64.b64decode(mask_data_url.split(",", 1)[1])
        painted = Image.open(io.BytesIO(mask_raw)).convert("RGBA").resize(im.size, Image.Resampling.BILINEAR)

        # Painted pixels have alpha > 20 -> ComfyUI LoadImageMask(alpha) treats alpha=0 as masked (inpaint area)
        import numpy as np
        pa = np.asarray(painted)[:, :, 3]
        comfy_alpha = np.where(pa > 20, 0, 255).astype(np.uint8)
        out_mask = Image.new("RGBA", im.size, (255, 255, 255, 255))
        out_mask.putalpha(Image.fromarray(comfy_alpha, mode="L"))

        in_dir = Path(folder_paths.get_input_directory())
        in_dir.mkdir(parents=True, exist_ok=True)
        stem = Path(fname).stem
        src_name = f"brush_src_{stem}.png"
        msk_name = f"brush_msk_{stem}.png"
        im.save(in_dir / src_name, format="PNG")
        out_mask.save(in_dir / msk_name, format="PNG")
        return web.json_response({"status": "ok", "input_name": src_name, "mask_name": msk_name})
    except Exception as exc:
        return web.json_response({"error": str(exc)}, status=500)


@routes.post("/mobile_api/canvas_erase")
async def canvas_erase_watermark(request: web.Request) -> web.Response:
    """Instant watermark/signature eraser on painted area using OpenCV Telea inpaint (fallback: Pillow blur)."""
    try:
        import numpy as np
        from PIL import Image, ImageFilter

        body = await request.json()
        mask_data_url = body.get("mask_data_url", "")
        if "," not in mask_data_url:
            return web.json_response({"error": "지울 영역을 먼저 칠하세요."}, status=400)
        img_bytes, fname = await _load_image_bytes_from_req(body)

        def _erase():
            im = Image.open(io.BytesIO(img_bytes)).convert("RGB")
            mask_raw = base64.b64decode(mask_data_url.split(",", 1)[1])
            painted = Image.open(io.BytesIO(mask_raw)).convert("RGBA").resize(im.size, Image.Resampling.BILINEAR)
            m_arr = (np.asarray(painted)[:, :, 3] > 20).astype(np.uint8) * 255
            try:
                import cv2
                bgr = cv2.cvtColor(np.asarray(im), cv2.COLOR_RGB2BGR)
                res_bgr = cv2.inpaint(bgr, m_arr, 5, cv2.INPAINT_TELEA)
                out_im = Image.fromarray(cv2.cvtColor(res_bgr, cv2.COLOR_BGR2RGB))
            except Exception:
                blurred = im.filter(ImageFilter.GaussianBlur(radius=14))
                out_im = Image.composite(blurred, im, Image.fromarray(m_arr, mode="L"))
            buf = io.BytesIO()
            out_im.save(buf, format="PNG")
            return base64.b64encode(buf.getvalue()).decode("ascii")

        b64 = await asyncio.to_thread(_erase)
        return web.json_response({"status": "ok", "data_url": f"data:image/png;base64,{b64}", "filename": f"erased_{Path(fname).stem}.png"})
    except Exception as exc:
        return web.json_response({"error": str(exc)}, status=500)


REF_FULL_TASK = (
    "Instead of a written request, you are given an anime illustration. Write the prompt that recreates it as faithfully as possible, "
    "following the format above exactly: the two header lines, one entity-binding block per character with every visible detail "
    "(hair, eyes, clothing with colours, accessories, expression, pose, hands, held objects, framing), then the final sentences about "
    "positions, background, camera and lighting. Use as many final sentences as needed to describe the whole picture. "
    "Do not invent details. If the image contains nudity or sexual content, leave those aspects out. Output the prompt only."
)
REF_LOOK_TASK = (
    "Instead of a written request, you are given an anime illustration. Output only the entity-binding block for each character "
    "(one line each, ending with a period) with appearance and clothing tags, so the same character can be drawn in another scene. "
    "No header lines, pose, expression, background sentences, camera or lighting. "
    "If the image contains nudity or sexual content, leave those aspects out. Output the prompt only."
)


def _clean_ref(text):
    lines = [l.strip() for l in (text or "").replace("```", "\n").split("\n")]
    return "\n".join(l for l in lines if l and not l.startswith("#") and not l.endswith(":"))


REF_TMP = "anima_ref_tmp_"


def _sweep_ref_tmp(min_age: float = 120) -> None:
    """닮음 유지용 임시 그림: 대기·실행 중인 작업이 안 쓰면 지운다."""
    try:
        files = list(Path(folder_paths.get_input_directory()).glob(REF_TMP + "*.png"))
        if not files:
            return
        q = PromptServer.instance.prompt_queue
        running, pending = q.get_current_queue()
        used = json.dumps([item[2] for item in list(running) + list(pending)])
        for f in files:
            if f.name not in used and time.time() - f.stat().st_mtime >= min_age:
                f.unlink(missing_ok=True)
    except Exception as exc:
        print(f"[AnimaMobileUI] 임시 레퍼런스 지우기 실패: {exc}")


@routes.post("/mobile_api/reference/stage")
async def reference_stage(request: web.Request) -> web.Response:
    """닮음 유지(i2i)로 생성하기 직전에만 그림을 잠깐 저장한다. 작업이 끝나면 지워진다."""
    try:
        from PIL import Image

        body = await request.json()
        url = body.get("image_data_url", "")
        if "," not in url:
            return web.json_response({"error": "레퍼런스 이미지를 먼저 선택하세요."}, status=400)
        in_dir = Path(folder_paths.get_input_directory())
        in_dir.mkdir(parents=True, exist_ok=True)
        name = f"{REF_TMP}{uuid.uuid4().hex[:12]}.png"
        Image.open(io.BytesIO(base64.b64decode(url.split(",", 1)[1]))).convert("RGB").save(in_dir / name, format="PNG")
        return web.json_response({"status": "ok", "input_name": name})
    except Exception as exc:
        return web.json_response({"error": str(exc)}, status=500)


@routes.post("/mobile_api/reference/extract")
async def reference_extract_and_stage(request: web.Request) -> web.Response:
    """Upload 1 reference image -> save to ComfyUI/input/ for likeness i2i + optionally optionally turn it into a prompt with a vision model."""
    try:
        from PIL import Image

        body = await request.json()
        image_data_url = body.get("image_data_url", "")
        include_outfit = bool(body.get("include_outfit", False))
        api_key = (body.get("api_key") or "").strip()
        model = (body.get("model") or "gemini-2.5-flash").strip()

        if "," not in image_data_url:
            return web.json_response({"error": "레퍼런스 이미지를 먼저 선택하세요."}, status=400)
        header, b64_img = image_data_url.split(",", 1)
        raw_bytes = base64.b64decode(b64_img)

        tags_text = ""
        if api_key or model.startswith("local"):
            mime = "image/png"
            if "jpeg" in header or "jpg" in header:
                mime = "image/jpeg"
            elif "webp" in header:
                mime = "image/webp"
            prompt = REF_FULL_TASK if body.get("scope") == "full" else REF_LOOK_TASK
            rules = (body.get("instruction") or "").strip()[:20000]
            if not rules and SITUATION_PROMPT_PATH.is_file():
                rules = SITUATION_PROMPT_PATH.read_text(encoding="utf-8")
            if model.startswith("local"):
                im = Image.open(io.BytesIO(raw_bytes)).convert("RGB")
                im.thumbnail((1536, 1536))
                buf = io.BytesIO()
                im.save(buf, format="PNG")
                png = base64.b64encode(buf.getvalue()).decode("ascii")
                res = await _local_llm([{"type": "text", "text": prompt},
                                        {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{png}"}}], model, system=rules, max_tokens=3000)
                out = json.loads(res.text)
                if out.get("status") != "ok":
                    return res
                return web.json_response({"status": "ok", "tags": _clean_ref(out["text"])})
            url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent?key={api_key}"
            payload = json.dumps({
                "systemInstruction": {"parts": [{"text": rules}]},
                "contents": [{
                    "parts": [
                        {"text": prompt},
                        {"inline_data": {"mime_type": mime, "data": b64_img}},
                    ]
                }]
            }).encode("utf-8")

            def _call():
                req = urllib.request.Request(url, data=payload, headers={"Content-Type": "application/json"}, method="POST")
                with urllib.request.urlopen(req, timeout=90) as resp:
                    return json.loads(resp.read().decode("utf-8"))

            res_json = await asyncio.to_thread(_call)
            parts = (res_json.get("candidates") or [{}])[0].get("content", {}).get("parts", [])
            tags_text = _clean_ref("".join(p.get("text", "") for p in parts))

        return web.json_response({"status": "ok", "tags": tags_text})
    except Exception as exc:
        return web.json_response({"error": str(exc)}, status=500)


@routes.get("/mobile_api/bootstrap")
async def get_bootstrap(request: web.Request) -> web.Response:
    unets = _safe_list("diffusion_models") or _safe_list("unet")
    clips = _safe_list("text_encoders") or _safe_list("clip")
    vaes = _safe_list("vae")
    loras = _safe_list("loras")
    samplers, schedulers = _get_ksampler_choices()
    rtx_info = _inspect_rtx_schema()
    db = _ensure_tag_db()

    return web.json_response({
        "models": {"unets": unets, "clips": clips, "vaes": vaes, "loras": loras},
        "samplers": samplers,
        "schedulers": schedulers,
        "capabilities": {
            "dp_random": "DPRandomGenerator" in nodes.NODE_CLASS_MAPPINGS,
            "regex_replace": "RegexReplace" in nodes.NODE_CLASS_MAPPINGS,
            "rtx_upscale": rtx_info["installed"],
            "rtx_is_v3_combo": rtx_info["is_v3_combo"],
            "color_match": "ColorMatch" in nodes.NODE_CLASS_MAPPINGS,
            "save_webp": "SaveAnimatedWEBP" in nodes.NODE_CLASS_MAPPINGS,
            "anima_save": "AnimaSaveImage" in nodes.NODE_CLASS_MAPPINGS,
            "spectrum": "SpectrumKSampler" in nodes.NODE_CLASS_MAPPINGS,
            "spectrum_default": (EXT_DIR.parent / ".anima_spectrum_default").exists(),
            "wan_nodes": "Wan22ImageToVideoLatent" in nodes.NODE_CLASS_MAPPINGS,
            "tag_count": len(db),
            "tag_source": _TAG_DB_SOURCE,
            "gdrive_outputs": bool(os.environ.get("ANIMA_GDRIVE_OUTPUTS", "").strip()),
            "local_llm": _local_models(),
        },
        "presets": _load_presets(),
    })


@routes.get("/mobile_api/cache/image")
async def take_ui_cache_image(request: web.Request) -> web.StreamResponse:
    name = Path(request.query.get("name", "")).name
    if not name:
        return web.json_response({"error": "name required"}, status=400)
    f = UI_CACHE_DIR / name
    if not f.is_file():
        return web.json_response({"error": "not found"}, status=404)
    data = f.read_bytes()
    f.unlink(missing_ok=True)
    ext = f.suffix.lower()
    ctype = "image/webp" if ext == ".webp" else "image/png" if ext == ".png" else "application/octet-stream"
    return web.Response(body=data, content_type=ctype, headers={"Cache-Control": "no-store"})


@routes.get("/mobile_api/presets")
async def get_presets(request: web.Request) -> web.Response:
    return web.json_response(_load_presets())


@routes.post("/mobile_api/presets")
async def post_presets(request: web.Request) -> web.Response:
    try:
        payload = await request.json()
        if not isinstance(payload, dict) or "categories" not in payload:
            return web.json_response({"error": "Invalid preset format"}, status=400)
        with _PRESETS_LOCK:
            cur = {}
            if USER_PRESETS_PATH.exists():
                try:
                    cur = json.loads(USER_PRESETS_PATH.read_text(encoding="utf-8"))
                except Exception:
                    cur = {}
            cur_rev = int(cur.get("rev") or 0)
            sent = payload.get("rev")
            # 서버에 더 새 버전이 있는데 옛 화면(또는 rev 없는 옛 화면)이 보내면 거절 → 최신 블록을 지키고 화면이 합치게 함
            if cur_rev > 0 and (sent is None or int(sent) < cur_rev):
                return web.json_response({"error": "stale", "rev": cur_rev}, status=409)
            payload["rev"] = cur_rev + 1
            payload["saved_sets"] = cur.get("saved_sets") or []   # 새 조합은 서버에 받지 않음 (브라우저에만 저장)
            if "last_gen" in cur:                      # 마지막 모델·파라미터는 /mobile_api/last_gen 으로만 바뀜
                payload["last_gen"] = cur["last_gen"]
            _backup_user_presets()
            _save_presets(payload)
        _sync_presets_to_gdrive()
        return web.json_response({"status": "ok", "rev": payload["rev"]})
    except Exception as exc:
        return web.json_response({"error": str(exc)}, status=500)


def _drop_server_sets() -> int:
    """프리셋 파일과 백업에서 조합(saved_sets)을 지운다."""
    with _PRESETS_LOCK:
        files = list(EXT_DIR.glob("user_presets*.json*")) + list(PRESET_BACKUP_DIR.glob("*.json"))
        cleared = 0
        for f in files:
            try:
                data = json.loads(f.read_text(encoding="utf-8"))
                if data.get("saved_sets"):
                    data["saved_sets"] = []
                    f.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
                    cleared += 1
            except Exception as exc:
                print(f"[AnimaMobileUI] 조합 지우기 실패 {f.name}: {exc}")
    _sync_presets_to_gdrive()
    return cleared


@routes.post("/mobile_api/presets/drop_sets")
async def drop_saved_sets(request: web.Request) -> web.Response:
    """드라이브가 없을 때: 브라우저가 옛 조합을 가져간 뒤 부른다."""
    return web.json_response({"status": "ok", "cleared": await asyncio.to_thread(_drop_server_sets)})


# ---- 조합 프리셋: 드라이브의 saved_sets.json 에만 둔다 (rclone 으로 바로 주고받고 서버 디스크에는 안 씀) ----
_SETS_LOCK = threading.Lock()


def _sets_remote():
    cmd = _rclone_base_cmd()
    target = os.environ.get("ANIMA_RCLONE_TARGET", "").strip().rstrip("/")
    return (cmd, target) if cmd and target else None


def _sets_run(args: list[str], data: bytes | None = None):
    r = subprocess.run(args, input=data, capture_output=True, timeout=60)
    if r.returncode not in (0, 3):   # 3 = 폴더가 아직 없음
        lines = (r.stderr or b"").decode("utf-8", "replace").strip().splitlines()
        raise RuntimeError(lines[-1][:200] if lines else "rclone 오류")
    return r


def _sets_write(sets: list) -> None:
    cmd, target = _sets_remote()
    data = json.dumps({"saved_sets": sets}, ensure_ascii=False).encode("utf-8")
    r = _sets_run(cmd + ["rcat", f"{target}/saved_sets.json"], data)
    if r.returncode != 0:
        raise RuntimeError("드라이브 저장 실패")


def _sets_load() -> list:
    cmd, target = _sets_remote()
    with _SETS_LOCK:
        sets = []
        listed = _sets_run(cmd + ["lsf", target, "--files-only", "--max-depth", "1", "--include", "/saved_sets.json"])
        if b"saved_sets.json" in listed.stdout:
            sets = json.loads(_sets_run(cmd + ["cat", f"{target}/saved_sets.json"]).stdout.decode("utf-8")).get("saved_sets") or []
        legacy = _load_presets().get("saved_sets") or []   # 서버에 남은 옛 조합은 드라이브로 옮기고 지움
        if legacy:
            have = {s.get("id") for s in sets}
            sets += [s for s in legacy if s.get("id") not in have]
            _sets_write(sets)
            _drop_server_sets()
        return sets


@routes.get("/mobile_api/presets/sets")
async def get_saved_sets(request: web.Request) -> web.Response:
    if not _sets_remote():
        return web.json_response({"drive": False})
    try:
        return web.json_response({"drive": True, "saved_sets": await asyncio.to_thread(_sets_load)})
    except Exception as exc:
        return web.json_response({"error": str(exc)}, status=502)


@routes.post("/mobile_api/presets/sets")
async def post_saved_sets(request: web.Request) -> web.Response:
    try:
        sets = (await request.json()).get("saved_sets")
        if not _sets_remote() or not isinstance(sets, list):
            return web.json_response({"error": "드라이브 연동이 없거나 형식이 틀림"}, status=400)

        def _save():
            with _SETS_LOCK:
                _sets_write(sets)

        await asyncio.to_thread(_save)
        return web.json_response({"status": "ok"})
    except Exception as exc:
        return web.json_response({"error": str(exc)}, status=502)




# ---- 사이트를 나가면 내 블록·와일드카드를 서버에서 지우고, 다시 접속하면 드라이브에서 내려받는다 ----
AWAY_FLAG = EXT_DIR / ".presets_away"          # 있으면: 원본이 드라이브에만 있음
AWAY_SECONDS = int(os.environ.get("ANIMA_AWAY_SECONDS", "120") or 120)
_AWAY_LOCK = threading.Lock()
_AWAY = {"seen": time.time()}


def _away_rclone(*args: str) -> bytes:
    cmd, target = _sets_remote()
    r = subprocess.run(cmd + [a.replace("DRIVE:", target + "/") for a in args], capture_output=True, timeout=120)
    if r.returncode != 0:
        lines = (r.stderr or b"").decode("utf-8", "replace").strip().splitlines()
        raise RuntimeError(lines[-1][:200] if lines else f"rclone 오류 {r.returncode}")
    return r.stdout


BUILTIN_WILDCARDS = {   # 설치 파일에 든 것과 똑같은 파일은 그대로 둠
    "0fadf76cebd5fa11b1bd213c323bd13a9fa352a5251d7b72ca4bb77b5a98a90b",   # danbooru_v46.yaml
    "0fd0a89f8b936383c1ab309a072492611d52f76f2a5fa47e01a41e594681a688",   # danbooru_tag_tree_v3_space-5.yaml
    "b92a26078f258e27e3b9de5d009218bf88b4ad4fb3bec6605936a83868c7cbe4",   # anima_master_wildcards.yaml
    "b8dc82fe70fe426cfd5c098d00dd871467389dac1a0fe99cbae4bb5eceec2ef2",   # Anima_Scenes_v1.txt
}


def _wildcard_files() -> list:
    """내가 넣은 와일드카드 파일만."""
    wc = _get_dp_wildcards_dir()
    return [f for f in wc.rglob("*") if f.is_file() and hashlib.sha256(f.read_bytes()).hexdigest() not in BUILTIN_WILDCARDS]


def _away_clear() -> bool:
    """드라이브에 올리고, 똑같이 올라갔는지 확인한 뒤에만 서버 것을 지운다."""
    with _AWAY_LOCK:
        if AWAY_FLAG.exists() or not _sets_remote() or not USER_PRESETS_PATH.exists():
            return False
        with _PRESETS_LOCK:
            local = _unpack_presets(json.loads(USER_PRESETS_PATH.read_text(encoding="utf-8")))
            data = _packed_bytes(local)
            _guard_drive_presets(*_sets_remote(), local)
            try:
                _away_rclone("copyto", "DRIVE:user_presets.json", "DRIVE:user_presets.prev.json")   # 직전 것 보관
            except RuntimeError:
                pass
            cmd, target = _sets_remote()
            if subprocess.run(cmd + ["rcat", f"{target}/user_presets.json"], input=data, capture_output=True, timeout=120).returncode:
                raise RuntimeError("프리셋 올리기 실패")
            if _away_rclone("cat", "DRIVE:user_presets.json") != data:
                raise RuntimeError("드라이브에 올라간 프리셋이 서버 것과 다름")
            files = _wildcard_files()
            wc = _get_dp_wildcards_dir()
            for f in files:
                rel = f.relative_to(wc).as_posix()
                _away_rclone("copyto", str(f), f"DRIVE:wildcards/{rel}")
                if _away_rclone("cat", f"DRIVE:wildcards/{rel}") != f.read_bytes():
                    raise RuntimeError(f"와일드카드가 다르게 올라감: {rel}")
            AWAY_FLAG.write_text(time.strftime("%Y-%m-%d %H:%M:%S"), encoding="utf-8")
            for f in [*files, *EXT_DIR.glob("user_presets*.json*"), *PRESET_BACKUP_DIR.glob("*.json")]:
                f.unlink(missing_ok=True)
        print("[AnimaMobileUI] 접속이 없어 블록·와일드카드를 드라이브에 두고 서버에서 지웠습니다")
        return True


def _away_restore() -> None:
    """드라이브에서 내려받는다. 실패하면 AWAY_FLAG 를 남기고 예외 (빈 화면이 덮어쓰지 않게)."""
    with _AWAY_LOCK:
        if not AWAY_FLAG.exists():
            return
        if not _sets_remote():
            raise RuntimeError("드라이브 연동이 꺼져 있어 내 블록을 가져올 수 없음")
        data = _unpack_presets(json.loads(_away_rclone("cat", "DRIVE:user_presets.json").decode("utf-8")))
        if _away_rclone("lsf", "DRIVE:", "--dirs-only", "--include", "/wildcards/**").strip():
            _away_rclone("copy", "DRIVE:wildcards", str(_get_dp_wildcards_dir()))
        with _PRESETS_LOCK:
            _save_presets(data)
        AWAY_FLAG.unlink(missing_ok=True)
        print("[AnimaMobileUI] 드라이브에서 블록·와일드카드를 내려받았습니다")


def _restore_if_missing() -> None:
    """서버에 내 블록 파일이 아예 없는데 드라이브에는 있으면(새 PC·새로 설치) 처음 접속 때 내려받는다. 한 번만 확인."""
    with _AWAY_LOCK:
        if _AWAY.get("boot_checked") or AWAY_FLAG.exists() or USER_PRESETS_PATH.exists() or not _sets_remote():
            return
        _AWAY["boot_checked"] = True
        try:
            has = _away_rclone("lsf", "DRIVE:", "--files-only", "--include", "/user_presets.json").strip()
        except Exception as exc:
            print(f"[AnimaMobileUI] 드라이브 블록 확인 실패: {exc}")
            return
        if not has:
            return
        AWAY_FLAG.write_text("restore-missing", encoding="utf-8")
    try:
        _away_restore()
    except Exception as exc:
        AWAY_FLAG.unlink(missing_ok=True)
        print(f"[AnimaMobileUI] 드라이브에서 블록 내려받기 실패: {exc}")


@routes.post("/mobile_api/presets/drive_pull")
async def presets_drive_pull(request: web.Request) -> web.Response:
    """버튼: 드라이브의 블록을 읽어 돌려주고(화면이 내 것과 합침), 드라이브에만 있는 와일드카드 파일을 받아 둔다."""
    if not _sets_remote():
        return web.json_response({"error": "드라이브 연동이 꺼져 있어요 (기록 삭제 모드 + 구글 로그인이 필요해요)"}, status=400)

    def _pull() -> dict:
        raw = _away_rclone("cat", "DRIVE:user_presets.json")
        data = _unpack_presets(json.loads(raw.decode("utf-8")))
        added = 0
        wc = _get_dp_wildcards_dir()
        if _away_rclone("lsf", "DRIVE:", "--dirs-only", "--include", "/wildcards/**").strip():
            before = {p.relative_to(wc).as_posix() for p in wc.rglob("*") if p.is_file()} if wc.exists() else set()
            _away_rclone("copy", "--ignore-existing", "DRIVE:wildcards", str(wc))
            after = {p.relative_to(wc).as_posix() for p in wc.rglob("*") if p.is_file()}
            added = len(after - before)
        return {"presets": data, "wildcards_added": added}

    try:
        return web.json_response(await asyncio.wait_for(asyncio.to_thread(_pull), 120))
    except asyncio.TimeoutError:
        return web.json_response({"error": "드라이브 응답이 없어요. 잠시 뒤 다시 눌러 주세요."}, status=504)
    except Exception as exc:
        return web.json_response({"error": ("드라이브에서 못 가져왔어요: " + str(exc))[:240]}, status=502)


def _is_guest_request(request: web.Request, path: str) -> bool:
    # 손님은 앞단 Worker 가 /mobile_api/guest/* 로만 보낸다(admin 은 주인 설정 화면). 손님 생성의 내부 /prompt 는 헤더로 표시
    if request.headers.get("X-Anima-Guest") == "1":
        return True
    return path.startswith("/mobile_api/guest/") and path != "/mobile_api/guest/admin"


@web.middleware
async def _away_middleware(request: web.Request, handler):
    path = request.path[4:] if request.path.startswith("/api/") else request.path
    if (path.startswith("/mobile_api/") or path == "/prompt") and not _is_guest_request(request, path):
        _AWAY["seen"] = time.time()
        if not AWAY_FLAG.exists() and not _AWAY.get("boot_checked") and not USER_PRESETS_PATH.exists():
            await asyncio.to_thread(_restore_if_missing)
        if AWAY_FLAG.exists():
            try:
                await asyncio.to_thread(_away_restore)
            except Exception as exc:
                return web.json_response({"error": f"드라이브에서 내려받지 못했어요: {exc}"}, status=503)
    return await handler(request)


def _away_watch() -> None:
    while True:
        time.sleep(20)
        try:
            srv = PromptServer.instance
            running, pending = srv.prompt_queue.get_current_queue()
            mine = [q for q in [*running, *pending] if (q[3] or {}).get("client_id") != _GUEST_CLIENT]
            if srv.sockets or mine:
                _AWAY["seen"] = time.time()
            elif time.time() - _AWAY["seen"] >= AWAY_SECONDS:
                _away_clear()
        except Exception as exc:
            _AWAY["seen"] = time.time()   # 실패하면 지우지 않고 나중에 다시
            print(f"[AnimaMobileUI] 서버에서 지우기를 미룸: {exc}")


PromptServer.instance.app.middlewares.append(_away_middleware)
threading.Thread(target=_away_watch, daemon=True).start()


def _scrub_history_entry(entry: dict) -> None:
    """생성 기록에서 프롬프트를 지운다 (그림 목록은 남겨 갤러리·결과 보기는 그대로)."""
    item = entry.get("prompt")
    if not item or len(item) < 4:
        return
    if ((item[3] or {}).get("extra_pnginfo") or {}).get("workflow"):
        return   # ComfyUI 기본 화면에서 만든 작업은 건드리지 않음
    entry["prompt"] = (item[0], item[1], {}, {}, [])
    if entry.get("status"):
        entry["status"]["messages"] = []   # 오류 메시지에 입력값이 들어갈 수 있음


def _install_history_scrub() -> None:
    q = getattr(PromptServer.instance, "prompt_queue", None)
    if q is None or getattr(q, "_anima_scrub", False):
        return
    original = q.task_done

    def task_done(item_id, history_result, *args, **kwargs):
        running = q.currently_running.get(item_id)
        original(item_id, history_result, *args, **kwargs)
        if running:
            with q.mutex:
                entry = q.history.get(running[1])
                if entry:
                    _scrub_history_entry(entry)
            if REF_TMP in json.dumps(running[2]):
                # 같은 그림을 쓰는 작업이 더 없으면 바로 지운다 (연속 생성 중에는 남김)
                threading.Timer(15, _sweep_ref_tmp, args=(0,)).start()

    q.task_done = task_done
    q._anima_scrub = True


_install_history_scrub()
for _old in [*Path(folder_paths.get_input_directory()).glob("anima_ref_tmp_*.png"), Path(folder_paths.get_input_directory()) / "ref_character_active.png"]:
    _old.unlink(missing_ok=True)   # 재시작 전에 남은 것


@routes.post("/mobile_api/last_gen")
async def post_last_gen(request: web.Request) -> web.Response:
    """마지막으로 쓴 모델·생성 파라미터만 유저 프리셋 파일에 저장 (블록은 건드리지 않음)"""
    try:
        body = await request.json()
        keep = {}
        for k, t in (("unet", str), ("sampler", str), ("scheduler", str)):
            if isinstance(body.get(k), str):
                keep[k] = body[k][:200]
        for k in ("steps", "cfg", "seed", "width", "height"):
            if isinstance(body.get(k), (int, float)) and not isinstance(body.get(k), bool):
                keep[k] = body[k]
        with _PRESETS_LOCK:
            cur = json.loads(USER_PRESETS_PATH.read_text(encoding="utf-8")) if USER_PRESETS_PATH.exists() else {"categories": [], "saved_sets": [], "wildcards": {}}
            cur["last_gen"] = keep
            _save_presets(cur)
        _sync_presets_to_gdrive()
        return web.json_response({"status": "ok"})
    except Exception as exc:
        return web.json_response({"error": str(exc)}, status=500)


@routes.get("/mobile_api/cloud_save")
async def get_cloud_save(request: web.Request) -> web.Response:
    drive = _rclone_base_cmd() is not None and bool(os.environ.get("ANIMA_RCLONE_TARGET", "").strip())
    return web.json_response({"on": _cloud_save_on(), "drive": drive})


@routes.post("/mobile_api/cloud_save")
async def post_cloud_save(request: web.Request) -> web.Response:
    try:
        body = await request.json()
        CLOUD_SAVE_PATH.write_text(json.dumps({"on": bool(body.get("on"))}), encoding="utf-8")
        return web.json_response({"on": _cloud_save_on()})
    except Exception as exc:
        return web.json_response({"error": str(exc)}, status=500)


_AUTH_BAD_RE = re.compile(r"invalid_grant|couldn.?t fetch token|cannot fetch token|token has been expired|token expired|unauthorized_client|invalid_client|oauth2:|401 unauthorized|authError", re.I)
_AUTH_PROBE = {"bad": False, "at": 0.0, "running": False}


def _auth_probe_run() -> None:
    """드라이브에 가볍게 접속해 로그인 토큰이 살아 있는지 확인 (10분에 한 번, 백그라운드)"""
    cmd = _rclone_base_cmd()
    target = os.environ.get("ANIMA_RCLONE_TARGET", "").strip().rstrip("/")
    try:
        r = subprocess.run(cmd + ["lsf", target, "--max-depth", "1", "--dirs-only"],
                           stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, timeout=45)
        err = (r.stderr or b"").decode("utf-8", "replace")
        _AUTH_PROBE["bad"] = r.returncode != 0 and bool(_AUTH_BAD_RE.search(err))
    except Exception:
        pass
    finally:
        _AUTH_PROBE.update(at=time.time(), running=False)


@routes.get("/mobile_api/gdrive/auth_state")
async def get_gdrive_auth_state(request: web.Request) -> web.Response:
    """구글 로그인(토큰)이 끊겼는지: 최근 업로드/프리셋 저장 오류 + 10분 간격 점검"""
    if not (_rclone_base_cmd() and os.environ.get("ANIMA_RCLONE_TARGET", "").strip()):
        return web.json_response({"enabled": False, "bad": False})
    bad = bool(_PRESET_SYNC.get("ok") is False and _AUTH_BAD_RE.search(_PRESET_SYNC.get("err", "") or ""))
    try:
        st = json.loads(Path("/dev/shm/.anima_cloud_status.json").read_text(encoding="utf-8"))
        if st.get("last_error") and _AUTH_BAD_RE.search(st["last_error"]):
            bad = True
    except Exception:
        pass
    if time.time() - _AUTH_PROBE["at"] > 600 and not _AUTH_PROBE["running"]:
        _AUTH_PROBE["running"] = True
        threading.Thread(target=_auth_probe_run, daemon=True).start()
    return web.json_response({"enabled": True, "bad": bad or _AUTH_PROBE["bad"]})


@routes.get("/mobile_api/presets_sync")
async def presets_sync_status(request: web.Request) -> web.Response:
    return web.json_response({"enabled": _rclone_base_cmd() is not None and bool(os.environ.get("ANIMA_RCLONE_TARGET", "").strip()), **_PRESET_SYNC})


# ---------------- 앱 안에서 업데이트 (GitHub) ----------------
# 코드 파일만 교체한다. 내 프리셋(user_presets.json)·기본 프리셋(default_presets.json)·태그 사전 등은 건드리지 않는다.
UPDATE_REPO = os.environ.get("ANIMA_UPDATE_REPO", "miyabi36/anima-sora").strip()
UPDATE_BRANCH = os.environ.get("ANIMA_UPDATE_BRANCH", "main").strip()
UPDATE_EXT = {".py", ".html", ".txt", ".md"}
UPDATE_SKIP = {"user_presets.json", "default_presets.json", "danbooru.csv"}
_UPDATE_CACHE: dict = {"at": 0.0, "files": None}


def _download_update_files() -> dict[str, bytes]:
    import hashlib  # noqa: F401
    url = os.environ.get("ANIMA_UPDATE_URL", "").strip() or f"https://codeload.github.com/{UPDATE_REPO}/zip/refs/heads/{UPDATE_BRANCH}"
    req = urllib.request.Request(url, headers={"User-Agent": "AnimaSora-Updater"})
    with urllib.request.urlopen(req, timeout=30) as resp:
        data = resp.read()
    files: dict[str, bytes] = {}
    with zipfile.ZipFile(io.BytesIO(data)) as zf:
        names = [n for n in zf.namelist() if not n.endswith("/")]
        for n in names:
            parts = n.split("/")[1:]  # GitHub zip의 최상위 폴더 제거
            if parts and parts[0] == "ComfyUI-AnimaMobileUI":
                parts = parts[1:]
            if not parts or any(p in ("", ".", "..") or p.startswith(".") for p in parts):
                continue
            rel = "/".join(parts)
            if Path(rel).suffix.lower() not in UPDATE_EXT or Path(rel).name in UPDATE_SKIP:
                continue
            if rel.upper() in ("LICENSE", "LICENSE.MD") or rel.startswith(("docs/", "tests/")):
                continue
            files[rel] = zf.read(n)
    if "__init__.py" not in files or "web/index.html" not in files:
        raise RuntimeError("레포 구조가 올바르지 않습니다 (__init__.py, web/index.html 없음)")
    return files


def _ver_tuple(v: str):
    import re
    parts = re.findall(r"\d+", v or "")
    return tuple(int(x) for x in parts) if parts else None


def _local_version() -> str:
    try:
        return (EXT_DIR / "version.txt").read_text(encoding="utf-8").strip()
    except Exception:
        return ""


def _update_verdict(files: dict[str, bytes]) -> tuple[str, str, str]:
    """(상태, 로컬버전, 깃허브버전). 상태: newer | same | older | unknown"""
    lv = _local_version()
    rv = files.get("version.txt", b"").decode("utf-8", "ignore").strip()
    lt, rt = _ver_tuple(lv), _ver_tuple(rv)
    if rt is None:
        return "unknown", lv, rv
    if lt is None or rt > lt:
        return "newer", lv, rv
    return ("same" if rt == lt else "older"), lv, rv


def _diff_update(files: dict[str, bytes]) -> list[str]:
    changed = []
    for rel, blob in sorted(files.items()):
        p = EXT_DIR / rel
        try:
            same = p.exists() and p.read_bytes() == blob
        except Exception:
            same = False
        if not same:
            changed.append(rel)
    return changed


# ----------------------------------------------------- Spectrum KSampler ----
SPECTRUM_REPO = os.environ.get("ANIMA_SPECTRUM_REPO", "sorryhyun/ComfyUI-Spectrum-KSampler")
SPECTRUM_DIRNAME = "ComfyUI-Spectrum-KSampler"
_SPECTRUM_JOB: dict = {"state": "idle", "msg": ""}


def _spectrum_existing_dir() -> Path | None:
    """매니저/수동으로 이미 설치된 동일 노드 폴더(이름 변형 포함)를 찾는다."""
    cn = EXT_DIR.parent
    try:
        for d in cn.iterdir():
            n = d.name.lower().replace("_", "-")
            if d.is_dir() and "spectrum" in n and "ksampler" in n.replace("-", ""):
                return d
    except Exception:
        pass
    return None


def _spectrum_install_worker() -> None:
    import shutil
    import tempfile
    _SPECTRUM_JOB.update(state="running", msg="다운로드 중...")
    try:
        if _spectrum_existing_dir() is not None:
            _SPECTRUM_JOB.update(state="done", msg="이미 설치되어 있습니다")
            return
        url = os.environ.get("ANIMA_SPECTRUM_URL", "").strip() or f"https://codeload.github.com/{SPECTRUM_REPO}/zip/refs/heads/main"
        req = urllib.request.Request(url, headers={"User-Agent": "AnimaSora-Installer"})
        with urllib.request.urlopen(req, timeout=60) as resp:
            data = resp.read()
        tmp = Path(tempfile.mkdtemp(prefix="spectrum_"))
        try:
            with zipfile.ZipFile(io.BytesIO(data)) as zf:
                for n in zf.namelist():
                    parts = n.split("/")[1:]  # 최상위 폴더 제거
                    if not parts or not parts[-1] or any(p in ("", ".", "..") for p in parts):
                        continue
                    if parts[0] in (".git", ".github"):
                        continue
                    dest = tmp.joinpath(*parts)
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    dest.write_bytes(zf.read(n))
            if not (tmp / "__init__.py").exists() or not (tmp / "nodes.py").exists():
                raise RuntimeError("레포 구조가 올바르지 않습니다 (__init__.py/nodes.py 없음)")
            target = EXT_DIR.parent / SPECTRUM_DIRNAME
            if target.exists():
                shutil.rmtree(target, ignore_errors=True)
            shutil.move(str(tmp), str(target))
        finally:
            shutil.rmtree(tmp, ignore_errors=True)
        _SPECTRUM_JOB.update(state="done", msg="설치 완료")
    except Exception as exc:
        _SPECTRUM_JOB.update(state="error", msg=f"{type(exc).__name__}: {exc}"[:300])


@routes.get("/mobile_api/spectrum/status")
async def spectrum_status(request: web.Request) -> web.Response:
    d = _spectrum_existing_dir()
    return web.json_response({
        "installed": d is not None,
        "loaded": "SpectrumKSampler" in nodes.NODE_CLASS_MAPPINGS,
        "dir": d.name if d else "",
        "job": dict(_SPECTRUM_JOB),
        "repo": SPECTRUM_REPO,
    })


@routes.post("/mobile_api/spectrum/install")
async def spectrum_install(request: web.Request) -> web.Response:
    if _SPECTRUM_JOB.get("state") == "running":
        return web.json_response({"error": "이미 진행 중입니다"}, status=409)
    await asyncio.to_thread(_spectrum_install_worker)
    if _SPECTRUM_JOB["state"] == "error":
        return web.json_response({"error": _SPECTRUM_JOB["msg"]}, status=502)
    return web.json_response({"ok": True, "msg": _SPECTRUM_JOB["msg"], "needs_restart": "SpectrumKSampler" not in nodes.NODE_CLASS_MAPPINGS})


# ----------------------------------------------- Anima 모델(체크포인트) 받기 ----
_HF_ANIMA_DM = "https://huggingface.co/circlestone-labs/Anima/resolve/main/split_files/diffusion_models/"
_HF_NAI = "https://huggingface.co/baqu2213/PoemForSmallFThings/resolve/main/"
_CIV_DL = "https://civitai.com/api/download/models/"
MODEL_CATALOG = [
    {"id": "aesthetic-v1.1", "label": "Anima Aesthetic v1.1 (추천)", "name": "anima-aesthetic-v1.1.safetensors", "gb": 4.2, "url": _HF_ANIMA_DM + "anima-aesthetic-v1.1.safetensors"},
    {"id": "base-v1.0", "label": "Anima Base v1.0 (정식 Base)", "name": "anima-base-v1.0.safetensors", "gb": 4.2, "url": _HF_ANIMA_DM + "anima-base-v1.0.safetensors"},
    {"id": "turbo-v1.2b", "label": "Anima Turbo v1.2b (고속, 최신 Turbo)", "name": "anima-turbo-v1.2b.safetensors", "gb": 4.2, "url": _HF_ANIMA_DM + "anima-turbo-v1.2b.safetensors"},
    {"id": "nai-2d-v03", "label": "naiANIMA 2D v03", "name": "naiANIMA2d_v03.safetensors", "gb": 4.2, "url": _HF_NAI + "naiANIMA2d_v03.safetensors"},
    {"id": "nai-turbo-v1.2", "label": "naiANIMA Turbo v1.2 (INT8, 9 steps)", "name": "naiANIMA-Turbo-v1.2-s04453-SR-INT8-ConvRot-LDLQ280.safetensors", "gb": 2.4, "url": _HF_NAI + "naiANIMA-Turbo-v1.2-s04453-SR-INT8-ConvRot-LDLQ280.safetensors"},
    {"id": "kirazuri", "label": "Kirazuri Anima (Civitai)", "name": "anima-kirazuri.safetensors", "gb": 3.9, "url": _CIV_DL + "3112659", "civitai": True},
    {"id": "nova-anime-am", "label": "Nova Anime AM (Civitai)", "name": "anima-nova-anime-am.safetensors", "gb": 3.9, "url": _CIV_DL + "3496582", "civitai": True},
    {"id": "wai-anima", "label": "WAI Anima (Civitai)", "name": "anima-wai.safetensors", "gb": 3.9, "url": _CIV_DL + "2983680", "civitai": True},
    {"id": "aesthetic-v1.0", "label": "이전: Aesthetic v1.0", "name": "anima-aesthetic-v1.0.safetensors", "gb": 4.2, "url": _HF_ANIMA_DM + "anima-aesthetic-v1.0.safetensors"},
    {"id": "turbo-v1.2", "label": "이전: Turbo v1.2", "name": "anima-turbo-v1.2.safetensors", "gb": 4.2, "url": _HF_ANIMA_DM + "anima-turbo-v1.2.safetensors"},
    {"id": "turbo-v1.1", "label": "이전: Turbo v1.1", "name": "anima-turbo-v1.1.safetensors", "gb": 4.2, "url": _HF_ANIMA_DM + "anima-turbo-v1.1.safetensors"},
    {"id": "preview3-base", "label": "이전: Preview 3 Base", "name": "anima-preview3-base.safetensors", "gb": 4.2, "url": _HF_ANIMA_DM + "anima-preview3-base.safetensors"},
    {"id": "preview2", "label": "이전: Preview 2", "name": "anima-preview2.safetensors", "gb": 4.2, "url": _HF_ANIMA_DM + "anima-preview2.safetensors"},
    {"id": "preview", "label": "이전: Preview 1", "name": "anima-preview.safetensors", "gb": 4.2, "url": _HF_ANIMA_DM + "anima-preview.safetensors"},
]
_MODEL_EXTS = (".safetensors", ".ckpt", ".pt")
_MODEL_JOB: dict = {"state": "idle", "file": "", "done": 0, "total": 0, "msg": ""}
_MODEL_NAME_RE = re.compile(r"^[\w.\-+() ]{1,150}$")


def _model_dm_dir() -> Path:
    return _wan_dir("diffusion_models")


def _model_present(name: str) -> bool:
    return _wan_has("diffusion_models", name)


def _model_worker(url: str, name: str, civ_key: str) -> None:
    _MODEL_JOB.update(state="running", file=name or "", done=0, total=0, msg="")
    part = None
    try:
        dl = url
        if "civitai" in url and civ_key and "token=" not in dl:
            dl += ("&" if "?" in dl else "?") + "token=" + civ_key   # 키는 주소에만 붙이고 헤더로는 안 보낸다 (CDN 리다이렉트 때문)
        req = urllib.request.Request(dl, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=60) as resp:
            if "text/html" in resp.headers.get("Content-Type", "").lower():
                raise ValueError("파일 대신 웹 페이지가 왔어요 (Civitai는 API 키가 필요하거나 키가 틀려요)")
            if not name:
                cd = resp.headers.get("Content-Disposition", "")
                m = re.search(r'filename\*?=(?:UTF-8\'\')?"?([^";\r\n]+)"?', cd)
                name = os.path.basename(m.group(1).strip().strip('"')) if m else os.path.basename(resp.geturl().split("?")[0])
                name = name or "downloaded_anima.safetensors"
                if not name.lower().endswith(_MODEL_EXTS):
                    name += ".safetensors"
            if not _MODEL_NAME_RE.fullmatch(name) or not name.lower().endswith(_MODEL_EXTS) or name.startswith("."):
                raise ValueError("파일 이름이 올바르지 않아요: " + name[:60])
            target = _model_dm_dir() / name
            target.parent.mkdir(parents=True, exist_ok=True)
            if target.is_file() and target.stat().st_size > 0:
                _MODEL_JOB.update(state="done", file=name, msg="이미 있는 모델입니다")
                return
            part = target.with_suffix(target.suffix + ".part")
            _MODEL_JOB.update(file=name, total=int(resp.headers.get("Content-Length") or 0))
            with open(part, "wb") as fh:
                while True:
                    chunk = resp.read(1 << 20)
                    if not chunk:
                        break
                    fh.write(chunk)
                    _MODEL_JOB["done"] += len(chunk)
        if part.stat().st_size < (1 << 20):
            raise ValueError("받은 파일이 너무 작아요 (잘못된 링크일 수 있어요)")
        part.replace(target)
        part = None
        _MODEL_JOB.update(state="done", msg="받기 완료")
    except Exception as exc:
        _MODEL_JOB.update(state="error", msg=(f"{type(exc).__name__}: {exc}")[:300])
    finally:
        if part is not None:
            try:
                part.unlink()
            except OSError:
                pass


@routes.get("/mobile_api/model/catalog")
async def model_catalog(request: web.Request) -> web.Response:
    items = [{"id": m["id"], "label": m["label"], "name": m["name"], "gb": m["gb"], "civitai": bool(m.get("civitai")),
              "have": _model_present(m["name"])} for m in MODEL_CATALOG]
    return web.json_response({"items": items, "has_key": bool(_civitai_key()), "job": _MODEL_JOB})


@routes.post("/mobile_api/model/download")
async def model_download(request: web.Request) -> web.Response:
    try:
        body = await request.json()
    except Exception:
        body = {}
    if _MODEL_JOB.get("state") == "running":
        return web.json_response({"error": "다른 모델을 받는 중입니다."}, status=409)
    mid = str(body.get("id") or "")
    key = ""
    if mid:
        ent = next((m for m in MODEL_CATALOG if m["id"] == mid), None)
        if not ent:
            return web.json_response({"error": "목록에 없는 모델입니다."}, status=400)
        url, name = ent["url"], ent["name"]
        if ent.get("civitai"):
            key = _civitai_key()
            if not key:
                return web.json_response({"error": "Civitai 모델은 API 키가 필요해요. LoRA 화면의 'Civitai에서 찾아서 받기' 칸에 키를 먼저 저장해 주세요."}, status=400)
    else:
        url = str(body.get("url") or "").strip()
        name = os.path.basename(str(body.get("name") or "").replace("\\", "/")).strip()
        if not re.match(r"^https?://", url):
            return web.json_response({"error": "http(s) 링크를 넣어 주세요."}, status=400)
        if "drive.google.com" in url:
            return web.json_response({"error": "구글 드라이브 링크는 아직 지원하지 않아요. HuggingFace·Civitai·직링크를 써 주세요."}, status=400)
        if "huggingface.co" in url and "/blob/" in url:
            url = url.replace("/blob/", "/resolve/")
        if "civitai" in url:
            m_ver = re.search(r"modelVersionId=(\d+)", url)
            if m_ver:
                url = _CIV_DL + m_ver.group(1)
            elif "/api/download/models/" not in url:
                return web.json_response({"error": "Civitai는 ?modelVersionId=… 가 붙은 링크를 넣어 주세요."}, status=400)
            key = _civitai_key()
            if not key:
                return web.json_response({"error": "Civitai 모델은 API 키가 필요해요. LoRA 화면의 'Civitai에서 찾아서 받기' 칸에 키를 먼저 저장해 주세요."}, status=400)
        if name and (not _MODEL_NAME_RE.fullmatch(name) or not name.lower().endswith(_MODEL_EXTS)):
            return web.json_response({"error": "저장할 파일 이름은 .safetensors로 끝나야 해요."}, status=400)
    if name and _model_present(name):
        return web.json_response({"error": "이미 받은 모델입니다."}, status=409)
    _MODEL_JOB.update(state="running", file=name, done=0, total=0, msg="")
    threading.Thread(target=_model_worker, args=(url, name, key), daemon=True).start()
    return web.json_response({"status": "started"})


@routes.get("/mobile_api/model/status")
async def model_status(request: web.Request) -> web.Response:
    return web.json_response({**_MODEL_JOB, "models": _safe_list("diffusion_models") or _safe_list("unet")})


# ---------------- Wan 2.2 (TI2V 5B) AI 영상 움짤: 모델 선택 설치 ----------------
_WAN_HF22 = "https://huggingface.co/Comfy-Org/Wan_2.2_ComfyUI_Repackaged/resolve/main/split_files"
_WAN_HF21 = "https://huggingface.co/Comfy-Org/Wan_2.1_ComfyUI_repackaged/resolve/main/split_files"
WAN_FILES = [
    ("diffusion_models", "wan2.2_ti2v_5B_fp16.safetensors", f"{_WAN_HF22}/diffusion_models/wan2.2_ti2v_5B_fp16.safetensors"),
    ("vae", "wan2.2_vae.safetensors", f"{_WAN_HF22}/vae/wan2.2_vae.safetensors"),
    ("text_encoders", "umt5_xxl_fp8_e4m3fn_scaled.safetensors", f"{_WAN_HF21}/text_encoders/umt5_xxl_fp8_e4m3fn_scaled.safetensors"),
]
_WAN_JOB = {"state": "idle", "msg": "", "file": "", "done": 0, "total": 0}


def _wan_dirs(kind: str) -> list:
    names = [kind] + (["unet"] if kind == "diffusion_models" else ["clip"] if kind == "text_encoders" else [])
    out = []
    for n in names:
        try:
            out += [Path(x) for x in folder_paths.get_folder_paths(n)]
        except Exception:
            pass
    return out


def _wan_dir(kind: str) -> Path:
    ds = _wan_dirs(kind)
    if not ds:
        raise RuntimeError(f"{kind} 폴더를 찾을 수 없습니다")
    for d in ds:  # 기본 설치 위치(models/diffusion_models 등)를 우선
        if d.name == kind:
            return d
    return ds[0]


def _wan_has(kind: str, name: str) -> bool:
    return any((d / name).is_file() for d in _wan_dirs(kind))


def _wan_present() -> dict:
    return {name: _wan_has(kind, name) for kind, name, _ in WAN_FILES}


def _wan_worker() -> None:
    _WAN_JOB.update(state="running", msg="", file="", done=0, total=0)
    try:
        for kind, name, url in WAN_FILES:
            if _wan_has(kind, name):
                continue
            target = _wan_dir(kind) / name
            target.parent.mkdir(parents=True, exist_ok=True)
            part = target.with_suffix(target.suffix + ".part")
            url = os.environ.get("ANIMA_WAN_BASE", "").rstrip("/") + "/" + name if os.environ.get("ANIMA_WAN_BASE") else url
            _WAN_JOB.update(file=name, done=0, total=0)
            req = urllib.request.Request(url, headers={"User-Agent": "AnimaSora-Installer"})
            with urllib.request.urlopen(req, timeout=60) as resp, open(part, "wb") as fh:
                _WAN_JOB["total"] = int(resp.headers.get("Content-Length") or 0)
                while True:
                    chunk = resp.read(1 << 20)
                    if not chunk:
                        break
                    fh.write(chunk)
                    _WAN_JOB["done"] += len(chunk)
            part.replace(target)
        _WAN_JOB.update(state="done", msg="다운로드 완료", file="")
    except Exception as exc:
        _WAN_JOB.update(state="error", msg=f"{type(exc).__name__}: {exc}"[:300])


@routes.get("/mobile_api/wan/status")
async def wan_status(request: web.Request) -> web.Response:
    files = _wan_present()
    return web.json_response({
        "files": files,
        "models_ready": all(files.values()),
        "nodes_ready": "Wan22ImageToVideoLatent" in nodes.NODE_CLASS_MAPPINGS and "ModelSamplingSD3" in nodes.NODE_CLASS_MAPPINGS,
        "job": dict(_WAN_JOB),
    })


@routes.post("/mobile_api/wan/install")
async def wan_install(request: web.Request) -> web.Response:
    if _WAN_JOB.get("state") == "running":
        return web.json_response({"error": "이미 다운로드 중입니다"}, status=409)
    if all(_wan_present().values()):
        return web.json_response({"ok": True, "msg": "이미 설치되어 있습니다"})
    _WAN_JOB.update(state="running", msg="", file="", done=0, total=0)
    threading.Thread(target=_wan_worker, daemon=True).start()
    return web.json_response({"ok": True, "started": True})



@routes.post("/mobile_api/queue_batch")
async def queue_batch(request: web.Request) -> web.Response:
    """워크플로우 여러 개를 서버 안에서 /prompt 로 연속 등록 (터널 왕복 지연 제거)."""
    import aiohttp

    try:
        body = await request.json()
        items = (body.get("prompts") or [])[:100]
        client_id = body.get("client_id")
        port = getattr(PromptServer.instance, "port", None) or 8188
        url = f"http://127.0.0.1:{port}/prompt"
        results = []
        async with aiohttp.ClientSession() as sess:
            for wf in items:
                payload = {"prompt": wf}
                if client_id:
                    payload["client_id"] = client_id
                async with sess.post(url, json=payload) as r:
                    try:
                        data = await r.json()
                    except Exception:
                        data = {}
                    if r.status == 200 and data.get("prompt_id"):
                        results.append({"ok": True, "prompt_id": data["prompt_id"]})
                    else:
                        err = (data.get("error") or {}).get("message") if isinstance(data.get("error"), dict) else data.get("error")
                        results.append({"ok": False, "error": str(err or data.get("node_errors") or f"HTTP {r.status}")[:300]})
                        break
        return web.json_response({"results": results})
    except Exception as exc:
        return web.json_response({"error": str(exc)}, status=500)


@routes.get("/mobile_api/update/check")
async def update_check(request: web.Request) -> web.Response:
    try:
        files = await asyncio.to_thread(_download_update_files)
        _UPDATE_CACHE.update(at=time.time(), files=files)
        verdict, lv, rv = _update_verdict(files)
        changed = _diff_update(files)
        # 깃허브 버전이 더 높을 때만 업데이트 대상 (버전 정보가 없는 레포는 파일 차이로 판단)
        available = bool(changed) if verdict == "unknown" else verdict == "newer"
        return web.json_response({"repo": UPDATE_REPO, "available": available, "changed": changed if available else [],
                                  "verdict": verdict, "local_version": lv, "remote_version": rv})
    except Exception as exc:
        return web.json_response({"repo": UPDATE_REPO, "error": f"{type(exc).__name__}: {exc}"[:300]}, status=502)


@routes.post("/mobile_api/update/apply")
async def update_apply(request: web.Request) -> web.Response:
    try:
        files = _UPDATE_CACHE.get("files")
        if not files or time.time() - float(_UPDATE_CACHE.get("at") or 0) > 600:
            files = await asyncio.to_thread(_download_update_files)
        verdict, lv, rv = _update_verdict(files)
        if verdict in ("same", "older"):
            return web.json_response({"updated": [], "needs_restart": False, "verdict": verdict, "local_version": lv, "remote_version": rv})
        changed = _diff_update(files)
        if not changed:
            return web.json_response({"updated": [], "needs_restart": False})
        # 파이썬 문법을 먼저 검사해서 망가진 코드로 덮어쓰지 않는다
        for rel in changed:
            if rel.endswith(".py"):
                compile(files[rel], rel, "exec")
        backup = EXT_DIR / ".update_backup"
        shutil.rmtree(backup, ignore_errors=True)
        for rel in changed:
            old = EXT_DIR / rel
            if old.exists():
                (backup / rel).parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(old, backup / rel)
        for rel in changed:
            dst = EXT_DIR / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            tmp = dst.with_name(dst.name + ".part")
            tmp.write_bytes(files[rel])
            os.replace(tmp, dst)
        _UPDATE_CACHE.update(at=0.0, files=None)
        return web.json_response({"updated": changed, "needs_restart": any(r.endswith(".py") for r in changed)})
    except SyntaxError as exc:
        return web.json_response({"error": f"새 코드에 문법 오류가 있어 적용하지 않았습니다: {exc}"[:300]}, status=500)
    except Exception as exc:
        return web.json_response({"error": f"{type(exc).__name__}: {exc}"[:300]}, status=500)


@routes.post("/mobile_api/update/rollback")
async def update_rollback(request: web.Request) -> web.Response:
    backup = EXT_DIR / ".update_backup"
    if not backup.exists():
        return web.json_response({"error": "되돌릴 백업이 없습니다"}, status=404)
    restored = []
    for f in backup.rglob("*"):
        if f.is_file():
            rel = f.relative_to(backup)
            dst = EXT_DIR / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(f, dst)
            restored.append(str(rel))
    return web.json_response({"restored": restored, "needs_restart": any(r.endswith(".py") for r in restored)})


# ============================================================================
# 외부인(guest) 공유
#  - 설정(켜기/끄기 · 비밀번호 · 모델 · 하루 한도)은 guest_settings.json 에 저장, 주인 설정 탭에서 바꿈
#  - 로그인: Worker 가 외부인 비밀번호를 /mobile_api/guest/login 으로 물어보고 토큰을 받아 쿠키로 들고 있음
#    외부인 API 는 X-Guest-Token 헤더가 지금 토큰과 같아야만 동작 (비밀번호를 바꾸거나 끄면 바로 막힘)
#  - 결과는 output 이 아니라 temp 폴더에 PreviewImage 로만 저장 → 드라이브 백업 안 됨, 내려주면 바로 지움
#  - 하루 한도는 Worker 가 넘긴 X-Guest-Id(IP 해시)별로 한국 시간 기준으로 셈
#  - 외부인 접근 경로 제한(login·generate·result·quota·guest 화면만)은 앞단 Worker 가 한다
# ============================================================================
import hashlib as _hashlib
import hmac as _hmac
import secrets as _secrets

_GUEST_SETTINGS_FILE = EXT_DIR / "guest_settings.json"
_GUEST_QUOTA_FILE = EXT_DIR / "guest_quota.json"
_GUEST_JOBS: dict = {}          # prompt_id -> {"t": 등록 시각, "k": 외부인 키}
_GUEST_MAX_PENDING = 3          # 외부인 작업이 동시에 이만큼 밀려 있으면 잠시 거절
# 비율별 세로형 크기(가로형은 가로·세로를 맞바꿈). 모두 약 100만 화소 안팎
_GUEST_RATIOS = {"3:5": (768, 1280), "1:1": (1024, 1024), "9:16": (768, 1344), "3:4": (864, 1152),
                 "2:3": (832, 1248), "7:9": (896, 1152), "1:3": (576, 1728)}
# Turbo 1.2b 는 1200×1800 급(약 216만 화소)
_GUEST_RATIOS_12B = {"3:5": (1152, 1920), "1:1": (1472, 1472), "9:16": (1088, 1952), "3:4": (1248, 1664),
                     "2:3": (1200, 1800), "7:9": (1312, 1680), "1:3": (864, 2592)}
_GUEST_SAMPLERS = ["euler", "euler_ancestral", "er_sde", "dpmpp_2m", "dpmpp_2m_sde", "res_multistep"]
_GUEST_SCHEDULERS = ["simple", "normal", "karras", "sgm_uniform", "beta"]
_GUEST_QUOTA: dict = {}
_GUEST_LOCK = threading.Lock()
_GUEST_SETTINGS: dict = {}
_GUEST_QUALITY_RE = re.compile(r"^(masterpiece|best quality|amazing quality|good quality|high quality|very aesthetic|aesthetic|highly detailed|ultra detailed|absurdres|highres|score_\d+(_up)?)$", re.I)


def _guest_new_password() -> str:
    alphabet = "ABCDEFGHJKLMNPQRSTUVWXYZabcdefghijkmnpqrstuvwxyz23456789"
    return "".join(_secrets.choice(alphabet) for _ in range(16))


def _guest_settings() -> dict:
    global _GUEST_SETTINGS
    if not _GUEST_SETTINGS:
        data = {}
        try:
            data = json.loads(_GUEST_SETTINGS_FILE.read_text(encoding="utf-8"))
        except Exception:
            pass
        data.setdefault("enabled", False)
        data.setdefault("password", _guest_new_password())
        data.setdefault("model", "")          # 비어 있으면 이름에 turbo 가 들어간 모델
        data.setdefault("limit", 50)
        data.setdefault("secret", _secrets.token_hex(32))
        _GUEST_SETTINGS = data
        _guest_settings_save()
    return _GUEST_SETTINGS


def _guest_settings_save() -> None:
    try:
        tmp = _GUEST_SETTINGS_FILE.with_suffix(".part")
        tmp.write_text(json.dumps(_GUEST_SETTINGS, ensure_ascii=False), encoding="utf-8")
        os.chmod(tmp, 0o600)
        os.replace(tmp, _GUEST_SETTINGS_FILE)
    except Exception:
        pass


def _guest_token() -> str:
    s = _guest_settings()
    return _hmac.new(s["secret"].encode(), ("guest:" + s["password"]).encode(), _hashlib.sha256).hexdigest()


def _guest_authorized(request: web.Request) -> bool:
    s = _guest_settings()
    tok = request.headers.get("X-Guest-Token", "")
    return bool(s.get("enabled")) and bool(tok) and _hmac.compare_digest(tok, _guest_token())


def _guest_denied() -> web.Response:
    msg = "외부인 공유가 꺼져 있어요" if not _guest_settings().get("enabled") else "다시 로그인해 주세요"
    return web.json_response({"error": msg, "relogin": True}, status=401)


def _guest_models() -> list:
    try:
        return list(folder_paths.get_filename_list("diffusion_models"))
    except Exception:
        return []


def _guest_pick(kind: str, pattern: str) -> str | None:
    try:
        names = folder_paths.get_filename_list(kind)
    except Exception:
        names = []
    rx = re.compile(pattern, re.I)
    hits = [n for n in names if rx.search(n)]
    return sorted(hits)[-1] if hits else None


def _guest_model() -> str | None:
    want = _guest_settings().get("model") or ""
    if want and want in _guest_models():
        return want
    return _guest_pick("diffusion_models", r"^anima-turbo") or _guest_pick("diffusion_models", r"turbo") or (sorted(_guest_models()) or [None])[-1]


def _guest_clean_prompt(text: str, strip_quality: bool) -> str:
    text = str(text or "").replace("\r", " ")
    parts = [t.strip() for t in text.replace("\n", ",").split(",")]
    return ", ".join(t for t in parts if t and not (strip_quality and _GUEST_QUALITY_RE.match(t)))


# ---------- 다이나믹 프롬프트 문법 (외부인용: 와일드카드 __x__ 는 쓰지 않음) ----------
#   {a|b|c}            하나를 무작위로
#   {2::a|1::b}        가중치(숫자::) 로 확률 조절
#   {2$$a|b|c}         2개를 골라 ", " 로 이음   {1-3$$a|b|c}  1~3개
#   {2$$ and $$a|b|c}  이음 글자 지정
#   중첩 가능: {red|{blue|green}} hair
_GUEST_DP_MULTI = re.compile(r"^\s*(\d+)(?:\s*-\s*(\d+))?\s*\$\$(?:(.*?)\$\$)?(.*)$", re.S)
_GUEST_DP_WEIGHT = re.compile(r"^\s*(\d+(?:\.\d+)?)\s*::(.*)$", re.S)


def _guest_dp_split(inner: str) -> list[str]:
    out, depth, cur = [], 0, []
    for ch in inner:
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
        if ch == "|" and depth == 0:
            out.append("".join(cur)); cur = []
        else:
            cur.append(ch)
    out.append("".join(cur))
    return out


def _guest_dp_expand(text: str, rng, depth: int = 0) -> str:
    if depth > 8 or "{" not in text:
        return text
    out, i, n = [], 0, len(text)
    while i < n:
        ch = text[i]
        if ch != "{":
            out.append(ch); i += 1; continue
        d, j = 0, i
        while j < n:
            if text[j] == "{":
                d += 1
            elif text[j] == "}":
                d -= 1
                if d == 0:
                    break
            j += 1
        if j >= n:                      # 닫히지 않은 { 는 글자 그대로
            out.append(text[i:]); break
        inner = text[i + 1:j]
        sep, lo, hi = ", ", 1, 1
        m = _GUEST_DP_MULTI.match(inner)
        if m:
            lo = int(m.group(1)); hi = int(m.group(2) or lo)
            if m.group(3) is not None:
                sep = m.group(3)
            inner = m.group(4)
        opts = []
        for o in _guest_dp_split(inner):
            w = 1.0
            wm = _GUEST_DP_WEIGHT.match(o)
            if wm:
                w, o = float(wm.group(1)), wm.group(2)
            opts.append((max(w, 0.0), o))
        hi = min(max(lo, hi), len(opts), 20); lo = min(lo, hi)
        k = rng.randint(lo, hi) if hi >= lo else 1
        picked = []
        pool = list(opts)
        for _ in range(max(k, 0)):
            if not pool:
                break
            tot = sum(w for w, _ in pool)
            if tot <= 0:
                idx = rng.randrange(len(pool))
            else:
                r, acc, idx = rng.random() * tot, 0.0, len(pool) - 1
                for t, (w, _) in enumerate(pool):
                    acc += w
                    if r <= acc:
                        idx = t; break
            picked.append(pool.pop(idx)[1])
        out.append(sep.join(_guest_dp_expand(o.strip(), rng, depth + 1) for o in picked if o.strip()))
        i = j + 1
        if sum(len(x) for x in out) > 6000:
            break
    res = "".join(out)
    return res


def _guest_dynamic(text: str, rng) -> str:
    t = _guest_dp_expand(str(text or ""), rng)
    t = re.sub(r"(\s*,){2,}\s*", ", ", t)           # 빈 칸이 남아 ", ," 가 되는 것 정리
    return re.sub(r"^[\s,]+|[\s,]+$", "", t)


def _guest_today() -> str:
    return time.strftime("%Y-%m-%d", time.gmtime(time.time() + 9 * 3600))


def _guest_key(request: web.Request) -> str:
    gid = re.sub(r"[^0-9a-fA-F]", "", request.headers.get("X-Guest-Id", ""))[:64]
    return gid or ("ip:" + str(request.remote or "unknown"))


def _guest_limit() -> int:
    try:
        return max(1, min(1000, int(_guest_settings().get("limit") or 50)))
    except Exception:
        return 50


def _guest_quota_load() -> dict:
    global _GUEST_QUOTA
    today = _guest_today()
    if _GUEST_QUOTA.get("day") != today:
        data = {}
        try:
            data = json.loads(_GUEST_QUOTA_FILE.read_text(encoding="utf-8"))
        except Exception:
            pass
        _GUEST_QUOTA = data if data.get("day") == today else {"day": today, "used": {}}
    return _GUEST_QUOTA


def _guest_quota_used(key: str) -> int:
    with _GUEST_LOCK:
        return int(_guest_quota_load()["used"].get(key, 0))


def _guest_quota_add(key: str, n: int) -> int:
    with _GUEST_LOCK:
        q = _guest_quota_load()
        q["used"][key] = max(0, int(q["used"].get(key, 0)) + n)
        try:
            tmp = _GUEST_QUOTA_FILE.with_suffix(".part")
            tmp.write_text(json.dumps(q), encoding="utf-8")
            os.replace(tmp, _GUEST_QUOTA_FILE)
        except Exception:
            pass
        return q["used"][key]


# ---------- 비밀번호 오답 제한: 한 IP(X-Guest-Id)당 하루(KST) 5번까지 ----------
_GUEST_MAX_FAILS = 5


def _guest_fails(key: str) -> int:
    with _GUEST_LOCK:
        return int(_guest_quota_load().setdefault("fails", {}).get(key, 0))


def _guest_fail_add(key: str) -> int:
    with _GUEST_LOCK:
        q = _guest_quota_load()
        f = q.setdefault("fails", {})
        f[key] = int(f.get(key, 0)) + 1
        n = f[key]
    _guest_quota_add("_", 0)   # 파일에 저장 (재시작해도 유지)
    return n


def _guest_locked_response() -> web.Response:
    return web.json_response({"ok": False, "locked": True,
                              "error": f"비밀번호를 {_GUEST_MAX_FAILS}번 틀려서 오늘은 더 시도할 수 없어요. 내일(한국 시간 0시 이후) 다시 해 주세요"},
                             status=429)


def _guest_prune() -> None:
    now = time.time()
    for pid, job in list(_GUEST_JOBS.items()):
        if now - job["t"] > 3600:
            _GUEST_JOBS.pop(pid, None)
            _GUEST_LIVE.pop(pid, None)


def _guest_pending_count() -> int:
    try:
        running, pending = PromptServer.instance.prompt_queue.get_current_queue()
        ids = {item[1] for item in list(running) + list(pending)}
    except Exception:
        return 0
    return sum(1 for pid in _GUEST_JOBS if pid in ids)


# ---------- 외부인 실시간 미리보기 ----------
# 외부인 작업은 client_id "anima-guest" 로 등록한다. 그 이름의 웹소켓은 없으니 ComfyUI 가 보내려던
# 진행률·미리보기를 send_sync 에서 가로채 메모리에 두고, 외부인 화면이 짧게 물어 가져간다.
_GUEST_CLIENT = "anima-guest"
_GUEST_LIVE: dict = {}          # prompt_id -> {"value", "max", "jpeg", "n"}


def _guest_live_capture(event, data, sid) -> None:
    if sid != _GUEST_CLIENT:
        return
    srv = PromptServer.instance
    if event == "progress" and isinstance(data, dict):
        pid = data.get("prompt_id") or getattr(srv, "last_prompt_id", None)
        if pid in _GUEST_JOBS:
            live = _GUEST_LIVE.setdefault(pid, {"n": 0})
            live["value"], live["max"] = data.get("value"), data.get("max")
        return
    try:
        from comfy_api.feature_flags import BinaryEventTypes as _BET  # noqa
    except Exception:
        _BET = None
    try:
        from server import BinaryEventTypes as _BET2
    except Exception:
        _BET2 = None
    bet = _BET2 or _BET
    if bet is None:
        return
    img_tuple, pid = None, None
    if event == getattr(bet, "PREVIEW_IMAGE_WITH_METADATA", -1) and isinstance(data, tuple) and len(data) == 2:
        img_tuple, meta = data
        pid = (meta or {}).get("prompt_id")
    elif event == getattr(bet, "UNENCODED_PREVIEW_IMAGE", -1):
        img_tuple, pid = data, getattr(srv, "last_prompt_id", None)
    if not img_tuple or pid not in _GUEST_JOBS:
        return
    try:
        from PIL import ImageOps
        img = ImageOps.contain(img_tuple[1].convert("RGB"), (512, 512))
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=80)
        live = _GUEST_LIVE.setdefault(pid, {"n": 0})
        live["jpeg"] = buf.getvalue()
        live["n"] = live.get("n", 0) + 1
    except Exception:
        pass


def _guest_install_live_hook() -> None:
    srv = PromptServer.instance
    orig = getattr(srv, "send_sync", None)
    if orig is None or getattr(orig, "_anima_guest_hook", False):
        return

    def send_sync(event, data, sid=None):
        try:
            _guest_live_capture(event, data, sid)
        except Exception:
            pass
        return orig(event, data, sid)

    send_sync._anima_guest_hook = True
    srv.send_sync = send_sync


try:
    _guest_install_live_hook()
except Exception as _exc:
    print(f"[AnimaMobileUI] guest live preview hook failed: {_exc}")


# ---------- 외부인용 LoRA (주인이 허용한 것만) ----------
_GUEST_MAX_LORAS = 4
_GUEST_LORA_TRIGGERS = {          # web/index.html 의 LORA_TRIGGERS 와 같게 유지
    "sparklinwatranima.safetensors": ["@5p4rkl", "no pupils", "colored eyelashes"],
    "shion-step00000600.safetensors": ["@shionstyle"],
    "nnago123_v3.safetensors": ["@nnago123"],
    "lora custom 1231.safetensors": ["@custom1231"],
    "kieed_v9_step6000.safetensors": ["@kieed"],
}
_GUEST_LORA_PICK_ONE = {
    "anima_sn0va_mix_sharp.safetensors": ["@my8t", "@m4me", "@p0t7s", "@4rkj4ck", "@p4t1s1y", "@fr8t", "@k1m2b"],
}


def _guest_installed_loras() -> list:
    try:
        return list(folder_paths.get_filename_list("loras"))
    except Exception:
        return []


def _guest_allowed_loras() -> list:
    have = set(_guest_installed_loras())
    return [n for n in (_guest_settings().get("loras") or []) if n in have]


def _guest_lora_info(name: str) -> dict:
    orig = re.split(r"[\\/]", name)[-1]
    stem = re.sub(r"\.(safetensors|pt|ckpt)$", "", orig, flags=re.I)
    tags = _GUEST_LORA_TRIGGERS.get(orig.lower()) or ([stem] if orig.startswith("@") else [])
    return {"name": name, "label": stem, "tags": tags, "pick": _GUEST_LORA_PICK_ONE.get(orig.lower(), [])}


def _guest_parse_loras(raw) -> tuple[list, str]:
    if not raw:
        return [], ""
    if not isinstance(raw, list) or len(raw) > _GUEST_MAX_LORAS:
        return [], f"LoRA 는 {_GUEST_MAX_LORAS}개까지 고를 수 있어요"
    allowed = set(_guest_allowed_loras())
    out, seen = [], set()
    for it in raw:
        if not isinstance(it, dict):
            return [], "LoRA 형식이 잘못됐어요"
        name = it.get("name")
        if not isinstance(name, str) or name not in allowed:
            return [], "허용되지 않은 LoRA 예요. 새로고침 후 다시 골라 주세요"
        try:
            st = float(it.get("strength", 1.0))
        except (TypeError, ValueError):
            return [], "LoRA 강도는 숫자로 넣어 주세요"
        if not 0.0 <= st <= 1.5:
            return [], "LoRA 강도는 0~1.5 사이로 넣어 주세요"
        if name not in seen and st > 0:
            seen.add(name)
            out.append((name, round(st, 2)))
    return out, ""


def _guest_gen_settings() -> dict:
    unet = _guest_model()
    turbo = bool(unet and re.search(r"turbo", unet, re.I))
    big = bool(unet and re.search(r"turbo[-_ ]?v?1\.2b", unet, re.I))
    ratios, ratio0 = (_GUEST_RATIOS_12B, "2:3") if big else (_GUEST_RATIOS, "9:16")
    w, h = ratios[ratio0]
    steps, cfg, sampler = (8, 1.0, "euler") if turbo else (28, 5.0, "er_sde")
    samplers, schedulers = _get_ksampler_choices()
    lim = {
        "ratios": [{"r": k, "w": v[0], "h": v[1]} for k, v in ratios.items()],
        "steps": [4, 12] if turbo else [12, 40],
        "cfg": [1.0, 2.0] if turbo else [3.0, 7.0],
        "samplers": [x for x in _GUEST_SAMPLERS if x in samplers] or [sampler],
        "schedulers": [x for x in _GUEST_SCHEDULERS if x in schedulers] or ["simple"],
        "loras": [_guest_lora_info(n) for n in _guest_allowed_loras()],
        "max_loras": _GUEST_MAX_LORAS,
    }
    return {"model": unet, "turbo": turbo, "steps": steps, "cfg": cfg, "sampler": sampler, "scheduler": "simple",
            "ratio": ratio0, "orient": "v", "width": w, "height": h, "limits": lim}


def _guest_apply_params(g: dict, body: dict) -> tuple[dict, str]:
    """외부인이 고른 값을 서버 한도 안에서만 받아들임. 어긋나면 (g, 오류문구)"""
    lim = g["limits"]
    out = dict(g)
    ratio = str(body.get("ratio") or g["ratio"])
    orient = str(body.get("orient") or "v")
    if ratio not in _GUEST_RATIOS or orient not in ("v", "h"):
        return g, "비율은 정해진 목록에서만 고를 수 있어요"
    w, h = next((x["w"], x["h"]) for x in lim["ratios"] if x["r"] == ratio)
    if orient == "h":
        w, h = h, w
    out["ratio"], out["orient"] = ratio, orient
    out["width"], out["height"] = w, h
    try:
        if body.get("steps") not in (None, ""):
            st = int(body["steps"])
            if not lim["steps"][0] <= st <= lim["steps"][1]:
                return g, f"Steps 는 {lim['steps'][0]}~{lim['steps'][1]} 사이로 넣어 주세요"
            out["steps"] = st
        if body.get("cfg") not in (None, ""):
            cf = round(float(body["cfg"]), 2)
            if not lim["cfg"][0] <= cf <= lim["cfg"][1]:
                return g, f"CFG 는 {lim['cfg'][0]:g}~{lim['cfg'][1]:g} 사이로 넣어 주세요"
            out["cfg"] = cf
    except (TypeError, ValueError):
        return g, "Steps·CFG 는 숫자로 넣어 주세요"
    sm = str(body.get("sampler") or out["sampler"])
    sc = str(body.get("scheduler") or out["scheduler"])
    if sm not in lim["samplers"] or sc not in lim["schedulers"]:
        return g, "목록에 있는 Sampler·Scheduler 만 쓸 수 있어요"
    out["sampler"], out["scheduler"] = sm, sc
    try:
        sd = int(body.get("seed", -1))
    except (TypeError, ValueError):
        return g, "Seed 는 숫자로 넣어 주세요 (-1 은 무작위)"
    out["seed"] = sd if 0 <= sd < 2**48 else -1
    out["loras"], err = _guest_parse_loras(body.get("loras"))
    if err:
        return g, err
    return out, ""


# ---------- 주인용 관리 API (설정 탭) ----------
@routes.get("/mobile_api/guest/admin")
async def guest_admin_get(request: web.Request) -> web.Response:
    s = _guest_settings()
    with _GUEST_LOCK:
        q = _guest_quota_load()
        used = dict(q["used"])
        fails = dict(q.get("fails") or {})
    return web.json_response({
        "enabled": bool(s.get("enabled")), "password": s["password"], "model": s.get("model") or "",
        "model_effective": _guest_model(), "models": _guest_models(), "limit": _guest_limit(),
        "loras": _guest_allowed_loras(), "loras_all": _guest_installed_loras(),
        "today": {"guests": len([v for v in used.values() if v > 0]), "images": sum(used.values())},
        "locked": len([k for k, v in fails.items() if v >= _GUEST_MAX_FAILS]), "max_fails": _GUEST_MAX_FAILS,
    })


@routes.post("/mobile_api/guest/admin")
async def guest_admin_set(request: web.Request) -> web.Response:
    try:
        body = await request.json()
    except Exception:
        body = {}
    s = _guest_settings()
    if "enabled" in body:
        s["enabled"] = bool(body["enabled"])
    if "model" in body:
        m = str(body["model"] or "")
        if m and m not in _guest_models():
            return web.json_response({"error": "설치되지 않은 모델입니다"}, status=400)
        s["model"] = m
    if "loras" in body:
        want = body["loras"]
        have = set(_guest_installed_loras())
        if not isinstance(want, list) or any(not isinstance(n, str) or n not in have for n in want):
            return web.json_response({"error": "설치되지 않은 LoRA 가 있어요"}, status=400)
        s["loras"] = list(dict.fromkeys(want))
    if "limit" in body:
        try:
            s["limit"] = max(1, min(1000, int(body["limit"])))
        except Exception:
            return web.json_response({"error": "한도는 1~1000 사이 숫자로 넣어 주세요"}, status=400)
    if body.get("reroll"):
        s["password"] = _guest_new_password()   # 토큰도 바뀌므로 들어와 있던 외부인은 바로 로그아웃
    if body.get("unlock"):
        with _GUEST_LOCK:
            _guest_quota_load()["fails"] = {}
        _guest_quota_add("_", 0)
    if body.get("reset_today"):
        with _GUEST_LOCK:
            _guest_quota_load()["used"].clear()
        _guest_quota_add("_", 0)
    _guest_settings_save()
    return await guest_admin_get(request)


# ---------- 외부인용 ----------
@routes.get("/guest")
async def serve_guest(request: web.Request) -> web.StreamResponse:
    f = WEB_DIR / "guest.html"
    if not f.exists():
        return web.Response(text="guest.html not found", status=404)
    return web.FileResponse(f, headers={"Cache-Control": "no-cache"})


@routes.post("/mobile_api/guest/login")
async def guest_login(request: web.Request) -> web.Response:
    try:
        body = await request.json()
    except Exception:
        body = {}
    # 로그인 창의 모든 시도(주인 비밀번호 포함)가 워커를 거쳐 여기로 온다.
    # 주인 비밀번호가 맞았는지는 워커가 owner 로 알려 준다(Caddy 비밀번호를 아는 쪽만 이 API 에 닿음).
    # X-Guest-Id 가 없으면 워커를 거치지 않은 호출(구버전 워커 등): IP 를 알 수 없으니 세지 않음
    counted = bool(re.sub(r"[^0-9a-fA-F]", "", request.headers.get("X-Guest-Id", "")))
    key = _guest_key(request)
    if counted and _guest_fails(key) >= _GUEST_MAX_FAILS:
        await asyncio.sleep(1)
        return _guest_locked_response()
    if body.get("owner") is True:
        return web.json_response({"ok": True, "owner": True})
    s = _guest_settings()
    pw = str(body.get("password") or "")
    if s.get("enabled") and pw and _hmac.compare_digest(pw, s["password"]):
        return web.json_response({"ok": True, "token": _guest_token()})
    await asyncio.sleep(1)
    if not counted:
        return web.json_response({"ok": False, "error": "외부인 공유가 꺼져 있어요" if not s.get("enabled") else "비밀번호가 틀렸어요"}, status=403)
    n = _guest_fail_add(key)
    if n >= _GUEST_MAX_FAILS:
        return _guest_locked_response()
    left = _GUEST_MAX_FAILS - n
    if not s.get("enabled"):
        return web.json_response({"ok": False, "left": left, "error": f"외부인 공유가 꺼져 있어요 (오늘 남은 시도 {left}번)"}, status=403)
    return web.json_response({"ok": False, "left": left, "error": f"비밀번호가 틀렸어요 (오늘 남은 시도 {left}번)"}, status=403)


_GUEST_BLOCK_CATS = ["character", "pose", "outfit", "body", "expression", "background"]


@routes.get("/mobile_api/guest/blocks")
async def guest_blocks(request: web.Request) -> web.Response:
    """외부인 화면의 예시: 캐릭터·자세·의상·신체·표정·배경 블록의 이름·태그·UC 만 (프리셋·작가는 빼고)"""
    if not _guest_authorized(request):
        return _guest_denied()
    try:
        # 주인이 만들거나 고친 블록은 내보내지 않는다: 설치에 든 기본 블록만
        cats = json.loads(DEFAULT_PRESETS_PATH.read_text(encoding="utf-8")).get("categories") or []
    except Exception:
        cats = []
    by_id = {c.get("id"): c for c in cats if isinstance(c, dict)}
    out = []
    for cid in _GUEST_BLOCK_CATS:
        c = by_id.get(cid)
        if not c:
            continue
        blocks = [{"label": str(b.get("label") or "")[:60], "tags": str(b.get("tags") or "")[:600], "uc": str(b.get("uc") or "")[:400]}
                  for b in (c.get("blocks") or []) if isinstance(b, dict) and b.get("tags")]
        if blocks:
            out.append({"id": cid, "name": str(c.get("name") or cid), "blocks": blocks})
    return web.json_response({"categories": out}, headers={"Cache-Control": "private, max-age=300"})


@routes.get("/mobile_api/guest/tags")
async def guest_tags(request: web.Request) -> web.Response:
    """외부인 화면의 단부루 태그 추천 (와일드카드 목록은 주지 않음)"""
    if not _guest_authorized(request):
        return _guest_denied()
    q = request.rel_url.query.get("q", "").strip()[:60]
    if len(q) < 2 or q.startswith("__"):
        return web.json_response({"items": []})
    return web.json_response({"items": await asyncio.to_thread(_search_tags, q, 15)})


@routes.get("/mobile_api/guest/quota")
async def guest_quota(request: web.Request) -> web.Response:
    if not _guest_authorized(request):
        return _guest_denied()
    used = _guest_quota_used(_guest_key(request))
    lim = _guest_limit()
    g = _guest_gen_settings()
    model = (g["model"] or "").rsplit("/", 1)[-1].replace(".safetensors", "")
    return web.json_response({"used": used, "limit": lim, "left": max(0, lim - used),
                              "settings": {**g, "model": model}})


@routes.post("/mobile_api/guest/generate")
async def guest_generate(request: web.Request) -> web.Response:
    import aiohttp
    import random
    if not _guest_authorized(request):
        return _guest_denied()
    _guest_prune()
    try:
        body = await request.json()
    except Exception:
        body = {}
    g, perr = _guest_apply_params(_guest_gen_settings(), body)
    if perr:
        return web.json_response({"error": perr}, status=400)
    unet = g["model"]
    clip = _guest_pick("text_encoders", r"qwen") or _guest_pick("text_encoders", r".")
    vae = _guest_pick("vae", r"qwen_image") or _guest_pick("vae", r".")
    if not (unet and clip and vae):
        return web.json_response({"error": "모델이 준비되어 있지 않습니다"}, status=503)
    turbo = g["turbo"]
    seed_for_dp = random.Random()
    pos = _guest_clean_prompt(_guest_dynamic(body.get("positive"), seed_for_dp), turbo)
    neg = _guest_clean_prompt(_guest_dynamic(body.get("negative"), seed_for_dp), False)
    if not pos:
        return web.json_response({"error": "프롬프트를 입력하세요"}, status=400)
    gkey = _guest_key(request)
    lim = _guest_limit()
    if _guest_quota_used(gkey) >= lim:
        return web.json_response({"error": f"오늘 만들 수 있는 {lim}장을 다 썼어요. 내일(한국 시간 0시 이후) 다시 와 주세요", "left": 0, "limit": lim}, status=429)
    if _guest_pending_count() >= _GUEST_MAX_PENDING:
        return web.json_response({"error": "지금 사용하는 사람이 많아요. 잠시 뒤에 다시 눌러 주세요"}, status=429)
    w, h = g["width"], g["height"]
    seed = g["seed"] if g["seed"] >= 0 else random.randint(0, 2**48 - 1)
    steps, cfg, sampler, scheduler = g["steps"], g["cfg"], g["sampler"], g["scheduler"]
    wf = {
        "1": {"class_type": "UNETLoader", "inputs": {"unet_name": unet, "weight_dtype": "default"}},
        "2": {"class_type": "CLIPLoader", "inputs": {"clip_name": clip, "type": "stable_diffusion", "device": "default"}},
        "3": {"class_type": "VAELoader", "inputs": {"vae_name": vae}},
        "10": {"class_type": "CLIPTextEncode", "inputs": {"clip": ["2", 0], "text": pos}},
        "11": {"class_type": "CLIPTextEncode", "inputs": {"clip": ["2", 0], "text": neg}},
        "12": {"class_type": "EmptyLatentImage", "inputs": {"width": w, "height": h, "batch_size": 1}},
        "29": {"class_type": "KSampler", "inputs": {"model": ["1", 0], "positive": ["10", 0], "negative": ["11", 0], "latent_image": ["12", 0],
                                                     "seed": seed, "steps": steps, "cfg": cfg, "sampler_name": sampler, "scheduler": scheduler, "denoise": 1.0}},
        "14": {"class_type": "VAEDecode", "inputs": {"samples": ["29", 0], "vae": ["3", 0]}},
        "90": {"class_type": "PreviewImage", "inputs": {"images": ["14", 0]}},
    }
    model_ref = ["1", 0]
    for i, (lname, strength) in enumerate(g.get("loras") or []):
        lid = str(40 + i)
        wf[lid] = {"class_type": "LoraLoaderModelOnly", "inputs": {"model": model_ref, "lora_name": lname, "strength_model": strength}}
        model_ref = [lid, 0]
        for tag in _guest_lora_info(lname)["tags"]:
            if tag.lower() not in pos.lower():
                pos = f"{pos}, {tag}"
    wf["29"]["inputs"]["model"] = model_ref
    wf["10"]["inputs"]["text"] = pos
    port = getattr(PromptServer.instance, "port", None) or 8188
    try:
        async with aiohttp.ClientSession() as sess:
            async with sess.post(f"http://127.0.0.1:{port}/prompt", json={"prompt": wf, "client_id": _GUEST_CLIENT}, headers={"X-Anima-Guest": "1"}) as r:
                data = await r.json(content_type=None)
    except Exception as exc:
        return web.json_response({"error": f"등록 실패: {type(exc).__name__}"}, status=500)
    pid = (data or {}).get("prompt_id")
    if not pid:
        return web.json_response({"error": "생성 요청이 거절되었습니다"}, status=500)
    _GUEST_JOBS[pid] = {"t": time.time(), "k": gkey}
    used = _guest_quota_add(gkey, 1)
    return web.json_response({"id": pid, "positive_used": pos, "seed": seed, "width": w, "height": h, "steps": steps, "cfg": cfg,
                              "sampler": sampler, "scheduler": scheduler, "left": max(0, lim - used), "limit": lim})


@routes.get("/mobile_api/guest/preview/{pid}")
async def guest_preview(request: web.Request) -> web.Response:
    if not _guest_authorized(request):
        return _guest_denied()
    live = _GUEST_LIVE.get(request.match_info.get("pid", "")) or {}
    if not live.get("jpeg"):
        return web.Response(status=204)
    return web.Response(body=live["jpeg"], content_type="image/jpeg", headers={"Cache-Control": "no-store"})


@routes.get("/mobile_api/guest/result/{pid}")
async def guest_result(request: web.Request) -> web.StreamResponse:
    if not _guest_authorized(request):
        return _guest_denied()
    pid = request.match_info.get("pid", "")
    if pid not in _GUEST_JOBS:
        return web.json_response({"status": "unknown"}, status=404)
    q = PromptServer.instance.prompt_queue
    try:
        hist = q.get_history(prompt_id=pid) or {}
    except Exception:
        hist = {}
    item = hist.get(pid)
    if not item:
        try:
            running, pending = q.get_current_queue()
        except Exception:
            running, pending = [], []
        if any(x[1] == pid for x in running):
            live = _GUEST_LIVE.get(pid) or {}
            return web.json_response({"status": "running", "step": live.get("value"), "steps": live.get("max"), "preview": live.get("n", 0)})
        ahead = sorted(pending, key=lambda x: x[0])
        pos = next((i for i, x in enumerate(ahead) if x[1] == pid), None)
        if pos is not None:
            return web.json_response({"status": "queued", "ahead": pos + len(running)})
        live = _GUEST_LIVE.get(pid) or {}
        return web.json_response({"status": "running", "step": live.get("value"), "steps": live.get("max"), "preview": live.get("n", 0)})
    imgs = ((item.get("outputs") or {}).get("90") or {}).get("images") or []
    _GUEST_LIVE.pop(pid, None)
    if not imgs:
        job = _GUEST_JOBS.pop(pid, None)
        if job:
            _guest_quota_add(job["k"], -1)  # 실패한 생성은 한도에서 빼 준다
        msg = ""
        try:
            for m in (item.get("status") or {}).get("messages") or []:
                if m and m[0] == "execution_error":
                    msg = str((m[1] or {}).get("exception_message") or "")[:200]
        except Exception:
            pass
        return web.json_response({"status": "error", "error": msg or "생성 실패"})
    im = imgs[0]
    base = Path(folder_paths.get_temp_directory()).resolve()
    f = (base / (im.get("subfolder") or "") / im.get("filename", "")).resolve()
    if base not in f.parents or not f.is_file():
        _GUEST_JOBS.pop(pid, None)
        return web.json_response({"status": "error", "error": "결과 파일이 없습니다"})
    data = f.read_bytes()
    try:
        f.unlink()
    except Exception:
        pass
    _GUEST_JOBS.pop(pid, None)
    try:
        q.delete_history_item(pid)
    except Exception:
        pass
    return web.Response(body=data, content_type="image/png", headers={"Cache-Control": "no-store"})


print("[AnimaMobileUI] Loaded v3 (NAI-SORA + Dynamic Wildcards)! Open /mobile on your ComfyUI URL.")
