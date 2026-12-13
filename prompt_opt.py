"""Anima 공식 Prompting 가이드에 맞춰 프롬프트를 정리한다 (표준 라이브러리만 사용).

가이드 요점
- 태그는 소문자, 밑줄 대신 공백 (score_* 만 밑줄 유지)
- 작가는 반드시 @ 접두 (없으면 효과가 매우 약함)
- 순서: [품질/메타/연도/세이프티] [1girl 등 인원] [캐릭터] [작품] [작가] [일반 태그]
- 권장 부정: worst quality, low quality, score_1, score_2, score_3, artist name, blurry, jpeg artifacts, chromatic aberration
- Aesthetic 버전은 score_* 태그를 긍정·부정 모두에서 쓰지 않는 것을 권장
- 데이터셋 태그(ye-pop / deviantart 첫 줄)와 자연어 문장은 건드리지 않는다
"""
from __future__ import annotations

import re

TURBO_QUALITY_EXTRA = {"very aesthetic", "aesthetic", "amazing quality", "high quality", "highly detailed", "ultra detailed", "ultra-detailed", "extremely detailed", "ultra high resolution", "detailed shading", "detailed textures", "8k", "4k", "hd", "best aesthetic", "award winning"}


def is_quality_tag(key: str) -> bool:
    return key in QUALITY or key in TURBO_QUALITY_EXTRA or bool(SCORE_RE.match(key))


QUALITY = ["masterpiece", "best quality", "good quality", "normal quality", "low quality", "worst quality"]
PERIOD = {"newest", "recent", "mid", "early", "old"}
SAFETY = {"safe", "sensitive", "nsfw", "explicit"}
META = {"highres", "absurdres", "lowres", "anime screenshot", "official art", "jpeg artifacts",
        "incredibly absurdres", "commentary request", "4k", "8k"}
REC_NEG = ["worst quality", "low quality", "score_1", "score_2", "score_3", "artist name",
           "blurry", "jpeg artifacts", "chromatic aberration"]
COUNT_RE = re.compile(r"^(\d+\+?)(girl|girls|boy|boys|other|others)$|^(multiple girls|multiple boys|no humans|solo)$")
SCORE_RE = re.compile(r"^score[ _]\d(?:[ _]up)?$")
YEAR_RE = re.compile(r"^year \d{4}$")
WEIGHT_RE = re.compile(r"^\((.*):\s*(-?[\d.]+)\s*\)$", re.S)


def split_top(text: str) -> list[str]:
    """쉼표/줄바꿈 기준으로 나누되 괄호·{}·<> 안은 나누지 않는다 (\\( \\) 는 괄호로 안 침)."""
    out, cur, depth = [], "", 0
    for i, ch in enumerate(text):
        esc = i > 0 and text[i - 1] == "\\"
        if not esc and ch in "({[<":
            depth += 1
        elif not esc and ch in ")}]>" and depth > 0:
            depth -= 1
        if ch in ",\n" and depth == 0:
            if cur.strip():
                out.append(cur.strip())
            cur = ""
        else:
            cur += ch
    if cur.strip():
        out.append(cur.strip())
    return out


def is_dynamic(t: str) -> bool:
    return bool(re.search(r"[{}|<>]", t)) or "__" in t


def is_natural(t: str) -> bool:
    words = t.split()
    return len(words) >= 5 and (t.rstrip().endswith(".") or t[:1].isupper() or ". " in t)


def esc_parens(t: str) -> str:
    return re.sub(r"(?<!\\)\(", r"\\(", re.sub(r"(?<!\\)\)", r"\\)", t))


def norm_tag(t: str) -> str:
    """태그 표기 정리: 소문자, 밑줄→공백(score_ 제외), 이름 속 괄호 이스케이프"""
    t = t.strip()
    if SCORE_RE.match(t.lower()):
        return t.lower()
    t = re.sub(r"^artist\s*:\s*", "@", t, flags=re.I)       # NAI식 artist: → @
    at = t.startswith("@")
    body = t[1:] if at else t
    body = body.replace("_", " ")
    body = re.sub(r"\s+", " ", body).strip().lower()
    body = re.sub(r"(?<=\S)(?<!\\)\(", " (", body)       # name(qual) → name (qual)
    body = esc_parens(body)
    return ("@" if at else "") + body


def key_of(t: str) -> str:
    m = WEIGHT_RE.match(t)
    if m:
        t = m.group(1)
    return t.replace("\\", "").replace("_", " ").strip().lower().lstrip("@")


class Optimizer:
    def __init__(self, tag_db=None):
        # tag_db: [(tag, aliases, category, count)]  category 1=작가 3=작품 4=캐릭터 5=메타
        self.cat: dict[str, int] = {}
        for tag, _a, cat, _n in (tag_db or []):
            k = tag.replace("_", " ").lower()
            if k not in self.cat:
                self.cat[k] = cat

    def section(self, inner: str) -> str:
        k = inner.replace("\\", "").lower().strip()
        first = split_top(k)[0] if "," in k else k
        f = first.lstrip("@")
        if first.startswith("@"):
            return "artist"
        if f in QUALITY or SCORE_RE.match(f) or YEAR_RE.match(f) or f in PERIOD or f in SAFETY or f in META:
            return "meta"
        if COUNT_RE.match(f):
            return "count"
        c = self.cat.get(f)
        if c == 4:
            return "character"
        if c == 3:
            return "series"
        if c == 1:
            return "artist"
        if c == 5:
            return "meta"
        return "general"

    def optimize(self, positive: str, negative: str = "", model: str = "") -> dict:
        changes: list[str] = []
        model_l = (model or "").lower()
        aesthetic = "aesthetic" in model_l
        turbo = "turbo" in model_l
        pos = positive or ""
        head = ""
        first_line = pos.split("\n", 1)[0].strip().lower()
        if first_line in ("ye-pop", "deviantart"):
            return {"positive": positive, "negative": negative, "changes": ["데이터셋 태그 프롬프트라 그대로 둠"], "hints": []}

        # 문장 줄(자연어)은 쉼표에서 쪼개지 않고 그대로 뒤에 붙인다
        prose, tag_lines = [], []
        for line in pos.split("\n"):
            s = line.strip()
            (prose if s.endswith(".") and s[:1].isupper() and len(s.split()) >= 5 else tag_lines).append(line)
        pos = "\n".join(tag_lines)

        groups = {k: [] for k in ("meta", "count", "character", "series", "artist", "general")}
        seen = set()
        added_at = 0
        normed = 0
        dup = 0
        for tok in split_top(pos):
            if is_dynamic(tok) or is_natural(tok):
                groups["general"].append(tok)
                continue
            m = WEIGHT_RE.match(tok)
            inner, w = (m.group(1), m.group(2)) if m else (tok, None)
            parts = split_top(inner) if "," in inner else [inner]
            new_parts = []
            for p in parts:
                n = norm_tag(p)
                if n != p.strip():
                    normed += 1
                bare = n.lstrip("@")
                if not n.startswith("@") and self.cat.get(bare.replace("\\", "")) == 1:
                    n = "@" + bare
                    added_at += 1
                new_parts.append(n)
            inner_n = ", ".join(new_parts)
            out = f"({inner_n}:{w})" if w is not None else inner_n
            k = key_of(out)
            if k in seen:
                dup += 1
                continue
            seen.add(k)
            groups[self.section(inner_n)].append(out)

        if turbo:
            # Turbo는 품질 태그 없는 데이터로 증류됐으므로 품질·score 태그를 넣지 않고 있으면 뺀다
            before = sum(len(v) for v in groups.values())
            for g in groups:
                groups[g] = [t for t in groups[g] if not is_quality_tag(key_of(t))]
            gone = before - sum(len(v) for v in groups.values())
            if gone:
                changes.append(f"Turbo 모델이라 품질 태그 {gone}개 제거")
        elif aesthetic:
            before = len(groups["meta"])
            groups["meta"] = [t for t in groups["meta"] if not SCORE_RE.match(key_of(t))]
            if len(groups["meta"]) != before:
                changes.append("Aesthetic 모델이라 score 태그 제거")
        else:
            keys = {key_of(t) for t in groups["meta"]}
            add = []
            if not any(q in keys for q in QUALITY):
                add += ["masterpiece", "best quality"]
            if not any(SCORE_RE.match(k) for k in keys):
                add.append("score_7")
            if add:
                groups["meta"] = add + groups["meta"]
                changes.append("권장 앞머리 추가: " + ", ".join(add))

        order = ["meta", "count", "character", "series", "artist", "general"]
        new_pos = ", ".join(t for g in order for t in groups[g])
        if added_at:
            changes.append(f"작가 태그에 @ 붙임 {added_at}개")
        if normed:
            changes.append(f"표기 정리(소문자·밑줄·괄호) {normed}개")
        if dup:
            changes.append(f"중복 제거 {dup}개")
        old_keys = [key_of(t) for t in split_top(pos)]
        new_keys = [k for k in (key_of(t) for t in split_top(new_pos)) if k in set(old_keys)]
        if new_keys != list(dict.fromkeys(old_keys)):
            changes.insert(0, "태그 순서 정리 (품질·메타 → 인원 → 캐릭터 → 작품 → 작가 → 일반)")

        # 부정 프롬프트
        neg_toks, neg_seen = [], set()
        pos_keys = {key_of(t) for t in split_top(new_pos) if not is_dynamic(t)}
        removed_conf = 0
        for t in split_top(negative or ""):
            n = t if (is_dynamic(t) or is_natural(t)) else (lambda m: f"({norm_tag(m.group(1))}:{m.group(2)})" if m else norm_tag(t))(WEIGHT_RE.match(t) if "," not in t else None)
            k = key_of(n)
            if k in neg_seen:
                continue
            if k in pos_keys:
                removed_conf += 1
                continue
            if aesthetic and SCORE_RE.match(k):
                continue
            neg_seen.add(k)
            neg_toks.append(n)
        rec = [r for r in REC_NEG if not (aesthetic and SCORE_RE.match(r))]
        missing = [r for r in rec if key_of(r) not in neg_seen and key_of(r) not in pos_keys]
        if missing:
            neg_toks += missing
            changes.append("권장 부정 태그 추가: " + ", ".join(missing))
        if removed_conf:
            changes.append(f"긍정과 겹치는 부정 태그 제거 {removed_conf}개")

        hints = []
        if turbo:
            hints.append("Turbo 모델 권장 설정: 8 steps · CFG 1 · euler · simple (shift 3 기본값). 12~16 steps로 올리면 디테일이 무너집니다")
        if not any(key_of(t) in SAFETY for t in groups["meta"]):
            hints.append("세이프티 태그(safe/sensitive/nsfw/explicit)가 없습니다. 가이드 권장 앞머리는 safe를 포함합니다")
        if prose:
            new_pos = "\n".join([new_pos] + [s.strip() for s in prose])
        return {"positive": new_pos, "negative": ", ".join(neg_toks), "changes": changes, "hints": hints}
