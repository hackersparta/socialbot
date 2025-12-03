#!/usr/bin/env python3
"""
generate_subtitles.py

Create subtitles.json for a job (jobs/<id>/subtitles.json) from story.json.

Features:
- Multi-language aware splitting (supports Tamil/Hindi/English etc.)
- Smart sentence splitting using punctuation (Unicode-aware)
- Break long fragments into readable lines (<= ~40 chars per line, max 2 lines)
- Timing:
  - If voice.wav exists in jobdir, align subtitles to exact audio duration (using ffprobe)
  - Otherwise estimate duration from words-per-minute (language-specific)
- Outputs a list of subtitle entries:
  [{ "index":0, "start":0.0, "end":2.5, "text":"...", "style":"default", "font_size":64}, ...]
- CLI: python generate_subtitles.py --jobdir jobs/2025...
"""

from __future__ import annotations
import os
import re
import json
import shlex
import subprocess
from pathlib import Path
from typing import List, Dict, Any, Optional
from datetime import timedelta

# ---------- Configuration (tweakable) ----------
MAX_CHARS_PER_LINE = 40       # recommended chars per line for readability
MAX_LINES_PER_SUB = 2         # max lines per subtitle block
DEFAULT_WPM = {               # approximate speaking speeds by language
    "english": 150,
    "hi": 140, "hindi": 140,
    "ta": 120, "tamil": 120,
    "te": 120, "telugu": 120,
    "bn": 130, "bengali": 130,
    "mr": 130, "marathi": 130,
    "kn": 120, "kannada": 120,
    "ml": 120, "malayalam": 120,
    "ar": 140, "arabic": 140,
    "default": 150,
}
MIN_SEG_DURATION = 0.8        # seconds minimum per subtitle
PUNCT_WEIGHT = {              # extra weight for punctuation (longer pauses)
    ".": 1.2,
    "।": 1.2,  # Devanagari danda (Hindi)
    "?": 1.1,
    "!": 1.1,
    ",": 1.0,
    ";": 1.05,
    ":": 1.1
}
STYLE_DEFAULT = {
    "style": "tiktok_bold",
    "font_size": 64
}

# ---------- Helpers ----------

def ffprobe_duration(path_or_url: str) -> float:
    """
    Return duration in seconds for a local file path or remote URL using ffprobe.
    If fails, returns 0.0
    """
    try:
        # use -show_format for duration
        cmd = f'ffprobe -v quiet -print_format json -show_format "{path_or_url}"'
        proc = subprocess.run(shlex.split(cmd), stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, timeout=10)
        out = proc.stdout.decode("utf-8") or "{}"
        data = json.loads(out)
        fmt = data.get("format", {})
        dur = fmt.get("duration")
        if dur:
            return float(dur)
    except Exception:
        pass
    return 0.0


def unicode_sentence_split(text: str) -> List[str]:
    """
    Split text into sentence-like fragments using Unicode punctuation.
    Keeps punctuation at end of sentence.
    """
    if not text:
        return []
    # Normalize whitespace
    txt = re.sub(r"\s+", " ", text.strip())
    # punctuation set (include Devanagari danda and other unicode punctuation)
    pattern = r'(?<=[' + r'\.\?\!\।\;\:]' + r'])\s+'  # split after punctuation + whitespace
    # first try to split on punctuation followed by space
    parts = re.split(pattern, txt)
    # If nothing found (no punctuation), split by sentence-length heuristics every ~120-160 chars
    if len(parts) <= 1:
        # split on commas as softer fallback
        parts = re.split(r'\s*,\s*', txt)
        # if still single long piece, chunk by approx words length
        if len(parts) == 1:
            long_txt = parts[0]
            chunk_size = 120
            parts = [long_txt[i:i+chunk_size].strip() for i in range(0, len(long_txt), chunk_size)]
    # strip
    parts = [p.strip() for p in parts if p.strip()]
    return parts


def chunk_to_readable_lines(chunk: str, max_chars: int = MAX_CHARS_PER_LINE, max_lines: int = MAX_LINES_PER_SUB) -> List[str]:
    """
    Break a chunk into up to max_lines of readable substrings near word boundaries.
    Returns list of lines (1..max_lines). If chunk very short, returns [chunk].
    """
    chunk = chunk.strip()
    if not chunk:
        return []

    # if chunk already fits in one line (or near), return
    if len(chunk) <= max_chars:
        return [chunk]

    words = chunk.split()
    lines = []
    current = []
    cur_len = 0
    for w in words:
        if cur_len + len(w) + (1 if current else 0) <= max_chars:
            current.append(w)
            cur_len += len(w) + (1 if current else 0)
        else:
            lines.append(" ".join(current))
            current = [w]
            cur_len = len(w)
            if len(lines) >= max_lines:
                # append rest to last line truncated if necessary
                break
    if current:
        lines.append(" ".join(current))

    # If more than max_lines, we need to merge trailing words to fit
    if len(lines) > max_lines:
        merged = []
        flat = " ".join(" ".join(lines[i:]) for i in range(max_lines-1, len(lines)))
        merged = lines[:max_lines-1] + [flat]
        lines = merged

    # As final safeguard, ensure lines <= max_chars*max_lines by chopping last line if too long
    if len(lines) > max_lines:
        lines = lines[:max_lines]
    if sum(len(l) for l in lines) > max_chars * max_lines:
        # truncate last line
        last = lines[-1]
        lines[-1] = last[:max_chars].rstrip()
    return lines[:max_lines]


def estimate_total_duration_by_wpm(text: str, language: str) -> float:
    """
    Estimate duration (seconds) given text and target language using WPM.
    """
    lang = (language or "english").strip().lower()
    wpm = DEFAULT_WPM.get(lang, DEFAULT_WPM.get("default"))
    words = len(re.findall(r"\w+", text, flags=re.UNICODE))
    # duration in seconds = words / wpm * 60
    duration = (words / float(wpm)) * 60.0 if wpm else (words / 150.0) * 60.0
    # enforce min duration
    return max(duration, 1.0)


def punctuation_weight(s: str) -> float:
    """
    Return multiplicative weight for a chunk based on trailing punctuation.
    """
    s = s.strip()
    if not s:
        return 1.0
    last = s[-1]
    return float(PUNCT_WEIGHT.get(last, 1.0))


# ---------- Main generation logic ----------

def generate_subtitles_for_job(jobdir: Path, target_mode: str = "auto", pacing: str = "normal") -> Path:
    """
    Generate subtitles.json in jobdir.
    - target_mode: "auto" uses voice.wav if exists else estimate
    - pacing: "normal"|"fast"|"slow" (affects WPM multiplier)
    """
    jobdir = Path(jobdir)
    if not jobdir.exists():
        raise FileNotFoundError(f"jobdir {jobdir} missing")

    story_file = jobdir / "story.json"
    if not story_file.exists():
        raise FileNotFoundError("story.json missing in jobdir")

    out_path = jobdir / "subtitles.json"

    story_json = json.loads(story_file.read_text(encoding="utf-8"))
    story_text = story_json.get("story", "").strip()
    language = (story_json.get("language") or story_json.get("lang") or "english").strip().lower()

    if not story_text:
        raise ValueError("story text is empty in story.json")

    # 1) split story into sentence-like chunks
    chunks = unicode_sentence_split(story_text)

    # 2) further split very long chunks into smaller readable pieces
    expanded_chunks = []
    for ch in chunks:
        # If chunk length (chars) is larger than ~120, break into smaller by word groups
        if len(ch) > 160:
            # break into approx 90-char pieces
            start = 0
            while start < len(ch):
                piece = ch[start:start+100].strip()
                # try to not cut words by expanding to next space if possible
                if start + 100 < len(ch):
                    # move to next space
                    next_space = ch.find(" ", start+100)
                    if next_space != -1:
                        piece = ch[start:next_space].strip()
                        start = next_space + 1
                    else:
                        start += 100
                else:
                    start += 100
                if piece:
                    expanded_chunks.append(piece)
        else:
            expanded_chunks.append(ch)

    # 3) convert expanded_chunks into subtitle blocks, each block up to MAX_LINES_PER_SUB * MAX_CHARS_PER_LINE chars
    subtitle_text_blocks: List[str] = []
    for ch in expanded_chunks:
        lines = chunk_to_readable_lines(ch, MAX_CHARS_PER_LINE, MAX_LINES_PER_SUB)
        if not lines:
            continue
        # if lines is single and short, use it
        block = "\n".join(lines)
        subtitle_text_blocks.append(block)

    # if we ended with fewer blocks than a minimum, try to split by half words to ensure enough segments
    if len(subtitle_text_blocks) < 4:
        # produce smaller chunks by splitting original story by sentences or by words
        words = re.findall(r'\S+', story_text)
        approx_words_per_block = max(3, min(12, len(words) // 6))
        subtitle_text_blocks = []
        i = 0
        while i < len(words):
            block_words = words[i:i+approx_words_per_block]
            subtitle_text_blocks.append(" ".join(block_words))
            i += approx_words_per_block

    # ---------- determine total duration ----------
    # prefer exact audio if voice.wav exists and target_mode != 'force_estimate'
    voice_path = jobdir / "voice.wav"
    total_duration = 0.0
    used_audio = False
    if voice_path.exists() and target_mode != "force_estimate":
        # get duration via ffprobe
        total_duration = ffprobe_duration(str(voice_path))
        if total_duration and total_duration > 0.5:
            used_audio = True

    if not used_audio:
        # estimate using wpm
        total_duration = estimate_total_duration_by_wpm(story_text, language)
        # adjust by pacing
        if pacing == "fast":
            total_duration *= 0.85
        elif pacing == "slow":
            total_duration *= 1.15

    # ensure reasonable min duration
    if total_duration < 1.0:
        total_duration = 3.0

    # ---------- allocate durations to blocks ----------
    # weight each block by word count and punctuation weight
    weights = []
    total_weight = 0.0
    for b in subtitle_text_blocks:
        wc = max(1, len(re.findall(r'\w+', b, flags=re.UNICODE)))
        w = wc * punctuation_weight(b)
        weights.append(w)
        total_weight += w

    if total_weight <= 0:
        # fallback equal weights
        weights = [1.0] * len(subtitle_text_blocks)
        total_weight = len(subtitle_text_blocks)

    # compute durations
    durations = []
    for w in weights:
        dur = max(MIN_SEG_DURATION, (w / total_weight) * total_duration)
        durations.append(dur)

    # adjust rounding errors to exactly match total_duration
    sum_d = sum(durations)
    if sum_d > 0:
        factor = total_duration / sum_d
        durations = [d * factor for d in durations]

    # final pass: ensure each duration >= MIN_SEG_DURATION
    for i, d in enumerate(durations):
        if d < MIN_SEG_DURATION:
            durations[i] = MIN_SEG_DURATION

    # recompute starts/ends
    subtitles: List[Dict[str, Any]] = []
    cursor = 0.0
    for idx, (text_blk, dur) in enumerate(zip(subtitle_text_blocks, durations)):
        start = round(cursor, 3)
        end = round(cursor + dur, 3)
        entry = {
            "index": idx,
            "start": start,
            "end": end,
            "text": text_blk,
            "style": STYLE_DEFAULT["style"],
            "font_size": STYLE_DEFAULT["font_size"]
        }
        subtitles.append(entry)
        cursor += dur

    # if last end shorter than total_duration due to rounding, adjust last end
    if subtitles:
        last = subtitles[-1]
        if last["end"] < round(total_duration, 3):
            last["end"] = round(total_duration, 3)
            subtitles[-1] = last

    # Save to subtitles.json
    with open(out_path, "w", encoding="utf-8") as fh:
        json.dump(subtitles, fh, ensure_ascii=False, indent=2)

    print(f"Saved {len(subtitles)} subtitles to {out_path} (total_duration={total_duration:.2f}s, used_audio={used_audio})")
    return out_path


# ---------- CLI ----------

def _cli():
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--jobdir", "-j", required=True, help="Job directory (jobs/<id>)")
    p.add_argument("--mode", choices=["auto", "force_estimate"], default="auto", help="Use audio if present (auto) or force estimate")
    p.add_argument("--pacing", choices=["fast", "normal", "slow"], default="normal", help="Subtitle pacing; affects total duration estimation")
    args = p.parse_args()

    out = generate_subtitles_for_job(Path(args.jobdir), target_mode=args.mode, pacing=args.pacing)
    print(out)


if __name__ == "__main__":
    _cli()
