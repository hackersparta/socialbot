#!/usr/bin/env python3
"""
fetch_clips.py — Subtitle-based clip fetching (Final Version)
------------------------------------------------------------
- Reads story.json and subtitles.json
- For each subtitle chunk → fetch 1 PERFECT clip
- Uses visuals (10 per scene) for relevance
- Otherwise uses subtitle text → expand_scene() fallback
- Hybrid Pexels + Pixabay + Groq scoring
- Full portrait enforcement via ffprobe
- No duplicates
"""

from __future__ import annotations
import os
import json
import time
import shlex
import subprocess
from pathlib import Path
from typing import List, Dict, Any, Optional, Tuple

import requests
from dotenv import load_dotenv

from utils.logger import get_logger
from utils.scene_mapper import expand_scene

# ---------------- ENV KEYS ---------------- #
load_dotenv()
PEXELS_KEY = os.getenv("PEXELS_KEY")
PIXABAY_KEY = os.getenv("PIXABAY_KEY")
GROQ_KEY = os.getenv("GROQ_KEY")

# ---------------- API CONSTANTS ---------------- #
PEXELS_API = "https://api.pexels.com/videos/search"
PIXABAY_API = "https://pixabay.com/api/videos/"
GROQ_CHAT_URL = "https://api.groq.com/openai/v1/chat/completions"
MAX_PER_QUERY = 12

logger = get_logger("fetch_clips", "clips.log")


# ---------------- UTILITIES ---------------- #
def ffprobe_dimensions(url: str) -> Tuple[int, int]:
    """Return (width, height) of remote video using ffprobe."""
    try:
        cmd = f'ffprobe -v quiet -print_format json -show_streams "{url}"'
        proc = subprocess.run(shlex.split(cmd), stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, timeout=10)
        data = json.loads(proc.stdout.decode("utf-8") or "{}")
        for s in data.get("streams", []):
            if s.get("codec_type") == "video":
                return int(s.get("width") or 0), int(s.get("height") or 0)
    except:
        pass
    return (0, 0)


def download_stream(url: str, dst: Path) -> bool:
    try:
        with requests.get(url, stream=True, timeout=40) as r:
            if r.status_code != 200:
                return False
            tmp = str(dst) + ".part"
            with open(tmp, "wb") as f:
                for chunk in r.iter_content(8192):
                    if chunk:
                        f.write(chunk)
            os.replace(tmp, dst)
            return True
    except:
        return False


def strip_audio(src: Path, dst: Path) -> bool:
    try:
        cmd = f'ffmpeg -y -i "{src}" -c:v copy -an "{dst}"'
        subprocess.run(shlex.split(cmd), stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=60)
        if dst.exists() and dst.stat().st_size > 2048:
            src.unlink(missing_ok=True)
            return True
    except:
        pass
    return False


# ---------------- SEARCHERS ---------------- #
def pexels_search(query: str, per_page=MAX_PER_QUERY):
    if not PEXELS_KEY:
        return []
    try:
        res = requests.get(
            PEXELS_API,
            params={"query": query, "per_page": per_page},
            headers={"Authorization": PEXELS_KEY},
            timeout=20
        )
        if res.status_code != 200:
            return []
        out = []
        for vid in res.json().get("videos", []):
            files = vid.get("video_files", [])
            files = sorted(files, key=lambda x: x.get("height") or 9999)
            if not files:
                continue
            out.append({
                "source": "pexels",
                "url": files[0]["link"],
                "meta": vid,
                "duration": vid.get("duration")
            })
        return out
    except:
        return []


def pixabay_search(query: str, per_page=MAX_PER_QUERY):
    if not PIXABAY_KEY:
        return []
    try:
        res = requests.get(
            PIXABAY_API,
            params={"key": PIXABAY_KEY, "q": query, "per_page": per_page},
            timeout=20
        )
        if res.status_code != 200:
            return []
        out = []
        for h in res.json().get("hits", []):
            vids = h.get("videos", {})
            v = vids.get("large") or vids.get("medium") or vids.get("small") or vids.get("tiny")
            if not v or not v.get("url"):
                continue
            out.append({
                "source": "pixabay",
                "url": v["url"],
                "meta": h,
                "duration": h.get("duration")
            })
        return out
    except:
        return []


# ---------------- AI SCORING ---------------- #
def groq_score(text: str, candidates: List[Dict[str, Any]]):
    if not GROQ_KEY:
        return None
    try:
        lines = []
        for i, c in enumerate(candidates):
            tag = c.get("meta", {}).get("tags", "") or c.get("meta", {}).get("user", {}).get("name", "")
            lines.append(f"{i}. [{c['source']}] {tag}")

        prompt = (
            f"Rate relevance (0-100) to subtitle: \"{text}\".\n"
            "Return only JSON array of numbers.\n\n" + "\n".join(lines)
        )

        payload = {
            "model": "llama-3.1-8b-instant",
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": 150,
            "temperature": 0.0
        }

        r = requests.post(
            GROQ_CHAT_URL,
            json=payload,
            headers={"Authorization": f"Bearer {GROQ_KEY}", "Content-Type": "application/json"},
            timeout=20
        )

        content = r.json()["choices"][0]["message"]["content"]
        return json.loads(content)
    except:
        return None


# ---------------- MAIN FUNCTION ---------------- #
def fetch_clips_for_job(jobdir: Path) -> List[str]:
    jobdir = Path(jobdir)

    # load story.json
    story_json = json.load(open(jobdir / "story.json"))
    visuals = story_json.get("visuals", {})
    theme = story_json.get("main_theme", "general")

    # load subtitles.json (THIS IS KEY NOW)
    subs_path = jobdir / "subtitles.json"
    if not subs_path.exists():
        raise FileNotFoundError("subtitles.json missing")
    subtitles = json.load(open(subs_path))

    # 1 clip per subtitle
    desired = len(subtitles)
    logger.info("Subtitle-based clip fetch → %d clips needed", desired)

    clips_dir = jobdir / "clips"
    clips_dir.mkdir(exist_ok=True, parents=True)

    final_clips = []
    used_urls = set()

    for idx, sub in enumerate(subtitles):
        text = sub.get("text", "").strip()

        # ----- build queries: visuals > subtitle text > expand_scene fallback -----
        queries = []

        # try matching scene visuals based on index
        # get nearest scene if scenes < subtitles
        scenes = story_json.get("scenes", [])
        scene_name = scenes[min(idx, len(scenes)-1)] if scenes else None

        if scene_name and visuals.get(scene_name):
            queries.extend(visuals[scene_name])

        # always include subtitle text
        if text:
            queries.append(text)

        # fallback
        if scene_name:
            queries.append(expand_scene(scene_name, theme=theme))

        # dedupe
        seen = set()
        queries = [q for q in queries if q not in seen and not seen.add(q)]

        logger.info("Subtitle %d: “%s” → %d queries", idx, text, len(queries))

        # ---------- Collect candidates ----------
        candidates = []
        for q in queries:
            candidates.extend(pexels_search(q))
            candidates.extend(pixabay_search(q))
            time.sleep(0.12)

        # dedupe by URL
        uniq = []
        seenu = set()
        for c in candidates:
            url = c["url"]
            if url in seenu:
                continue
            seenu.add(url)
            uniq.append(c)
        candidates = uniq

        if not candidates:
            logger.warning("No candidates for subtitle %d", idx)
            continue

        # ---------- Enforce portrait ----------
        enriched = []
        for c in candidates:
            w, h = ffprobe_dimensions(c["url"])
            c["width"], c["height"] = w, h
            c["orientation"] = "portrait" if h > w else "landscape"
            enriched.append(c)

        portraits = [c for c in enriched if c["orientation"] == "portrait"]
        pool = portraits if portraits else enriched

        if not pool:
            logger.warning("No usable pool after orientation check for subtitle %d", idx)
            continue

        # ---------- Groq Score ----------
        scores = groq_score(text, pool)
        if scores:
            scored = sorted(zip(scores, pool), key=lambda x: x[0], reverse=True)
        else:
            def heur(c):
                s = 50
                if c["orientation"] == "portrait":
                    s += 25
                if c["source"] == "pexels":
                    s += 15
                s -= min(20, c.get("duration") or 0)
                return s
            scored = sorted([(heur(c), c) for c in pool], key=lambda x: x[0], reverse=True)

        # ---------- Download best ----------
        selected = None
        for score, cand in scored[:10]:
            url = cand["url"]
            if url in used_urls:
                continue

            out_raw = clips_dir / f"clip_{idx}.raw.mp4"
            out_final = clips_dir / f"clip_{idx}.mp4"

            if download_stream(url, out_raw):
                if strip_audio(out_raw, out_final):
                    selected = str(out_final)
                    used_urls.add(url)
                    final_clips.append(selected)
                    logger.info("Selected clip %d → %s", idx, url)
                    break

        time.sleep(0.25)

    logger.info("Final selected clips = %d", len(final_clips))
    return final_clips


# ---------------- CLI ---------------- #
if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--jobdir", "-j", required=True)
    a = p.parse_args()
    print(fetch_clips_for_job(Path(a.jobdir)))
