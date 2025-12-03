#!/usr/bin/env python3
"""
utils/scene_mapper.py

Smart scene mapper using Groq (chat completions) + multi-pass refinement + Pixabay validation.

Behavior (per your choices):
- Uses 'theme' to produce theme-aware visual search phrases.
- Multi-pass: calls Groq to generate candidates, validates them (Pixabay if key present),
  and retries refinement up to RETRIES times.
- Saves expanded scene list to jobdir/scenes_expanded.json for debugging.
- Falls back to a lightweight rule-based mapping if Groq or Pixabay keys are absent.

Public functions:
- expand_scene(scene: str, theme: str, jobdir: Path) -> str
- expand_scenes(scenes: List[str], theme: str, jobdir: Path) -> List[str]

Requires:
- utils.logger.get_logger available
- Optional: env GROQ_KEY for Groq API calls
- Optional: env PIXABAY_KEY for quick validation
"""

from __future__ import annotations
import os
import json
import time
import requests
from pathlib import Path
from typing import List, Optional

from dotenv import load_dotenv
from utils.logger import get_logger

load_dotenv()  # read .env

logger = get_logger("scene_mapper", "scene_mapper.log")

# Environment keys
GROQ_KEY = os.getenv("GROQ_KEY")  # optional; used for smart mapping
PIXABAY_KEY = os.getenv("PIXABAY_KEY")  # optional; used for validation

# Groq endpoint (OpenAI-compatible chat completions path used in your env)
GROQ_CHAT_URL = "https://api.groq.com/openai/v1/chat/completions"

# Config
CANDIDATES_PER_SCENE = 5
GROQ_RETRIES = 2  # additional refinement attempts if validation fails
PIXABAY_CHECK_PER_QUERY = 1  # how many results to request when validating
MIN_PIXABAY_HITS = 1  # threshold to consider a candidate valid
USER_AGENT = {"User-Agent": "Mozilla/5.0"}

# Local lightweight fallback mapping (theme -> example tokens)
THEME_TOKENS = {
    "motivational": [
        "sunrise cinematic",
        "athlete running slow-motion",
        "victory celebration crowd",
        "wide landscape sunrise",
    ],
    "product": [
        "product unboxing close-up",
        "aesthetic flatlay product",
        "hands using product demo",
        "closeup product details",
    ],
    "facts": [
        "infographic animation",
        "fact text overlay simple background",
        "modern abstract shapes motion",
    ],
    "tech": [
        "computer code closeup",
        "server room rack",
        "digital network animated background",
    ],
    "horror": [
        "foggy forest dark silhouette",
        "abandoned corridor low light",
        "creepy shadow slow dolly",
    ],
    "emotional": [
        "slow motion tearful closeup",
        "warm cinematic lighting portrait",
        "cinematic storm dramatic sky",
    ],
    "news": [
        "newsroom b-roll anchor desk",
        "city street rush hour",
        "breaking news lower third",
    ],
    "meme": [
        "funny reaction face",
        "cute animal funny moment",
        "comic text overlay",
    ],
}

def _call_groq_generate_candidates(scene: str, theme: str, n: int = CANDIDATES_PER_SCENE) -> Optional[List[str]]:
    """
    Call Groq chat completions to expand 'scene' into n good search phrases.
    Returns list of candidate phrases or None on failure.
    """
    if not GROQ_KEY:
        logger.debug("GROQ_KEY not set; skipping Groq call.")
        return None

    prompt = (
        f"You are a smart assistant that converts short scene keywords into short, highly-visual "
        f"stock-footage search phrases optimized for free stock video platforms. The user theme is '{theme}'.\n\n"
        f"Input keyword: \"{scene}\"\n\n"
        "Produce exactly a JSON array of up to {n} strings (no explanations). Each string should be a compact "
        "search phrase suitable for stock footage (3-7 words), e.g. \"closeup hands kneading dough warm light\".\n"
    ).replace("{n}", str(n))

    payload = {
        "model": "llama-3.1-8b-instant",  # use a stable Groq model available in your env; adjust if needed
        "messages": [
            {"role": "system", "content": "You are an expert stock-footage query generator."},
            {"role": "user", "content": prompt},
        ],
        "temperature": 0.7,
        "max_tokens": 300,
    }

    headers = {"Authorization": f"Bearer {GROQ_KEY}", "Content-Type": "application/json"}
    try:
        logger.debug("Calling Groq to expand scene '%s' (theme=%s)", scene, theme)
        r = requests.post(GROQ_CHAT_URL, json=payload, headers=headers, timeout=20)
        if r.status_code != 200:
            logger.warning("Groq responded %s: %s", r.status_code, r.text[:300])
            return None
        resp = r.json()
        # Expecting choices[0].message.content JSON array
        content = resp.get("choices", [])[0].get("message", {}).get("content", "")
        # Try to parse JSON from the assistant content
        try:
            candidates = json.loads(content)
            if isinstance(candidates, list):
                # normalize whitespace and trim
                out = [c.strip() for c in candidates if isinstance(c, str) and c.strip()]
                logger.debug("Groq returned %d candidates", len(out))
                return out[:n]
            else:
                logger.warning("Groq returned non-list content; content=%s", content[:200])
                return None
        except Exception:
            # If Groq returned plain lines, split lines heuristically
            lines = [l.strip("- \n\t") for l in content.splitlines() if l.strip()]
            if lines:
                logger.debug("Groq returned lines, parsed %d items", len(lines))
                return lines[:n]
            logger.warning("Could not parse Groq response content")
            return None
    except Exception:
        logger.exception("Groq API call failed")
        return None


def _pixabay_validate_phrase(phrase: str) -> bool:
    """
    Quick validation using Pixabay API (if key present). Returns True if hits >= MIN_PIXABAY_HITS.
    This is a lightweight check (no heavy downloads).
    """
    if not PIXABAY_KEY:
        logger.debug("PIXABAY_KEY not set; skipping Pixabay validation.")
        return True  # treat as valid if we can't check
    params = {"key": PIXABAY_KEY, "q": phrase, "per_page": PIXABAY_CHECK_PER_QUERY, "safesearch": "true"}
    try:
        r = requests.get("https://pixabay.com/api/videos/", params=params, headers=USER_AGENT, timeout=8)
        if r.status_code != 200:
            logger.debug("Pixabay validation returned %s for '%s'", r.status_code, phrase)
            return False
        data = r.json()
        hits = data.get("totalHits", 0) or len(data.get("hits", []))
        logger.debug("Pixabay validation for '%s' -> hits=%s", phrase, hits)
        return hits >= MIN_PIXABAY_HITS
    except Exception:
        logger.exception("Pixabay validation exception for '%s'", phrase)
        return False


def _local_fallback_expansions(scene: str, theme: str, n: int = 4) -> List[str]:
    """
    Create simple local expansions without Groq.
    Use theme tokens and simple combinations.
    """
    out = []
    # theme examples first
    tokens = THEME_TOKENS.get(theme, [])
    for t in tokens:
        out.append(f"{t} {scene}".strip())
    # split scene tokens and combine
    parts = [p for p in scene.split() if len(p) > 2]
    if parts:
        out.append(" ".join(parts))
        if len(parts) >= 2:
            out.append(f"{parts[0]} {parts[-1]}")
            out.append(f"{parts[-1]} {parts[0]}")
    # dedupe and trim to n
    seen = set()
    res = []
    for v in out:
        v = " ".join(v.split())
        if v and v not in seen:
            seen.add(v)
            res.append(v)
    if not res:
        res = [scene]
    return res[:n]


def expand_scene(scene: str, theme: str = "motivational", jobdir: Optional[Path] = None,
                 validate_pixabay: bool = True) -> str:
    """
    Expand a single scene into the best single search phrase.
    - Uses Groq to generate candidates (CANDIDATES_PER_SCENE)
    - Validates candidates with Pixabay (if PIXABAY_KEY) and retries GROQ if none validate
    - Falls back to rule-based expansions if GROQ unavailable or all retries fail
    Returns a single phrase (string).
    """
    scene = (scene or "").strip()
    theme = (theme or "motivational").strip().lower()
    if not scene:
        logger.warning("Empty scene provided; returning theme token")
        local = THEME_TOKENS.get(theme, ["cinematic landscape"])
        return local[0]

    # 1) Attempt Groq-based expansion and validation (multi-pass)
    if GROQ_KEY:
        for attempt in range(GROQ_RETRIES + 1):
            candidates = _call_groq_generate_candidates(scene, theme, CANDIDATES_PER_SCENE)
            if not candidates:
                logger.debug("Groq returned no candidates on attempt %d for '%s'", attempt, scene)
                continue
            # validate candidates (prefer validated)
            valid_candidates = []
            for c in candidates:
                ok = _pixabay_validate_phrase(c) if validate_pixabay else True
                logger.debug("Candidate '%s' validate=%s", c, ok)
                if ok:
                    valid_candidates.append(c)
            if valid_candidates:
                logger.info("Using validated Groq candidate for '%s': %s", scene, valid_candidates[0])
                return valid_candidates[0]
            else:
                logger.info("No Groq candidates validated on attempt %d for '%s'; retrying...", attempt, scene)
                # refine prompt: ask Groq to be more visual and include theme
                time.sleep(0.5)
        logger.warning("Groq multi-pass failed to produce validated phrase for '%s'", scene)

    # 2) Local fallback expansions (always available)
    local_candidates = _local_fallback_expansions(scene, theme, n=CANDIDATES_PER_SCENE)
    # validate local candidates if possible
    for c in local_candidates:
        ok = _pixabay_validate_phrase(c) if validate_pixabay else True
        if ok:
            logger.info("Using local validated candidate for '%s': %s", scene, c)
            return c

    # 3) As ultimate fallback, return the first local candidate or raw scene (trimmed)
    logger.warning("Falling back to first local candidate or raw scene for '%s'", scene)
    return local_candidates[0] if local_candidates else scene


def expand_scenes(scenes: List[str], theme: str = "motivational", jobdir: Optional[Path] = None,
                  validate_pixabay: bool = True) -> List[str]:
    """
    Expand list of scenes into theme-aware visual search phrases.
    Saves expanded list to jobdir/scenes_expanded.json if jobdir provided.
    Ensures at least 4 phrases (duplicates avoided) for better visuals.
    """
    logger.info("Expanding %d scenes with theme=%s", len(scenes or []), theme)
    out = []
    seen = set()

    # If no scenes passed, provide theme tokens as base
    if not scenes:
        default_tokens = THEME_TOKENS.get(theme, ["cinematic landscape"])
        scenes = default_tokens[:]

    for s in scenes:
        try:
            phrase = expand_scene(s, theme, jobdir=jobdir, validate_pixabay=validate_pixabay)
        except Exception:
            logger.exception("expand_scene failed for '%s'; using raw", s)
            phrase = s
        # dedupe
        p = phrase.strip()
        if p and p not in seen:
            seen.add(p)
            out.append(p)

    # ensure min count (4)
    MIN_SCENES = 4
    if len(out) < MIN_SCENES:
        logger.info("Less than %d expanded scenes produced (%d); augmenting with theme tokens", MIN_SCENES, len(out))
        extras = THEME_TOKENS.get(theme, [])
        for ex in extras:
            if ex not in seen:
                seen.add(ex)
                out.append(ex)
            if len(out) >= MIN_SCENES:
                break

    # trim duplicates and cap (6)
    MAX_SCENES = 6
    final = out[:MAX_SCENES]

    # save to jobdir if requested
    if jobdir:
        try:
            jobdir = Path(jobdir)
            jobdir.mkdir(parents=True, exist_ok=True)
            out_file = jobdir / "scenes_expanded.json"
            with open(out_file, "w", encoding="utf-8") as fh:
                json.dump({"theme": theme, "original": scenes, "expanded": final}, fh, indent=2, ensure_ascii=False)
            logger.info("Saved expanded scenes to %s", out_file)
        except Exception:
            logger.exception("Failed to save expanded scenes to jobdir %s", jobdir)

    logger.info("Expanded scenes ready (count=%d)", len(final))
    return final


# Backwards-compatible small helper used by other modules expecting a single phrase
def enhance_scene(scene: str) -> str:
    """
    Back-compat helper used in earlier code that only passed a scene string.
    This will default to 'motivational' theme and no jobdir validation.
    Note: fetch_clips now calls expand_scene(scene, theme=...) — but keep this for safety.
    """
    try:
        return expand_scene(scene, theme="motivational", jobdir=None, validate_pixabay=False)
    except Exception:
        logger.exception("enhance_scene fallback used for '%s'", scene)
        return scene
