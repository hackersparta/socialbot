#!/usr/bin/env python3
"""
generate_story.py — Advanced story + visuals generator

Features:
- Accepts: main_theme, sub_theme (optional), extra_prompt (optional),
  trending_mode (bool), language (e.g. "english", "hindi"), length_mode ("short","medium","long"),
  visuals_per_scene (int)
- Produces story JSON saved to jobs/<id>/story.json with fields:
  { story, scenes, title, cta, visuals, main_theme, sub_theme, language, length_mode, trending_mode, raw_model_response, created_at }
- visuals: mapping scene -> list of portrait-oriented stock-search queries (N queries per scene)
- Uses GROQ_KEY from .env (OpenAI-compatible Groq endpoint)
- Graceful fallback if Groq fails
"""

from __future__ import annotations
import os
import sys
import json
import time
import argparse
import logging
import re
from datetime import datetime
from pathlib import Path
from typing import Dict, Any, List, Optional

import requests
from dotenv import load_dotenv

# load .env early
load_dotenv()

# ---- config ----
GROQ_CHAT_URL = "https://api.groq.com/openai/v1/chat/completions"
DEFAULT_MODEL = "llama-3.1-8b-instant"
JOB_BASE_DIR = Path("jobs")
LOG = logging.getLogger("generate_story")
logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")

# ---- helper funcs ----
def make_job_dir(jobdir: Optional[str] = None) -> Path:
    if jobdir:
        path = Path(jobdir)
    else:
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        path = JOB_BASE_DIR / ts
    path.mkdir(parents=True, exist_ok=True)
    LOG.info("Job directory: %s", path.resolve())
    return path


def save_json(obj: dict, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)
    LOG.info("Saved JSON -> %s", path)


def extract_json_from_text(txt: str) -> dict:
    """
    Safely extract the first JSON object from a text string without using regex recursion.
    Works with incomplete or extra text around JSON.
    Returns {} or minimal JSON if nothing found.
    """
    if not txt:
        return {"story": "", "scenes": []}

    txt = txt.strip()

    # If already pure JSON
    try:
        return json.loads(txt)
    except:
        pass

    # Try to locate first JSON object using bracket balancing
    start = txt.find("{")
    if start == -1:
        return {"story": txt, "scenes": []}

    brace_count = 0
    for i in range(start, len(txt)):
        if txt[i] == "{":
            brace_count += 1
        elif txt[i] == "}":
            brace_count -= 1

        if brace_count == 0:
            candidate = txt[start:i+1]
            try:
                return json.loads(candidate)
            except:
                break

    # If all fails, return fallback with entire content
    return {"story": txt, "scenes": []}



def call_groq(prompt: str, model: str = DEFAULT_MODEL, max_retries: int = 2, timeout: int = 30) -> Dict[str, Any]:
    """
    Call Groq/OpenAI-compatible chat completions and return parsed JSON (or raw content as fallback).
    """
    api_key = os.getenv("GROQ_KEY")
    if not api_key:
        raise RuntimeError("GROQ_KEY environment variable not set.")

    headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0.25,
        "max_tokens": 900,
    }

    for attempt in range(1, max_retries + 2):
        LOG.info("Calling Groq (model=%s) attempt %d", model, attempt)
        try:
            r = requests.post(GROQ_CHAT_URL, headers=headers, json=payload, timeout=timeout)
        except Exception as e:
            LOG.warning("HTTP error calling Groq: %s", e)
            if attempt <= max_retries:
                time.sleep(1 + attempt)
                continue
            raise
        LOG.debug("Groq status=%s text=%s", r.status_code, (r.text or "")[:400])
        if r.status_code != 200:
            LOG.warning("Groq returned status %s: %s", r.status_code, r.text[:400])
            if attempt <= max_retries:
                time.sleep(1 + attempt * 1.5)
                continue
            r.raise_for_status()

        try:
            data = r.json()
            # try to extract the assistant content
            assistant_content = data.get("choices", [])[0].get("message", {}).get("content") or data.get("choices", [])[0].get("text")
            if not assistant_content:
                return data
            parsed = extract_json_from_text(assistant_content)
            LOG.info("Parsed JSON from Groq.")
            return parsed
        except Exception as e:
            LOG.exception("Failed to parse Groq response: %s", e)
            if attempt <= max_retries:
                time.sleep(1 + attempt)
                continue
            raise

    raise RuntimeError("Groq call failed after retries")


# ---- prompt builder (dynamic, multi-layer) ----
def build_prompt(
    main_theme: str,
    sub_theme: Optional[str] = None,
    extra_prompt: Optional[str] = None,
    language: str = "english",
    length_mode: str = "medium",
    visuals_per_scene: int = 8,
    trending_mode: bool = False,
) -> str:
    """
    Build a flexible prompt that instructs the model to return a structured JSON.
    - main_theme: product/facts/quotes/news/meme/horror/motivational/local/educational/fitness/food/travel/etc.
    - sub_theme: optional narrower category (mobile, tv, space, love, crypto ...)
    - extra_prompt: user-specified text to influence output
    - language: output language (affects story & title; visual queries remain in English to help stock search)
    - length_mode: 'short'|'medium'|'long' — controls story length
    - visuals_per_scene: target number of visual queries per scene (8-12 recommended)
    - trending_mode: if True, model should pick a trending topic inside the theme if sub_theme is not provided
    """

    # normalize
    mt = (main_theme or "general").strip().lower()
    st = (sub_theme or "").strip()
    extra = (extra_prompt or "").strip()
    lang = (language or "english").strip().lower()
    lm = (length_mode or "medium").strip().lower()
    vcount = int(visuals_per_scene or 8)
    trending_text = "If sub_theme is not provided, choose a relevant trending topic in this theme." if trending_mode else "If sub_theme is not provided, choose a sensible example within this theme."

    # story length guide
    if lm == "short":
        words_hint = "approx 30-50 words (short 15-25s when spoken)."
    elif lm == "long":
        words_hint = "approx 120-180 words (long 40-60s when spoken)."
    else:
        words_hint = "approx 60-110 words (medium ~25-40s when spoken)."

    # base instruction
    base = (
        f"You are an expert creator of short-form social video scripts and visual search queries.\n\n"
        f"Output MUST be valid JSON ONLY (no additional commentary) matching the schema described below.\n\n"
        f"Main theme: {mt}\n"
    )

    if st:
        base += f"Sub-theme: {st}\n"
    else:
        base += f"{trending_text}\n"

    if extra:
        base += f"User instruction: {extra}\n"

    base += f"Output language for story/title/cta: {lang}.\n"
    base += f"Story length guidance: {words_hint}\n\n"

    # describe desired JSON schema & constraints
    schema = (
        "Return JSON exactly like:\n"
        "{\n"
        '  "story": \"<string>\",\n'
        '  "scenes": [\"scene1\",\"scene2\",\"scene3\"],\n'
        '  "title": \"<short title>\",\n'
        '  "cta": \"<optional call to action>\",\n'
        '  "visuals": { \"scene1\": [\"query1\",\"query2\",...], \"scene2\": [...] },\n'
        '  "main_theme": \"<main theme>\",\n'
        '  "sub_theme": \"<sub theme or chosen topic>\",\n'
        '  "language": \"<language>\",\n'
        '  "length_mode": \"short|medium|long\",\n'
        '  "trending_mode": true|false\n'
        "}\n\n"
    )

    # explain visuals constraints
    visuals_hint = (
        f"For each scene keyword, produce {vcount} portrait-oriented stock-footage search queries (short phrases 3-10 words) "
        "that are very visual, include subject, action, and framing (e.g., 'hands unboxing small tech gadget on table closeup'). "
        "Prioritize queries that work well in vertical (9:16) format and are likely to exist on common stock libraries. "
        "Do not include commas inside queries; keep them short and search-engine friendly.\n\n"
    )

    # theme-specific instructions (no single-product hardcoding; instead use sub_theme or trending selection)
    theme_notes = ""
    if mt in ("product", "affiliate", "review"):
        theme_notes = (
            "This is a PRODUCT REVIEW / AFFILIATE script. If sub_theme is provided, treat it as the product category (e.g., 'mobile', 'tv', 'earbuds'). "
            "If sub_theme is a specific product name (e.g., 'Samsung S24'), include product-specific details in the story. "
            "Visuals should prioritize hands, unboxing, closeups, product-in-use, charging/plugging, and lifestyle context.\n\n"
        )
    elif mt in ("facts", "tech", "techfacts", "educational"):
        theme_notes = (
            "This is a FACTS/TECH/EDUCATIONAL script. Produce concise factual sentences that can be displayed as captions. "
            "Visuals should favor clean b-roll, closeups of devices, animated infographic-style backgrounds, or relevant real-world footage.\n\n"
        )
    elif mt in ("quote", "quotes"):
        theme_notes = (
            "This is a QUOTE script. Produce an impactful quote and a short context sentence. Visuals should be cinematic backgrounds suitable for large text overlay.\n\n"
        )
    elif mt in ("news", "headlines"):
        theme_notes = (
            "This is a NEWS/HIGHLIGHTS script. Produce tight factual lines and context. Visuals should be topical b-roll, newsroom cutaways, or relevant charts.\n\n"
        )
    elif mt in ("meme", "comedy", "funny"):
        theme_notes = (
            "This is a MEME/COMEDY script. Tone should be punchy and short. Visuals should be reaction faces, quick comedic clips, or memeable imagery.\n\n"
        )
    elif mt in ("horror", "scary", "spooky"):
        theme_notes = (
            "This is a HORROR script. Tone should be ominous. Visuals should be low-light, foggy, shadowy closeups, and slow-motion creepy shots.\n\n"
        )
    elif mt in ("motivational", "inspiration", "business"):
        theme_notes = (
            "This is a MOTIVATIONAL/INSPIRATIONAL script. Tone should be uplifting and direct. Visuals should be cinematic: dawn light, achievements, people training, slow-motion wins.\n\n"
        )
    else:
        theme_notes = "General guidance: make story and visuals coherent and tailored to the theme/sub-theme.\n\n"

    # assemble full prompt
    prompt = base + theme_notes + visuals_hint + schema
    return prompt


# ---- secondary expansion fallback: produce visuals when model fails to provide enough ----
def fallback_visuals_for_scene(scene: str, main_theme: str, sub_theme: Optional[str], n: int) -> List[str]:
    """
    Quick heuristic fallback that generates N simple queries per scene.
    These are generic and portrait-friendly.
    """
    s = scene.strip()
    base_targets = [
        f"{s} closeup portrait",
        f"{s} hands-on product closeup",
        f"{s} product on table shallow depth",
        f"{s} handheld closeup people",
        f"{s} side angle closeup portrait",
        f"{s} macro detail shot",
        f"{s} slow motion closeup portrait",
        f"{s} minimal background product closeup",
        f"{s} lifestyle scene handheld portrait",
        f"{s} action closeup portrait",
    ]
    # mix product/subtheme tokens if available
    if sub_theme:
        base_targets = [f"{sub_theme} {t}" for t in base_targets]
    # dedupe and return top-n
    res = []
    for q in base_targets:
        q = " ".join(q.split())
        if q not in res:
            res.append(q)
        if len(res) >= n:
            break
    return res[:n]


# ---- main function ----
def generate_story_job(
    main_theme: str = "motivational",
    sub_theme: Optional[str] = None,
    extra_prompt: Optional[str] = None,
    jobdir: Optional[str] = None,
    model: str = DEFAULT_MODEL,
    language: str = "english",
    length_mode: str = "medium",
    visuals_per_scene: int = 8,
    trending_mode: bool = False,
) -> Path:
    """
    Create job directory, call model and write story.json. Returns the jobdir path.
    """
    job_path = make_job_dir(jobdir)
    LOG.info("Generating story (theme=%s sub_theme=%s language=%s length=%s visuals_per_scene=%d trending=%s)",
             main_theme, sub_theme, language, length_mode, visuals_per_scene, trending_mode)

    prompt = build_prompt(
        main_theme,
        sub_theme=sub_theme,
        extra_prompt=extra_prompt,
        language=language,
        length_mode=length_mode,
        visuals_per_scene=visuals_per_scene,
        trending_mode=trending_mode,
    )

    # Primary generation
    try:
        raw = call_groq(prompt, model=model)
    except Exception as e:
        LOG.exception("Primary Groq call failed: %s", e)
        raw = {}

    # Normalize main outputs (backwards compatible)
    story_text = raw.get("story") or raw.get("text") or raw.get("content") or ""
    scenes = raw.get("scenes") or raw.get("scene") or []
    title = raw.get("title") or ""
    cta = raw.get("cta") or ""
    visuals = raw.get("visuals") or {}

    # If scenes empty -> try to extract keywords from story_text heuristically
    if not scenes and story_text:
        tokens = [t for t in re.split(r"[.?!\n]+", story_text) if t.strip()]
        # take up to 3 short fragments as scenes
        scenes = [s.strip()[:30] for s in tokens[:3]]

    # Secondary expansion: ensure visuals for each scene with requested count
    for s in scenes:
        if visuals.get(s) and isinstance(visuals.get(s), list) and len(visuals[s]) >= 1:
            # keep, but trim/pad to desired count
            vals = [str(x).strip() for x in visuals[s] if str(x).strip()]
            # if fewer than required, we'll expand later
            visuals[s] = vals[:visuals_per_scene]
        else:
            visuals[s] = []

    # If visuals incomplete, try targeted secondary Groq call to expand visuals
    missing = [s for s in scenes if len(visuals.get(s, [])) < visuals_per_scene]
    if missing:
        try:
            LOG.info("Requesting secondary visuals expansion for %d scenes", len(missing))
            # build a targeted prompt that includes story context and asks for per-scene lists
            sc_list = ", ".join([f'"{s}"' for s in scenes])
            secondary_prompt = (
                f"You are a stock-footage query generator. Story (short):\n{story_text}\n\n"
                f"Main theme: {main_theme}\nSub-theme: {sub_theme or 'none'}\n"
                f"Produce a JSON object mapping each scene keyword to an array of {visuals_per_scene} portrait-oriented "
                "stock search queries (3-10 words each). Use scene order: " + sc_list + ".\n"
                "Return ONLY a JSON object.\n"
            )
            secondary_raw = call_groq(secondary_prompt, model=model)
            # merge results
            if isinstance(secondary_raw, dict):
                for k, v in secondary_raw.items():
                    key = k if isinstance(k, str) else str(k)
                    if isinstance(v, list):
                        vals = [str(x).strip() for x in v if str(x).strip()]
                        if key in visuals:
                            # extend, dedupe
                            existing = visuals.get(key, [])
                            for q in vals:
                                if q not in existing:
                                    existing.append(q)
                            visuals[key] = existing[:visuals_per_scene]
                        else:
                            visuals[key] = vals[:visuals_per_scene]
        except Exception:
            LOG.exception("Secondary visuals Groq expansion failed")

    # final fallback per-scene
    for s in scenes:
        need = visuals_per_scene - len(visuals.get(s, []))
        if need > 0:
            # append heuristic fallback queries
            fb = fallback_visuals_for_scene(s, main_theme, sub_theme, need)
            visuals[s].extend([q for q in fb if q not in visuals[s]])
            visuals[s] = visuals[s][:visuals_per_scene]

    # If still no scenes (extremely unlikely), create defaults
    if not scenes:
        scenes = ["scene_one", "scene_two", "scene_three"]
        for s in scenes:
            if not visuals.get(s):
                visuals[s] = fallback_visuals_for_scene(s, main_theme, sub_theme, visuals_per_scene)

    # Build output JSON
    out = {
        "main_theme": main_theme,
        "sub_theme": sub_theme or "",
        "language": language,
        "length_mode": length_mode,
        "trending_mode": bool(trending_mode),
        "model": model,
        "story": story_text,
        "scenes": scenes,
        "title": title,
        "cta": cta,
        "visuals": visuals,
        "raw_model_response": raw,
        "created_at": datetime.utcnow().isoformat() + "Z",
    }

    save_json(out, job_path / "story.json")
    LOG.info("Story + visuals saved to %s", job_path / "story.json")
    return job_path


# ---- CLI ----
def _cli():
    p = argparse.ArgumentParser()
    p.add_argument("--theme", "-t", default="motivational", help="Main theme (product, facts, quotes, meme, horror, motivational, news, etc.)")
    p.add_argument("--sub", "-s", default=None, help="Sub-theme or product (optional). If omitted, trending selection may be used.")
    p.add_argument("--extra", "-e", default=None, help="Extra prompt or instruction (optional)")
    p.add_argument("--jobdir", "-j", default=None, help="Custom job directory (optional)")
    p.add_argument("--model", "-m", default=DEFAULT_MODEL, help="Groq model name")
    p.add_argument("--language", "-l", default="english", help="Output language (english, hindi, etc.)")
    p.add_argument("--length", default="medium", choices=["short", "medium", "long"], help="Desired story length")
    p.add_argument("--visuals", type=int, default=8, help="Number of visual queries per scene (8-12 recommended)")
    p.add_argument("--trending", action="store_true", help="If set, model chooses trending topic automatically when sub_theme not provided")
    args = p.parse_args()

    try:
        job = generate_story_job(
            main_theme=args.theme,
            sub_theme=args.sub,
            extra_prompt=args.extra,
            jobdir=args.jobdir,
            model=args.model,
            language=args.language,
            length_mode=args.length,
            visuals_per_scene=max(4, min(12, args.visuals)),
            trending_mode=args.trending,
        )
        print(str(job.resolve()))
    except Exception as exc:
        LOG.exception("generate_story failed: %s", exc)
        sys.exit(2)


if __name__ == "__main__":
    _cli()
