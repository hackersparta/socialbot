#!/usr/bin/env python3
"""
generate_voice.py

Loads story.json from a given job directory, picks a Kokoro voice, generates audio,
and writes voice.wav into the same job directory.

Usage:
  python generate_voice.py --jobdir jobs/20251116_135500 --voice female
  python generate_voice.py --jobdir jobs/20251116_135500 --voice af_bella
  python generate_voice.py --jobdir jobs/20251116_135500
"""

import os
import sys
import json
import random
import argparse
from pathlib import Path

import numpy as np
import soundfile as sf
from dotenv import load_dotenv

from kokoro_tts import Kokoro
from utils.logger import get_logger

# --- logger ---
LOG = get_logger("generate_voice", "generate_voice.log")

# --- Kokoro model paths ---
MODEL_PATH = "/app/kokoro_models/kokoro-v1.0.int8.onnx"
VOICES_PATH = "/app/kokoro_models/voices-v1.0.bin"

# --- Gender voice categories ---
FEMALE_PREFIXES = ("af_", "bf_", "ef_", "ff_", "hf_", "if_", "jf_", "pf_", "zf_")
MALE_PREFIXES   = ("am_", "bm_", "em_", "hm_", "im_", "jm_", "pm_", "zm_")


def load_story(jobdir: Path) -> str:
    """Load story.json and return story text."""
    story_file = jobdir / "story.json"
    if not story_file.exists():
        LOG.error("story.json not found in %s", jobdir)
        raise FileNotFoundError(f"story.json not found in {jobdir}")
    with open(story_file, "r", encoding="utf-8") as f:
        data = json.load(f)
    story_text = data.get("story", "")
    LOG.info("Loaded story text (%d chars)", len(story_text))
    return story_text


def pick_random_voice(model: Kokoro, gender: str) -> str:
    """Pick a random voice based on gender category."""
    all_voices = model.get_voices()

    if gender == "female":
        filtered = [v for v in all_voices if v.startswith(FEMALE_PREFIXES)]
    else:
        filtered = [v for v in all_voices if v.startswith(MALE_PREFIXES)]

    if not filtered:
        LOG.warning("No voices found for gender=%s, using af_bella fallback", gender)
        return "af_bella"

    choice = random.choice(filtered)
    LOG.info("Random selected %s voice: %s", gender, choice)
    return choice


def resolve_voice(model: Kokoro, requested: str | None) -> str:
    """
    Determine which voice to use:
      - exact match if passed
      - male/female category → random pick
      - default: female random
    """
    all_voices = set(model.get_voices())

    if requested is None:
        LOG.info("No voice requested → default to random female")
        return pick_random_voice(model, "female")

    req = requested.strip().lower()

    # Gender-based shortcut
    if req in ("male", "m"):
        return pick_random_voice(model, "male")
    if req in ("female", "f"):
        return pick_random_voice(model, "female")

    # Exact voice name
    if requested in all_voices:
        LOG.info("Using exact requested voice: %s", requested)
        return requested

    LOG.warning("Requested voice '%s' not found → using random female", requested)
    return pick_random_voice(model, "female")


def generate_voice(jobdir: Path, voice: str | None):
    """Read story.json, generate voice.wav into jobdir."""
    LOG.info("Starting voice generation for jobdir=%s", jobdir)

    story_text = load_story(jobdir)

    # load Kokoro model
    LOG.info("Loading Kokoro model...")
    model = Kokoro(model_path=MODEL_PATH, voices_path=VOICES_PATH)

    # Determine voice style
    voice_chosen = resolve_voice(model, voice)
    LOG.info("Final voice chosen: %s", voice_chosen)

    # TTS
    LOG.info("Generating audio...")
    audio, sr = model.create(story_text, voice=voice_chosen)

    out_path = jobdir / "voice.wav"
    sf.write(out_path, audio, sr)
    LOG.info("Saved voice audio: %s (len=%ds)", out_path, len(audio)/sr)

    return out_path


# --- CLI ---
def _cli():
    p = argparse.ArgumentParser()
    p.add_argument("--jobdir", "-j", required=True, help="Job directory containing story.json")
    p.add_argument("--voice", "-v", default=None,
                   help="Voice name or gender (male/female). Example: af_bella, male, female")
    args = p.parse_args()

    jobdir = Path(args.jobdir)
    if not jobdir.exists():
        LOG.error("Jobdir '%s' does not exist", jobdir)
        sys.exit(1)

    try:
        path = generate_voice(jobdir, args.voice)
        print(str(path.resolve()))
    except Exception as e:
        LOG.exception("Voice generation failed: %s", e)
        sys.exit(2)


if __name__ == "__main__":
    _cli()
