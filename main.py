#!/usr/bin/env python3
"""
main.py – Master Orchestrator

Pipeline:
1) generate_story_job()        → jobs/<id>/story.json
2) generate_voice()            → jobs/<id>/voice.wav
3) generate_subtitles()        → jobs/<id>/subtitles.json
4) fetch_clips_for_job()       → jobs/<id>/clips/*.mp4
5) assemble_from_job()         → jobs/<id>/final_video.mp4

Usage:
  python main.py --theme motivational --voice af_bella
  python main.py --jobdir jobs/test123 --voice male
"""

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import Optional

from utils.logger import get_logger

# pipeline step modules
import generate_story
import generate_voice
import generate_subtitles
import fetch_clips
import assemble_video

LOG = get_logger("pipeline", "pipeline.log")


# ----------------------------------------------------------------------
# Master orchestrator
# ----------------------------------------------------------------------
def run_pipeline(
    theme: str,
    jobdir: Optional[str] = None,
    voice: Optional[str] = None,
):
    """Runs the full 5-step pipeline."""

    LOG.info(f"=== PIPELINE START (theme={theme}, voice={voice}) ===")

    # ---------------------------------------------------
    # STEP 1 – STORY
    # ---------------------------------------------------
    LOG.info("STEP 1: generate_story")
    job_path = generate_story.generate_story_job(theme=theme, jobdir=jobdir)
    LOG.info(f"Story written to {job_path}/story.json")

    # ---------------------------------------------------
    # STEP 2 – VOICE
    # ---------------------------------------------------
    LOG.info("STEP 2: generate_voice")
    try:
        generate_voice.generate_voice(jobdir=job_path, voice=voice or "female")
        LOG.info("Voice generated successfully.")
    except Exception as e:
        LOG.error("generate_voice failed: %s", e)
        raise

    # ---------------------------------------------------
    # STEP 3 – SUBTITLES
    # ---------------------------------------------------
    LOG.info("STEP 3: generate_subtitles")
    try:
        generate_subtitles.generate_subtitles(jobdir=job_path)
        LOG.info("Subtitles generated successfully.")
    except Exception as e:
        LOG.error("generate_subtitles failed: %s", e)
        raise

    # ---------------------------------------------------
    # STEP 4 – CLIPS
    # ---------------------------------------------------
    LOG.info("STEP 4: fetch_clips_for_job")
    try:
        fetch_clips.fetch_clips_for_job(jobdir=job_path)
        LOG.info("Clips downloaded successfully.")
    except Exception as e:
        LOG.error("fetch_clips failed: %s", e)
        raise

    # ---------------------------------------------------
    # STEP 5 – FINAL VIDEO
    # ---------------------------------------------------
    LOG.info("STEP 5: assemble_from_job")
    try:
        final_out = Path(job_path) / "final_video.mp4"
        assemble_video.assemble_from_job(
            jobdir=job_path,
            outpath=final_out
        )
        LOG.info(f"Final video created: {final_out}")
    except Exception as e:
        LOG.error("assemble_video failed: %s", e)
        raise



# ----------------------------------------------------------------------
# CLI ENTRY
# ----------------------------------------------------------------------
def _cli():
    p = argparse.ArgumentParser()
    p.add_argument("--theme", "-t", required=True, help="motivational, product, facts, horror, etc.")
    p.add_argument("--jobdir", "-j", help="Custom job directory")
    p.add_argument("--voice", "-v", default="female", help="Voice category or exact voice (am_adam, af_bella, male, female)")
    args = p.parse_args()

    try:
        run_pipeline(theme=args.theme, jobdir=args.jobdir, voice=args.voice)
    except Exception:
        LOG.exception("Pipeline failed.")
        sys.exit(1)


if __name__ == "__main__":
    _cli()
