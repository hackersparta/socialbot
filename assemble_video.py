#!/usr/bin/env python3
"""
assemble_video.py — Portrait assembly with styled bottom-center subtitles + logging

Features:
- Logging to console and jobs/<job_id>/assemble.log
- Accepts subtitle style options via CLI:
    --font, --color, --outline (thin|medium|thick or integer), --box (true/false), --position (bottom|middle|top)
- Reads subtitles.json and clips/clip_<i>.mp4, trims/loops clips to subtitle durations
- Composites audio from voice.wav if present (uses concatenate_audioclips when looping audio)
- Outputs final_video.mp4 in the job dir
"""

from __future__ import annotations
import json
import os
import math
import shlex
import subprocess
import logging
from pathlib import Path
from typing import List, Dict, Any, Optional, Tuple

from moviepy.editor import (
    VideoFileClip, AudioFileClip, TextClip, CompositeVideoClip,
    ColorClip, concatenate_videoclips, concatenate_audioclips
)

# ---------- CONFIG ----------
TARGET_W, TARGET_H = 1080, 1920   # portrait output (9:16)
FPS = 30
TEMP_DIRNAME = "tmp_segments"
BOTTOM_MARGIN = 80  # px from bottom for subtitle box
BOX_ALPHA = 0.55
FONT_DEFAULT = "DejaVu-Sans"  # fallback font
FALLBACK_BG_COLOR = (12, 12, 12)  # very dark background for missing clips

# ---------- Utility: color map ----------
COLOR_MAP = {
    "white": "white",
    "yellow": "yellow",
    "cyan": "cyan",
    "red": "red",
    "orange": "orange",
    "green": "green",
    "neon_blue": "#00d4ff",
    "black": "black"
}

# outline thickness presets
OUTLINE_PRESETS = {
    "thin": 2,
    "medium": 5,
    "thick": 9
}


# ---------- Logging ----------
def setup_logger(jobdir: Path) -> logging.Logger:
    logger = logging.getLogger(f"assemble_{jobdir.name}")
    logger.setLevel(logging.DEBUG)
    if logger.handlers:
        return logger

    # console handler
    ch = logging.StreamHandler()
    ch.setLevel(logging.INFO)
    ch.setFormatter(logging.Formatter("%(asctime)s — %(levelname)s — %(message)s"))

    # file handler
    log_file = jobdir / "assemble.log"
    fh = logging.FileHandler(log_file, encoding="utf-8")
    fh.setLevel(logging.DEBUG)
    fh.setFormatter(logging.Formatter("%(asctime)s — %(levelname)s — %(message)s"))

    logger.addHandler(ch)
    logger.addHandler(fh)
    return logger


# ---------- Helpers ----------
def ensure_dir(p: Path):
    p.mkdir(parents=True, exist_ok=True)


def fit_and_crop_to_portrait(clip: VideoFileClip, target_w=TARGET_W, target_h=TARGET_H) -> VideoFileClip:
    """
    Resize clip to cover the portrait frame and center-crop excess (no stretching).
    """
    clip_w, clip_h = clip.w, clip.h
    clip_aspect = clip_w / clip_h
    target_aspect = target_w / target_h

    if clip_aspect > target_aspect:
        # clip is wider than target: resize by height then crop width
        c = clip.resize(height=target_h)
        x_center = c.w / 2
        c = c.crop(x_center=x_center, width=target_w, height=target_h)
    else:
        # clip is taller or similar: resize by width then crop height
        c = clip.resize(width=target_w)
        y_center = c.h / 2
        c = c.crop(y_center=y_center, width=target_w, height=target_h)

    return c.set_fps(FPS)


def make_subtitle_clip(text: str, w: int = TARGET_W, h: int = TARGET_H,
                       font: str = FONT_DEFAULT, fontsize: Optional[int] = None,
                       color: str = "white", stroke_w: int = 6, box: bool = True,
                       box_alpha: float = BOX_ALPHA, position: str = "bottom",
                       pad: int = 24) -> CompositeVideoClip:
    """
    Create a CompositeVideoClip containing a semi-transparent box (optional) and text (with stroke),
    sized to fit the text. Returns a clip sized (w,h) with transparent background.
    """
    if not fontsize:
        fontsize = max(28, int(h * 0.06))

    # TextClip caption method wraps text nicely
    txt = TextClip(
        text,
        fontsize=fontsize,
        font=font,
        method="caption",
        size=(int(w * 0.9), None),
        align="center",
        color=color,
        stroke_color="black",
        stroke_width=stroke_w
    )
    txt = txt.set_duration(9999)

    txt_w, txt_h = txt.w, txt.h
    box_w = int(txt_w + pad * 2)
    box_h = int(txt_h + pad * 2)

    if box:
        box_clip = ColorClip(size=(box_w, box_h), color=(0, 0, 0)).set_opacity(box_alpha).set_duration(9999)
        shadow = ColorClip(size=(box_w, box_h), color=(0, 0, 0)).set_opacity(0.25).set_duration(9999)
    else:
        # invisible box placeholder
        box_clip = None
        shadow = None

    # positions
    x_center = (w - box_w) // 2
    if position == "bottom":
        y_pos = h - BOTTOM_MARGIN - box_h
    elif position == "middle":
        y_pos = (h - box_h) // 2
    elif position == "top":
        y_pos = BOTTOM_MARGIN
    else:
        y_pos = h - BOTTOM_MARGIN - box_h

    # Compose elements
    layers = []
    if shadow:
        layers.append(shadow.set_pos((x_center + 6, y_pos + 6)).set_duration(9999))
    if box_clip:
        layers.append(box_clip.set_pos((x_center, y_pos)).set_duration(9999))

    # place text over the box with padding
    txt_pos = (x_center + pad, y_pos + (pad // 2))
    layers.append(txt.set_pos(txt_pos).set_duration(9999))

    comp = CompositeVideoClip(layers, size=(w, h))
    return comp


def trim_or_loop_clip(clip: VideoFileClip, duration: float) -> VideoFileClip:
    """
    Ensure clip is exactly `duration` long: trim if longer, loop if shorter.
    """
    if clip.duration >= duration:
        return clip.subclip(0, duration)
    else:
        loops = int(math.ceil(duration / clip.duration))
        seq = [clip] * loops
        comp = concatenate_videoclips(seq).subclip(0, duration)
        return comp


def create_fallback_clip(duration: float, w=TARGET_W, h=TARGET_H) -> VideoFileClip:
    """
    Create a plain background clip with no audio for fallback when no clip found.
    """
    bg = ColorClip(size=(w, h), color=FALLBACK_BG_COLOR).set_duration(duration).set_fps(FPS)
    return bg


# ---------- Main assemble function ----------
def assemble_job(jobdir: Path,
                 font: str = FONT_DEFAULT,
                 color: str = "white",
                 outline: str = "medium",
                 box: bool = True,
                 position: str = "bottom"):
    jobdir = Path(jobdir)
    logger = setup_logger(jobdir)
    logger.info("Assemble started for jobdir=%s", jobdir)

    if not jobdir.exists():
        logger.error("jobdir missing: %s", jobdir)
        raise FileNotFoundError("jobdir missing")

    subs_path = jobdir / "subtitles.json"
    if not subs_path.exists():
        logger.error("subtitles.json missing in %s", jobdir)
        raise FileNotFoundError("subtitles.json missing")

    clips_dir = jobdir / "clips"
    if not clips_dir.exists():
        logger.error("clips directory missing in %s", jobdir)
        raise FileNotFoundError("clips/ missing (run fetch_clips)")

    out_path = jobdir / "final_video.mp4"
    tmp_dir = jobdir / TEMP_DIRNAME
    ensure_dir(tmp_dir)

    # resolve color & stroke
    color_value = COLOR_MAP.get(color.lower(), color)
    stroke_w = OUTLINE_PRESETS.get(outline, None)
    if stroke_w is None:
        # try parse int
        try:
            stroke_w = int(outline)
        except Exception:
            stroke_w = OUTLINE_PRESETS["medium"]

    logger.info("Subtitle style: font=%s color=%s stroke=%s box=%s position=%s", font, color_value, stroke_w, box, position)

    # load subtitles
    try:
        subtitles = json.loads(subs_path.read_text(encoding="utf-8"))
    except Exception as e:
        logger.exception("Failed to read subtitles.json: %s", e)
        raise

    segments: List[VideoFileClip] = []

    for seg in subtitles:
        idx = seg.get("index")
        start = float(seg.get("start", 0.0))
        end = float(seg.get("end", start + 2.0))
        duration = max(0.15, end - start)

        clip_file = clips_dir / f"clip_{idx}.mp4"
        logger.debug("Processing subtitle %s (duration=%.2f) -> clip=%s", idx, duration, clip_file)
        if clip_file.exists():
            try:
                v = VideoFileClip(str(clip_file))
                v = fit_and_crop_to_portrait(v)
                v = trim_or_loop_clip(v, duration)
            except Exception as e:
                logger.exception("Failed to process clip %s: %s", clip_file, e)
                v = create_fallback_clip(duration)
        else:
            logger.warning("Clip missing, using fallback for index %s", idx)
            v = create_fallback_clip(duration)

        # subtitle overlay
        text = seg.get("text", "")
        subtitle_comp = make_subtitle_clip(
            text,
            w=TARGET_W, h=TARGET_H,
            font=font,
            fontsize=max(28, int(TARGET_H * 0.06)),
            color=color_value,
            stroke_w=stroke_w,
            box=box,
            box_alpha=BOX_ALPHA,
            position=position,
            pad=28
        )

        try:
            combined = CompositeVideoClip([v, subtitle_comp.set_start(0)], size=(TARGET_W, TARGET_H)).set_duration(duration)
            # add small crossfade to smooth transitions
            combined = combined.crossfadein(0.12).crossfadeout(0.12)
        except Exception as e:
            logger.exception("Composite creation failed for index %s: %s", idx, e)
            combined = v

        segments.append(combined)

    if not segments:
        logger.error("No segments created")
        raise RuntimeError("No segments created")

    logger.info("Concatenating %d segments", len(segments))
    final = concatenate_videoclips(segments, method="compose")

    # attach audio if present
    voice_file = jobdir / "voice.wav"
    if voice_file.exists():
        try:
            audio = AudioFileClip(str(voice_file))
            logger.info("Found voice.wav (duration=%.2fs), final video duration=%.2fs", audio.duration, final.duration)
            if audio.duration >= final.duration:
                final_audio = audio.subclip(0, final.duration)
            else:
                # loop audio properly
                loops = int(math.ceil(final.duration / audio.duration))
                auds = [audio.set_duration(audio.duration) for _ in range(loops)]
                final_audio = concatenate_audioclips(auds).set_duration(final.duration)
            final = final.set_audio(final_audio)
        except Exception as e:
            logger.exception("Failed to attach audio: %s", e)

    # write final file
    try:
        logger.info("Rendering final video to %s (fps=%d)", out_path, FPS)
        final.write_videofile(str(out_path), fps=FPS, codec="libx264", audio_codec="aac", threads=4, preset="medium")
        logger.info("Final video saved: %s", out_path)
    except Exception as e:
        logger.exception("Render failed: %s", e)
        raise

    return out_path


# ---------- CLI ----------
if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--jobdir", "-j", required=True, help="Job directory")
    p.add_argument("--font", default=FONT_DEFAULT, help="Subtitle font")
    p.add_argument("--color", default="white", help="Subtitle color (name or hex)")
    p.add_argument("--outline", default="medium", help="Outline preset: thin|medium|thick or integer")
    p.add_argument("--box", default="true", help="Show subtitle background box (true/false)")
    p.add_argument("--position", default="bottom", help="Subtitle position: bottom|middle|top")
    args = p.parse_args()

    jobdir = Path(args.jobdir)
    box_flag = str(args.box).lower() in ("1", "true", "yes", "on")
    try:
        assemble_job(jobdir,
                     font=args.font,
                     color=args.color,
                     outline=args.outline,
                     box=box_flag,
                     position=args.position)
    except Exception as e:
        print("Assemble failed:", e)
        raise
