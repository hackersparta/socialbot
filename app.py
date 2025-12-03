#!/usr/bin/env python3
"""
app.py — UI-compatible multi-step API (implements endpoints expected by index.html)

Endpoints:
- POST /api/create_job        -> create job + generate_story (accepts full set of fields)
- POST /api/generate_voice    -> generate voice.wav for job
- POST /api/generate_subtitles-> generate subtitles.json (uses voice if present)
- POST /api/fetch_clips       -> fetch clips for subtitles
- POST /api/assemble          -> assemble final_video.mp4
- GET  /api/job_status/<jobid>
- GET  /api/files/<jobid>/<filename>  -> file download/preview
- GET  /api/voices            -> list sample voices
- GET  /api/sample_voice/<voice> -> serve sample voice file
- GET  /api/list_jobs         -> list jobs
"""
from __future__ import annotations
import os
import json
import uuid
import shlex
import subprocess
from pathlib import Path
from datetime import datetime
from typing import Dict, Any, List

from flask import Flask, request, jsonify, send_file

BASE_DIR = Path.cwd()
JOBS_DIR = BASE_DIR / "jobs"
SCRIPTS = {
    "generate_story": BASE_DIR / "generate_story.py",
    "generate_voice": BASE_DIR / "generate_voice.py",
    "generate_subtitles": BASE_DIR / "generate_subtitles.py",
    "fetch_clips": BASE_DIR / "fetch_clips.py",
    "assemble_video": BASE_DIR / "assemble_video.py",
}

JOBS_DIR.mkdir(exist_ok=True)

app = Flask(__name__, static_folder="static_ui", static_url_path="")


# CORS for dev
@app.after_request
def add_cors(resp):
    resp.headers["Access-Control-Allow-Origin"] = "*"
    resp.headers["Access-Control-Allow-Methods"] = "GET,POST,OPTIONS"
    resp.headers["Access-Control-Allow-Headers"] = "Content-Type,Authorization"
    return resp


def run_script(cmd: str, timeout: int = 1800) -> Dict[str, Any]:
    try:
        proc = subprocess.run(shlex.split(cmd), stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=timeout)
        out = proc.stdout.decode("utf-8", errors="ignore")
        err = proc.stderr.decode("utf-8", errors="ignore")
        return {"returncode": proc.returncode, "stdout": out, "stderr": err}
    except subprocess.TimeoutExpired:
        return {"returncode": -1, "stdout": "", "stderr": f"timeout after {timeout}s"}
    except Exception as e:
        return {"returncode": -2, "stdout": "", "stderr": str(e)}


def create_job_id() -> str:
    ts = datetime.utcnow().strftime("%Y%m%d_%H%M%S")
    uid = uuid.uuid4().hex[:6]
    return f"{ts}_{uid}"


def job_path(job_id: str) -> Path:
    safe = job_id.replace("/", "").replace("..", "")
    return JOBS_DIR / safe


@app.route("/api/create_job", methods=["POST"])
def api_create_job():
    """
    Create job + generate story (accepts detailed fields)
    Body JSON:
    {
      "main_theme": "product",
      "sub_theme": "mobile",              # optional
      "custom_sub_theme": "Samsung S24",  # optional (overrides dropdown)
      "extra_prompt": "...",
      "language": "english",
      "length_mode": "medium",
      "visuals_per_scene": 8,
      "trending_mode": false,
      "job_id": optional
    }
    """
    data = request.get_json() or {}
    main_theme = data.get("main_theme", data.get("theme", "motivational"))
    sub_theme = data.get("sub_theme")
    custom_sub = data.get("custom_sub_theme")
    if custom_sub:
        sub_theme = custom_sub
    extra_prompt = data.get("extra_prompt", "")
    language = data.get("language", "english")
    length_mode = data.get("length_mode", "medium")
    visuals = int(data.get("visuals_per_scene", 8))
    trending_mode = bool(data.get("trending_mode", False))
    provided_job = data.get("job_id")

    job_id = provided_job if provided_job else create_job_id()
    jobdir = job_path(job_id)
    jobdir.mkdir(parents=True, exist_ok=True)

    # call generate_story script
    cmd = f'python "{SCRIPTS["generate_story"]}" --theme "{main_theme}"'
    if sub_theme:
        cmd += f' --sub "{sub_theme}"'
    if extra_prompt:
        cmd += f' --extra "{extra_prompt}"'
    cmd += f' --jobdir "{jobdir}" --language "{language}" --length "{length_mode}" --visuals {visuals}'
    if trending_mode:
        cmd += " --trending"

    result = run_script(cmd, timeout=900)
    resp = {"job_id": job_id, "job_path": str(jobdir), "generate_story": result}
    return jsonify(resp)


@app.route("/api/generate_voice", methods=["POST"])
def api_generate_voice():
    """
    Body: { "job_id": "<id>", "voice": optional_voice_name }
    """
    data = request.get_json() or {}
    job_id = data.get("job_id")
    voice = data.get("voice")
    if not job_id:
        return jsonify({"error": "job_id required"}), 400
    jobdir = job_path(job_id)
    if not jobdir.exists():
        return jsonify({"error": "job not found"}), 404

    extra = ""
    if voice:
        extra += f' --voice "{voice}"'
    cmd = f'python "{SCRIPTS["generate_voice"]}" --jobdir "{jobdir}"{extra}'
    result = run_script(cmd, timeout=1200)
    return jsonify({"job_id": job_id, "generate_voice": result})


@app.route("/api/generate_subtitles", methods=["POST"])
def api_generate_subtitles():
    """
    Body: { "job_id": "<id>", "mode": "auto"|"force_estimate", "pacing": "normal"|"fast"|"slow" }
    """
    data = request.get_json() or {}
    job_id = data.get("job_id")
    mode = data.get("mode", "auto")
    pacing = data.get("pacing", "normal")
    if not job_id:
        return jsonify({"error": "job_id required"}), 400
    jobdir = job_path(job_id)
    if not jobdir.exists():
        return jsonify({"error": "job not found"}), 404

    cmd = f'python "{SCRIPTS["generate_subtitles"]}" --jobdir "{jobdir}" --mode "{mode}" --pacing "{pacing}"'
    result = run_script(cmd, timeout=600)
    return jsonify({"job_id": job_id, "generate_subtitles": result})


@app.route("/api/fetch_clips", methods=["POST"])
def api_fetch_clips():
    data = request.get_json() or {}
    job_id = data.get("job_id")
    if not job_id:
        return jsonify({"error": "job_id required"}), 400
    jobdir = job_path(job_id)
    if not jobdir.exists():
        return jsonify({"error": "job not found"}), 404

    cmd = f'python "{SCRIPTS["fetch_clips"]}" --jobdir "{jobdir}"'
    result = run_script(cmd, timeout=3600)
    return jsonify({"job_id": job_id, "fetch_clips": result})


@app.route("/api/assemble", methods=["POST"])
def api_assemble():
    data = request.get_json() or {}
    job_id = data.get("job_id")
    if not job_id:
        return jsonify({"error": "job_id required"}), 400
    jobdir = job_path(job_id)
    if not jobdir.exists():
        return jsonify({"error": "job not found"}), 404

    cmd = f'python "{SCRIPTS["assemble_video"]}" --jobdir "{jobdir}"'
    result = run_script(cmd, timeout=3600)
    return jsonify({"job_id": job_id, "assemble": result})


@app.route("/api/job_status/<job_id>", methods=["GET"])
def api_job_status(job_id: str):
    jobdir = job_path(job_id)
    if not jobdir.exists():
        return jsonify({"error": "job not found"}), 404
    story = (jobdir / "story.json").exists()
    voice = (jobdir / "voice.wav").exists()
    subs = (jobdir / "subtitles.json").exists()
    clips = sorted([p.name for p in (jobdir / "clips").glob("*.mp4")]) if (jobdir / "clips").exists() else []
    final = (jobdir / "final_video.mp4").exists()
    return jsonify({
        "job_id": job_id,
        "job_path": str(jobdir),
        "story": story,
        "voice": voice,
        "subtitles": subs,
        "clips": clips,
        "final": final
    })


@app.route("/api/files/<job_id>/<path:filename>", methods=["GET"])
def api_files(job_id: str, filename: str):
    jobdir = job_path(job_id)
    filep = jobdir / filename
    if not filep.exists():
        return jsonify({"error": "file not found", "path": str(filep)}), 404
    return send_file(str(filep), as_attachment=False)


@app.route("/api/voices", methods=["GET"])
def api_voices():
    sv_dir = BASE_DIR / "sample_voices"
    voices = []
    if sv_dir.exists():
        for f in sv_dir.iterdir():
            if f.is_file() and f.suffix.lower() in [".wav", ".mp3", ".ogg"]:
                voices.append(f.name)
    return jsonify({"voices": voices})


@app.route("/api/sample_voice/<voice>", methods=["GET"])
def api_sample_voice(voice: str):
    sv_dir = BASE_DIR / "sample_voices"
    filep = sv_dir / voice
    if not filep.exists():
        return jsonify({"error": "sample voice not found"}), 404
    return send_file(str(filep), as_attachment=False)


@app.route("/api/list_jobs", methods=["GET"])
def api_list_jobs():
    out = []
    for jd in sorted(JOBS_DIR.iterdir(), reverse=True):
        if jd.is_dir():
            out.append({
                "job_id": jd.name,
                "created": jd.stat().st_mtime,
                "path": str(jd)
            })
    return jsonify({"jobs": out})


@app.route("/")
def root():
    return app.send_static_file("index.html")



if __name__ == "__main__":
    print("Starting app on http://0.0.0.0:5000")
    app.run(host="0.0.0.0", port=5000, debug=False)
