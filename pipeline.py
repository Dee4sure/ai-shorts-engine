"""
React Radar Shorts pipeline.

Takes a local video file and produces a finished Short:
  analyse -> commentary (Claude) -> voiceover (OpenAI TTS) -> speed/trim
  -> strip music (Demucs) -> two-pass assembly -> burned captions

Usage:
    python pipeline.py clip.mp4
    python pipeline.py clip.mp4 --out finished.mp4 --keep-temp

Requires ffmpeg and ffprobe on PATH (already installed for the watch skill).
"""

from __future__ import annotations

import argparse
import base64
import functools
import json
import os
import shutil
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path

HERE = Path(__file__).parent
CONFIG_PATH = HERE / "config.json"

# Windows consoles default to cp1252, which turns every em dash in this script's
# progress output into a replacement character. stderr too — sys.exit() messages
# go there.
for _stream in (sys.stdout, sys.stderr):
    if hasattr(_stream, "reconfigure"):
        _stream.reconfigure(encoding="utf-8", errors="replace")

# Everything downstream is written against a 1080x1920 canvas — the caption
# coordinate space, \pos(540), the 86px font, the 120px emoji. Normalising to
# it makes those constants true rather than approximate.
TARGET_W = 1080
TARGET_H = 1920

# Intermediates get re-encoded two or three more times before delivery, so they
# run near-transparent. Every generation of loss is permanent by the last pass.
INTERMEDIATE_V = [
    "-c:v", "libx264", "-preset", "veryfast", "-crf", "15", "-pix_fmt", "yuv420p",
]
# The single encode a viewer actually sees. Worth the slow preset.
DELIVERY_V = [
    "-c:v", "libx264", "-preset", "slow", "-crf", "18", "-pix_fmt", "yuv420p",
    "-profile:v", "high", "-level", "4.1", "-movflags", "+faststart",
]
AUDIO = ["-c:a", "aac", "-b:a", "192k", "-ar", "44100", "-ac", "2"]

# USD per million tokens (input, output), from the Anthropic pricing page.
# Sonnet 5 is on introductory pricing ($2/$10) through 2026-08-31 — these are
# the standard rates, so the printed estimate is a ceiling, not a surprise.
PRICING = {
    "claude-opus-5": (5.00, 25.00),
    "claude-opus-4-8": (5.00, 25.00),
    "claude-sonnet-5": (3.00, 15.00),
    "claude-sonnet-4-6": (3.00, 15.00),
    "claude-haiku-4-5": (1.00, 5.00),
    "claude-fable-5": (10.00, 50.00),
}

# Every Claude call appends here so the run can report what it actually spent.
# Estimating this from frame counts was guesswork; the API reports the truth.
USAGE: list[dict] = []


def record_usage(label: str, model: str, response) -> None:
    """Log one call's token usage for the cost summary."""
    u = getattr(response, "usage", None)
    if u is None:
        return
    USAGE.append({
        "step": label,
        "model": model,
        "input": getattr(u, "input_tokens", 0) or 0,
        "output": getattr(u, "output_tokens", 0) or 0,
    })


def cost_summary() -> str:
    """Per-step token counts and the run's total spend."""
    if not USAGE:
        return "no Claude calls made"

    lines, total = [], 0.0
    for row in USAGE:
        rate_in, rate_out = PRICING.get(row["model"], (5.00, 25.00))
        cost = row["input"] / 1e6 * rate_in + row["output"] / 1e6 * rate_out
        total += cost
        lines.append(
            f"       {row['step']:<12} {row['model']:<18} "
            f"{row['input']:>6} in {row['output']:>6} out   ${cost:.4f}"
        )
    lines.append(f"       {'TOTAL':<12} {'':<18} {'':>6}    {'':>6}      ${total:.4f}")
    return "\n".join(lines)

# The commentary prompt. Edit this to change how the voiceover is written.
COMMENTARY_PROMPT = """\
Create a short and engaging YouTube Shorts commentary script based on a viral video.

Instructions:

Make the script 1 to 2 sentences max.

Keep it fast paced, engaging, and slightly funny.

It should feel like a natural voiceover reaction rather than formal writing.

Add personality or light humor while keeping it simple and clear.

Focus on the most relatable or shocking moment of the video.

Use simple vocabulary that is easy to understand.

Make the hook instant so viewers don't scroll away. make it personal and emotional captivating

Ensure there are no dashes in the text at any time.

Output:

Only provide the script. No explanations.

check the video well"""

# Upload metadata comes from the same call as the script. It has already paid to
# look at the frames, and a title written by something that saw the video beats
# one written from the filename.
METADATA_PROMPT = """\
Also write the YouTube upload metadata for this Short.

title: under 90 characters. If an animal's name is spoken or shown, lead with it \
— the videos that performed best on this channel named the character. No \
clickbait punctuation, no ALL CAPS.

description: two or three sentences. Describe what happens, in a warm and \
natural voice. Do not mention that it is a Short and do not address the \
algorithm.

hashtags: 4 to 6, each starting with #, lowercase, no spaces inside a tag. \
Favour the specific animal and its behaviour over generic tags like #viral."""


# ---------------------------------------------------------------- helpers


def run(cmd: list[str], **kw) -> subprocess.CompletedProcess:
    """Run a command, raising with useful output if it fails."""
    # Decode as UTF-8 with replacement: Windows defaults to cp1252, and the
    # first byte it can't map (Demucs' progress bar) crashed the reader thread.
    proc = subprocess.run(
        cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", **kw
    )
    if proc.returncode != 0:
        raise RuntimeError(
            f"command failed ({proc.returncode}): {' '.join(cmd[:3])}...\n"
            f"{proc.stderr[-2000:]}"
        )
    return proc


# `effort` and the adaptive/disabled thinking config arrived with the 4.6
# generation. Older models — Haiku 4.5, Sonnet 4.5 — reject both outright
# ("This model does not support the effort parameter"), so the knobs have to be
# gated on the model rather than sent unconditionally.
MODERN_MODELS = {
    "claude-fable-5", "claude-mythos-5",
    "claude-opus-5", "claude-opus-4-8", "claude-opus-4-7",
    "claude-opus-4-6", "claude-opus-4-5",
    "claude-sonnet-5", "claude-sonnet-4-6",
}


def thinking_arg(cfg: dict, model: str) -> dict:
    """
    Whether Claude reasons before answering.

    On Claude Opus 5 thinking is ON unless you disable it, and reasoning tokens
    bill at the output rate — which on a $25/M model was most of the per-video
    cost here. None of these three calls need it: picking a window, writing two
    sentences and choosing emoji are all judgement-at-a-glance. Disabling is
    only permitted at effort `high` or below, which is where this pipeline runs.

    Older models have no thinking unless explicitly enabled, so omitting the
    parameter gets the same result without tripping their validation.
    """
    if model not in MODERN_MODELS:
        return {}
    if cfg.get("thinking", False):
        return {"thinking": {"type": "adaptive"}}
    return {"thinking": {"type": "disabled"}}


def effort_arg(cfg: dict, model: str, level: str | None = None) -> dict:
    """The `effort` entry for output_config, omitted on models that reject it."""
    if model not in MODERN_MODELS:
        return {}
    return {"effort": level or cfg.get("effort", "low")}


def load_config() -> dict:
    if not CONFIG_PATH.exists():
        sys.exit(
            f"No config found at {CONFIG_PATH}\n"
            f"Copy config.example.json to config.json and fill in your API keys."
        )
    return json.loads(CONFIG_PATH.read_text(encoding="utf-8"))


def duration_of(path: Path) -> float:
    out = run([
        "ffprobe", "-v", "error",
        "-show_entries", "format=duration",
        "-of", "default=noprint_wrappers=1:nokey=1",
        str(path),
    ]).stdout.strip()
    return float(out)


def dimensions_of(path: Path) -> tuple[int, int]:
    out = run([
        "ffprobe", "-v", "error",
        "-select_streams", "v:0",
        "-show_entries", "stream=width,height",
        "-of", "csv=p=0:s=x",
        str(path),
    ]).stdout.strip()
    w, h = out.split("x")[:2]
    return int(w), int(h)


def require_binaries() -> None:
    for binary in ("ffmpeg", "ffprobe"):
        if shutil.which(binary) is None:
            sys.exit(f"{binary} not found on PATH. Install it before running.")


def pick_window(video: Path, workdir: Path, cfg: dict, target: float) -> tuple[float, float]:
    """
    For a clip too long to fit a Short, find the best `target` seconds.

    Samples frames across the whole thing with their timestamps and asks Claude
    which stretch carries the actual moment. Taking the first N seconds would
    usually cut before the payoff.
    """
    import anthropic

    total = duration_of(video)
    sample_count = cfg.get("window_scan_frames", 12)
    scan_dir = workdir / "scan"
    scan_dir.mkdir(exist_ok=True)

    content: list[dict] = []
    for i in range(sample_count):
        t = total * (0.02 + 0.96 * i / max(sample_count - 1, 1))
        frame = scan_dir / f"s{i:02d}.jpg"
        run([
            "ffmpeg", "-y", "-loglevel", "error",
            "-ss", f"{t:.2f}", "-i", str(video),
            "-frames:v", "1", "-vf", "scale=320:-2", "-q:v", "7",
            str(frame),
        ])
        if not frame.exists():
            continue
        content.append({"type": "text", "text": f"t={t:.1f}s"})
        content.append({
            "type": "image",
            "source": {
                "type": "base64",
                "media_type": "image/jpeg",
                "data": base64.standard_b64encode(frame.read_bytes()).decode(),
            },
        })

    content.append({
        "type": "text",
        "text": (
            f"This video is {total:.0f} seconds long. The frames above are "
            f"labelled with their timestamps.\n\n"
            f"Pick the best {target:.0f} second window for a short-form clip. "
            f"Choose the stretch containing the actual moment — the payoff, the "
            f"reaction, the thing someone would send to a friend. Start slightly "
            f"before it so there is a little build-up.\n\n"
            f"Return start_seconds between 0 and {max(total - target, 0):.0f}."
        ),
    })

    model = cfg.get("claude_model", "claude-sonnet-5")
    client = anthropic.Anthropic(api_key=cfg["anthropic_api_key"])
    response = client.messages.create(
        model=model,
        max_tokens=2000,
        **thinking_arg(cfg, model),
        output_config={
            **effort_arg(cfg, model),
            "format": {
                "type": "json_schema",
                "schema": {
                    "type": "object",
                    "properties": {
                        "start_seconds": {"type": "number"},
                        "reason": {"type": "string"},
                    },
                    "required": ["start_seconds", "reason"],
                    "additionalProperties": False,
                },
            },
        },
        messages=[{"role": "user", "content": content}],
    )
    record_usage("window", model, response)

    if response.stop_reason == "refusal":
        return 0.0, target

    try:
        data = json.loads("".join(b.text for b in response.content if b.type == "text"))
        start = float(data["start_seconds"])
        print(f"     window: {start:.0f}s — {data.get('reason', '')}")
    except (json.JSONDecodeError, KeyError, ValueError, TypeError):
        start = 0.0

    start = max(0.0, min(start, max(total - target, 0.0)))
    return start, target


def has_audio(path: Path) -> bool:
    out = run([
        "ffprobe", "-v", "error", "-select_streams", "a",
        "-show_entries", "stream=index", "-of", "csv=p=0", str(path),
    ]).stdout.strip()
    return bool(out)


def phrase_lines(words: list[dict], gap: float = 0.6) -> list[tuple[float, float, str]]:
    """Group words into phrases, breaking at sentence ends and pauses."""
    lines: list[tuple[float, float, str]] = []
    cur: list[dict] = []
    for w in words:
        if cur and (float(w["start"]) - float(cur[-1]["end"]) > gap):
            lines.append((float(cur[0]["start"]), float(cur[-1]["end"]),
                          " ".join(x["word"].strip() for x in cur)))
            cur = []
        cur.append(w)
        if w["word"].strip()[-1:] in ".?!":
            lines.append((float(cur[0]["start"]), float(cur[-1]["end"]),
                          " ".join(x["word"].strip() for x in cur)))
            cur = []
    if cur:
        lines.append((float(cur[0]["start"]), float(cur[-1]["end"]),
                      " ".join(x["word"].strip() for x in cur)))
    return lines


def safe_cuts(words: list[dict], total: float) -> list[float]:
    """
    Moments where cutting won't chop a word: the middle of every gap between
    words of at least 0.12s, plus the start and end of the clip.
    """
    cuts = [0.0, total]
    for a, b in zip(words, words[1:]):
        a_end, b_start = float(a["end"]), float(b["start"])
        if b_start - a_end >= 0.12:
            cuts.append((a_end + b_start) / 2)
    if words:
        cuts.append(max(0.0, float(words[0]["start"]) - 0.15))
        cuts.append(min(total, float(words[-1]["end"]) + 0.25))
    return sorted(set(round(c, 3) for c in cuts))


def inside_word(t: float, words: list[dict]) -> bool:
    return any(float(w["start"]) + 0.02 < t < float(w["end"]) - 0.02 for w in words)


def snap(t: float, cuts: list[float], words: list[dict], prefer: str) -> float:
    """
    Move a cut point to the nearest safe cut if it would land inside a word.
    Starts prefer moving earlier (keep the first word whole); ends prefer
    moving later (let the last word finish).
    """
    if not inside_word(t, words):
        return t
    if prefer == "earlier":
        options = [c for c in cuts if c <= t] or cuts
        return max(options)
    options = [c for c in cuts if c >= t] or cuts
    return min(options)


def plan_edit(
    video: Path, workdir: Path, cfg: dict, target: float
) -> list[tuple[float, float]]:
    """
    Cut a long clip down to `target` seconds the way an editor would.

    One continuous window loses the setup or the payoff whenever they're far
    apart, and its edges land wherever the clock says, often mid-sentence.
    Instead Claude sees timestamped frames across the whole clip *and* the
    timed transcript, and picks 1-4 pieces in story order. The code then moves
    every cut to a gap between words, so nobody is cut off mid-sentence.

    Returns [(start, end), ...] in source time, in order.
    """
    import anthropic

    total = duration_of(video)
    audio = extract_audio(video, workdir, "edit_source.wav")
    words = transcribe(audio, cfg, word_timestamps=True).get("words", []) if has_audio(video) else []
    lines = phrase_lines(words)
    transcript = "\n".join(f"[{s:.1f}-{e:.1f}] {t}" for s, e, t in lines) or "(no speech)"

    sample_count = cfg.get("edit_scan_frames", 16)
    scan_dir = workdir / "scan"
    scan_dir.mkdir(exist_ok=True)
    content: list[dict] = []
    for i in range(sample_count):
        t = total * (0.02 + 0.96 * i / max(sample_count - 1, 1))
        frame = scan_dir / f"e{i:02d}.jpg"
        run([
            "ffmpeg", "-y", "-loglevel", "error",
            "-ss", f"{t:.2f}", "-i", str(video),
            "-frames:v", "1", "-vf", "scale=288:-2", "-q:v", "8",
            str(frame),
        ])
        if not frame.exists():
            continue
        content.append({"type": "text", "text": f"t={t:.1f}s"})
        content.append({
            "type": "image",
            "source": {
                "type": "base64",
                "media_type": "image/jpeg",
                "data": base64.standard_b64encode(frame.read_bytes()).decode(),
            },
        })

    content.append({
        "type": "text",
        "text": (
            f"You are editing a {total:.0f}s animal clip down to a Short of at most "
            f"{target:.0f}s. Frames above are labelled with timestamps. Timed "
            f"transcript of what is said in the clip:\n{transcript}\n\n"
            "Choose 1 to 4 segments, kept in chronological order, that tell the "
            "story to someone with zero context:\n"
            "- SETUP: who or what this is, only as much as is needed to follow it\n"
            "- BUILD: the moment getting going\n"
            "- PAYOFF: the funniest, sweetest or most surprising beat, and the "
            "reaction to it. Never cut the payoff short.\n"
            "Drop dead air, repetition and anything that doesn't move the story. "
            "Start and end segments at the boundaries of the transcript lines "
            "so no sentence is cut in half. Each segment at least 3 seconds. "
            f"Total of all segments between {min(20, target):.0f} and {target:.0f} "
            "seconds. Prefer fewer, longer segments when one stretch already "
            "works, since every jump costs a little coherence."
        ),
    })

    model = cfg.get("claude_model", "claude-sonnet-5")
    client = anthropic.Anthropic(api_key=cfg["anthropic_api_key"])
    response = client.messages.create(
        model=model,
        max_tokens=3000,
        **thinking_arg(cfg, model),
        output_config={
            **effort_arg(cfg, model),
            "format": {
                "type": "json_schema",
                "schema": {
                    "type": "object",
                    "properties": {
                        "segments": {
                            "type": "array",
                            "items": {
                                "type": "object",
                                "properties": {
                                    "start": {"type": "number"},
                                    "end": {"type": "number"},
                                    "role": {"type": "string"},
                                },
                                "required": ["start", "end", "role"],
                                "additionalProperties": False,
                            },
                        },
                        "story": {"type": "string"},
                    },
                    "required": ["segments", "story"],
                    "additionalProperties": False,
                },
            },
        },
        messages=[{"role": "user", "content": content}],
    )
    record_usage("edit plan", model, response)
    if response.stop_reason == "refusal":
        raise RuntimeError("edit planner declined")

    data = json.loads("".join(b.text for b in response.content if b.type == "text"))
    cuts = safe_cuts(words, total)

    segs: list[tuple[float, float]] = []
    for s in sorted(data["segments"], key=lambda x: float(x["start"]))[:4]:
        start = max(0.0, min(float(s["start"]), total))
        end = max(0.0, min(float(s["end"]), total))
        start, end = snap(start, cuts, words, "earlier"), snap(end, cuts, words, "later")
        if end - start < 1.5:
            continue
        # Overlapping or nearly touching pieces become one — a 0.3s jump just
        # looks like a glitch.
        if segs and start - segs[-1][1] < 0.5:
            segs[-1] = (segs[-1][0], max(segs[-1][1], end))
        else:
            segs.append((start, end))
    if not segs:
        raise RuntimeError("edit planner returned no usable segments")

    # Over budget: shave the setup first (the payoff is the point), then the
    # end of the last piece, always back to a safe cut.
    over = sum(e - s for s, e in segs) - target
    if over > 0.3:
        s0, e0 = segs[0]
        new_s0 = min(s0 + over, e0 - 2.0)
        new_s0 = min([c for c in cuts if c >= new_s0 and c < e0 - 1.5] or [new_s0])
        segs[0] = (new_s0, e0)
        over = sum(e - s for s, e in segs) - target
        if over > 0.3:
            s1, e1 = segs[-1]
            new_e1 = max(e1 - over, s1 + 2.0)
            new_e1 = max([c for c in cuts if c <= new_e1 and c > s1 + 1.5] or [new_e1])
            segs[-1] = (s1, new_e1)

    roles = ", ".join(f"{s['role']}" for s in data["segments"][:4])
    print(f"     edit: {len(segs)} piece(s), {sum(e - s for s, e in segs):.0f}s ({roles})")
    for s, e in segs:
        print(f"       {s:5.1f}s - {e:5.1f}s")
    print(f"     story: {data.get('story', '')}")
    return segs


def prepare_segments(
    video: Path, workdir: Path, segs: list[tuple[float, float]]
) -> Path:
    """
    Join the planned pieces and normalise to 1080x1920 in one encode.

    Each audio piece gets a 40ms fade at both ends: a hard audio cut clicks,
    and a click is what makes a jump cut feel broken rather than deliberate.
    """
    w, h = dimensions_of(video)
    audio = has_audio(video)
    parts, labels = [], []
    for i, (s, e) in enumerate(segs):
        d = e - s
        parts.append(f"[0:v]trim=start={s:.3f}:end={e:.3f},setpts=PTS-STARTPTS[v{i}]")
        labels.append(f"[v{i}]")
        if audio:
            parts.append(
                f"[0:a]atrim=start={s:.3f}:end={e:.3f},asetpts=PTS-STARTPTS,"
                f"afade=t=in:st=0:d=0.04,afade=t=out:st={max(d - 0.04, 0):.3f}:d=0.04[a{i}]"
            )
            labels.append(f"[a{i}]")
    n = len(segs)
    parts.append(f"{''.join(labels)}concat=n={n}:v=1:a={1 if audio else 0}[cv]" + ("[ca]" if audio else ""))
    parts.append(normalize_chain(w, h).replace("[0:v]", "[cv]", 1))

    out = workdir / "prepared.mp4"
    cmd = [
        "ffmpeg", "-y", "-loglevel", "error", "-i", str(video),
        "-filter_complex", ";".join(parts),
        "-map", "[v]",
    ]
    if audio:
        cmd += ["-map", "[ca]"]
    cmd += [*INTERMEDIATE_V, "-r", "30", *AUDIO, str(out)]
    run(cmd)
    return out


def normalize_chain(w: int, h: int) -> str:
    """
    Filter chain that puts any source into a full 1080x1920 frame.

    Source clips arrive at whatever YouTube had — often 360x640. Uploading that
    to Shorts means YouTube re-encodes an already-small picture and the result
    is mush. Scaling up adds no detail, but it stops the delivery encode and the
    burned captions from being resolution-starved, and it makes the caption
    geometry below exact.
    """
    target_ar = TARGET_W / TARGET_H
    src_ar = w / h

    # A plain upscale reads soft. A light unsharp puts the edges back without
    # the halo you get from sharpening hard.
    sharpen = ",unsharp=5:5:0.8:5:5:0.0" if TARGET_H / h >= 1.4 else ""

    if abs(src_ar - target_ar) < 0.01:
        # Already 9:16 — a straight scale, nothing to fill.
        return (
            f"[0:v]scale={TARGET_W}:{TARGET_H}:flags=lanczos{sharpen},"
            f"setsar=1,format=yuv420p[v]"
        )

    # Off-aspect source: fill the gap with a blurred, zoomed copy of the frame
    # rather than black bars. Bars shrink the subject, and legibility is the
    # one thing that separated the videos that converted from the ones that
    # didn't.
    return (
        f"[0:v]split=2[bgsrc][fgsrc];"
        f"[bgsrc]scale={TARGET_W}:{TARGET_H}:force_original_aspect_ratio=increase,"
        f"crop={TARGET_W}:{TARGET_H},gblur=sigma=30,eq=brightness=-0.08[bg];"
        f"[fgsrc]scale={TARGET_W}:{TARGET_H}:force_original_aspect_ratio=decrease:"
        f"flags=lanczos{sharpen},setsar=1[fg];"
        f"[bg][fg]overlay=(W-w)/2:(H-h)/2,setsar=1,format=yuv420p[v]"
    )


def prepare(
    video: Path,
    workdir: Path,
    start: float | None = None,
    length: float | None = None,
) -> Path:
    """
    Trim to the chosen window and normalise to 1080x1920 in a single encode.

    These were two separate passes. Merging them removes a whole generation of
    x264 loss, and the pipeline runs this even when no trim is needed so every
    output lands on the same canvas.
    """
    w, h = dimensions_of(video)
    out = workdir / "prepared.mp4"

    cmd = ["ffmpeg", "-y", "-loglevel", "error"]
    if start is not None:
        cmd += ["-ss", f"{start:.2f}"]
    cmd += ["-i", str(video)]
    if length is not None:
        cmd += ["-t", f"{length:.2f}"]
    cmd += [
        "-filter_complex", normalize_chain(w, h),
        "-map", "[v]", "-map", "0:a?",
        *INTERMEDIATE_V, "-r", "30",
        *AUDIO,
        str(out),
    ]
    run(cmd)
    return out


def trim_tail(video: Path, length: float, workdir: Path) -> Path:
    """Cut the end off. It starts at zero, so a stream copy is exact — no re-encode."""
    out = workdir / "tail_trimmed.mp4"
    run([
        "ffmpeg", "-y", "-loglevel", "error",
        "-i", str(video), "-t", f"{length:.3f}",
        "-c", "copy", "-avoid_negative_ts", "make_zero",
        str(out),
    ])
    return out


def finalize_copy(video: Path, out_path: Path) -> None:
    """Nothing to burn, so nothing to re-encode — just remux for faststart."""
    run([
        "ffmpeg", "-y", "-loglevel", "error",
        "-i", str(video), "-c", "copy", "-movflags", "+faststart",
        str(out_path),
    ])


# ---------------------------------------------------------- 1. analyse


def extract_frames(video: Path, workdir: Path, count: int, width: int = 384) -> list[Path]:
    """
    Pull `count` evenly spaced frames so Claude can actually see the clip.

    Frame width drives most of the per-video cost: image tokens scale with
    pixel area, so 384px costs roughly half what 512px does. 384 is still
    plenty to read a short vertical clip.
    """
    frames_dir = workdir / "frames"
    frames_dir.mkdir(exist_ok=True)
    total = duration_of(video)
    paths: list[Path] = []
    for i in range(count):
        # Sample from 2% to 98% so we skip black first/last frames.
        t = total * (0.02 + 0.96 * i / max(count - 1, 1))
        out = frames_dir / f"frame_{i:02d}.jpg"
        run([
            "ffmpeg", "-y", "-loglevel", "error",
            "-ss", f"{t:.2f}", "-i", str(video),
            "-frames:v", "1", "-vf", f"scale={width}:-2", "-q:v", "5",
            str(out),
        ])
        if out.exists():
            paths.append(out)
    return paths


def extract_audio(video: Path, workdir: Path, name: str = "source_audio.wav") -> Path:
    """Mono 16k wav — what Whisper wants, and what Demucs can work from."""
    out = workdir / name
    run([
        "ffmpeg", "-y", "-loglevel", "error",
        "-i", str(video), "-vn", "-ac", "1", "-ar", "16000",
        str(out),
    ])
    return out


def groq_key(cfg: dict) -> str | None:
    """
    Groq key from config, falling back to the one the `watch` skill already
    uses. Reusing that file means the key lives in exactly one place instead
    of being copied into two.
    """
    if cfg.get("groq_api_key"):
        return cfg["groq_api_key"]
    env_file = Path.home() / ".config" / "watch" / ".env"
    if not env_file.exists():
        return None
    for line in env_file.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line.startswith("GROQ_API_KEY="):
            value = line.split("=", 1)[1].strip().strip('"').strip("'")
            return value or None
    return None


def transcribe(audio: Path, cfg: dict, word_timestamps: bool = False) -> dict:
    """
    Whisper transcript, as the raw verbose_json payload.

    Prefers Groq (cheap, and its API is OpenAI-compatible so the same client
    works); falls back to OpenAI when no Groq key is available.
    """
    from openai import OpenAI

    key = groq_key(cfg) if cfg.get("transcribe_with", "groq") == "groq" else None
    if key:
        client = OpenAI(api_key=key, base_url="https://api.groq.com/openai/v1")
        model = "whisper-large-v3"
    else:
        client = OpenAI(api_key=cfg["openai_api_key"])
        model = "whisper-1"

    kwargs: dict = {"model": model, "response_format": "verbose_json"}
    if word_timestamps:
        kwargs["timestamp_granularities"] = ["word"]

    with audio.open("rb") as fh:
        result = client.audio.transcriptions.create(file=fh, **kwargs)
    payload = result.model_dump()

    # Groq occasionally returns word timings under "segments" only. Flatten so
    # the caption builder sees a consistent shape either way.
    if word_timestamps and not payload.get("words"):
        words: list[dict] = []
        for seg in payload.get("segments") or []:
            words.extend(seg.get("words") or [])
        if words:
            payload["words"] = words
    return payload


# ------------------------------------------------------- 2. commentary


def write_commentary(frames: list[Path], transcript: str, cfg: dict) -> dict:
    """
    Ask Claude for the voiceover script and the upload metadata in one call,
    showing it the actual frames.

    Returns {script, title, description, hashtags}.
    """
    import anthropic

    client = anthropic.Anthropic(api_key=cfg["anthropic_api_key"])

    content: list[dict] = []
    for frame in frames:
        content.append({
            "type": "image",
            "source": {
                "type": "base64",
                "media_type": "image/jpeg",
                "data": base64.standard_b64encode(frame.read_bytes()).decode(),
            },
        })
    content.append({
        "type": "text",
        "text": (
            f"{COMMENTARY_PROMPT}\n\n"
            f"{METADATA_PROMPT}\n\n"
            f"The frames above are sampled in order from the video.\n"
            f"Audio transcript:\n{transcript or '(no speech detected)'}"
        ),
    })

    model = cfg.get("claude_model", "claude-sonnet-5")
    response = client.messages.create(
        model=model,
        max_tokens=2000,
        **thinking_arg(cfg, model),
        output_config={
            **effort_arg(cfg, model),
            "format": {
                "type": "json_schema",
                "schema": {
                    "type": "object",
                    "properties": {
                        "script": {"type": "string"},
                        "title": {"type": "string"},
                        "description": {"type": "string"},
                        "hashtags": {"type": "array", "items": {"type": "string"}},
                    },
                    "required": ["script", "title", "description", "hashtags"],
                    "additionalProperties": False,
                },
            },
        },
        messages=[{"role": "user", "content": content}],
    )
    record_usage("commentary", model, response)

    if response.stop_reason == "refusal":
        raise RuntimeError("Claude declined to write commentary for this clip.")

    raw = "".join(b.text for b in response.content if b.type == "text")
    try:
        data = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise RuntimeError(f"Could not parse Claude's metadata response: {exc}") from exc

    return {
        # The prompt bans dashes; enforce it rather than trusting the model.
        "script": strip_dashes(str(data["script"]).strip()),
        # YouTube rejects titles over 100 chars and any title containing < or >.
        "title": clean_title(str(data["title"])),
        "description": str(data["description"]).strip(),
        "hashtags": clean_hashtags(data.get("hashtags") or []),
    }


def strip_dashes(text: str) -> str:
    return text.replace("—", " ").replace("–", " ").replace(" - ", " ")


def clean_title(title: str) -> str:
    """YouTube rejects titles over 100 characters or containing angle brackets."""
    title = strip_dashes(title).replace("<", "").replace(">", "").strip()
    return title[:97].rstrip() + "..." if len(title) > 100 else title


def clean_hashtags(tags: list) -> list[str]:
    """
    Normalise to `#lowercase` with no inner spaces, de-duplicated, order kept.

    More than about 15 tags makes YouTube ignore all of them, so this caps well
    under that.
    """
    out: list[str] = []
    for tag in tags:
        tag = "#" + "".join(ch for ch in str(tag) if ch.isalnum()).lower()
        if len(tag) > 1 and tag not in out:
            out.append(tag)
    return out[:6]


# -------------------------------------------------------- 3. voiceover


def synthesize(text: str, workdir: Path, cfg: dict) -> Path:
    from openai import OpenAI

    client = OpenAI(api_key=cfg["openai_api_key"])
    out = workdir / "narration_raw.wav"
    with client.audio.speech.with_streaming_response.create(
        model=cfg.get("tts_model", "gpt-4o-mini-tts"),
        voice=cfg.get("tts_voice", "ash"),
        input=text,
        response_format="wav",
    ) as response:
        response.stream_to_file(out)
    return out


def speed_and_trim(narration: Path, workdir: Path, cfg: dict) -> Path:
    """1.2x speed, then strip the long pauses — your CapCut steps, automated."""
    speed = cfg.get("speed", 1.2)
    threshold = cfg.get("silence_threshold_db", -40)
    min_dur = cfg.get("silence_min_duration", 0.25)

    out = workdir / "narration.wav"
    silence_filter = (
        f"silenceremove="
        f"start_periods=1:start_threshold={threshold}dB:start_duration=0.05:"
        f"stop_periods=-1:stop_threshold={threshold}dB:stop_duration={min_dur}"
    )
    run([
        "ffmpeg", "-y", "-loglevel", "error",
        "-i", str(narration),
        "-af", f"atempo={speed},{silence_filter}",
        "-ar", "44100", "-ac", "2",
        str(out),
    ])
    return out


# ----------------------------------------------------- 4. strip music


def strip_music(audio: Path, workdir: Path) -> Path:
    """
    Demucs separates the mix into stems; we keep only the vocal stem.

    This is your 'remove the music, retain only words' step, and it does it
    properly — the music is gone, not ducked. If Demucs isn't installed we
    return the original audio and say so.
    """
    try:
        import demucs.separate  # noqa: F401
    except ImportError:
        print("  demucs not installed — keeping original audio (music intact)")
        return audio

    sep_dir = workdir / "demucs"
    run([
        sys.executable, "-m", "demucs",
        "--two-stems=vocals",
        "-o", str(sep_dir),
        str(audio),
    ])
    # demucs writes <out>/<model>/<track-name>/vocals.wav
    matches = list(sep_dir.rglob("vocals.wav"))
    if not matches:
        print("  demucs produced no vocal stem — keeping original audio")
        return audio
    return matches[0]


# -------------------------------------------------------- 5. assemble


def assemble(
    video: Path,
    narration: Path,
    body_audio: Path,
    workdir: Path,
) -> Path:
    """
    Your two-pass structure:
      Part A — the clip playing silently under the commentary voiceover
      Part B — the clip again from the start, with its own (music-free) audio

    Total length = commentary length + clip length.
    """
    narr_dur = duration_of(narration)

    part_a = workdir / "part_a.mp4"
    run([
        "ffmpeg", "-y", "-loglevel", "error",
        "-i", str(video), "-i", str(narration),
        "-map", "0:v:0", "-map", "1:a:0",
        "-t", f"{narr_dur:.3f}",
        *INTERMEDIATE_V, *AUDIO,
        "-vsync", "cfr", "-r", "30",
        str(part_a),
    ])

    part_b = workdir / "part_b.mp4"
    run([
        "ffmpeg", "-y", "-loglevel", "error",
        "-i", str(video), "-i", str(body_audio),
        "-map", "0:v:0", "-map", "1:a:0",
        *INTERMEDIATE_V, *AUDIO,
        "-vsync", "cfr", "-r", "30",
        "-shortest",
        str(part_b),
    ])

    listing = workdir / "concat.txt"
    listing.write_text(
        f"file '{part_a.as_posix()}'\nfile '{part_b.as_posix()}'\n",
        encoding="utf-8",
    )
    joined = workdir / "assembled.mp4"
    run([
        "ffmpeg", "-y", "-loglevel", "error",
        "-f", "concat", "-safe", "0", "-i", str(listing),
        "-c", "copy",
        str(joined),
    ])
    return joined


def assemble_single(
    video: Path,
    narration: Path,
    body_audio: Path,
    workdir: Path,
    cfg: dict,
) -> Path:
    """
    Single pass: the clip plays once, the voiceover sits on top of its opening,
    and the clip's own sound is ducked under the voice instead of muted.

    Why this exists (Studio, 2026-10-01): the two-pass Shorts lose viewers at
    about the halfway point, which is where the clip restarts. Viewers who have
    just seen the footage leave instead of watching it again. Breakout Shorts
    held 76-85% average viewed; the 55s two-pass ones held 27-47%.

    The clip's own voices stay audible under the narration, so the viewer
    hears the real moment from the first second.
    """
    clip_len = duration_of(video)
    narr_len = duration_of(narration)
    # If the voiceover outlasts the clip, hold the last frame rather than cut
    # the voice mid-sentence.
    total = max(clip_len, narr_len + 0.4)
    pad = max(total - clip_len, 0.0)

    duck = cfg.get("single_duck_ratio", 8)
    chain = (
        f"[1:a]apad=whole_dur={total:.3f}[body];"
        f"[2:a]apad=whole_dur={total:.3f},asplit=2[nk][nm];"
        # The narration is the sidechain key: the clip's audio drops whenever
        # the voice is speaking and comes back the moment it stops.
        f"[body][nk]sidechaincompress=threshold=0.02:ratio={duck}:"
        f"attack=20:release=400[ducked];"
        f"[nm][ducked]amix=inputs=2:duration=first:normalize=0[aout]"
    )
    vchain = f"[0:v]tpad=stop_mode=clone:stop_duration={pad:.3f}[vout]" if pad > 0 else "[0:v]null[vout]"

    out = workdir / "assembled.mp4"
    cmd = [
        "ffmpeg", "-y", "-loglevel", "error",
        "-i", str(video), "-i", str(body_audio), "-i", str(narration),
        "-filter_complex", f"{vchain};{chain}",
        "-map", "[vout]", "-map", "[aout]",
        *INTERMEDIATE_V, *AUDIO,
        "-vsync", "cfr", "-r", "30",
        "-t", f"{total:.3f}",
        str(out),
    ]
    try:
        run(cmd)
    except RuntimeError:
        # normalize=0 needs a recent ffmpeg; retry without it rather than fail.
        run([c.replace(":normalize=0", "") for c in cmd])
    return out


# ------------------------------------------------------------ 6. music


def pick_track(cfg: dict, override: str | None) -> Path | None:
    """
    Choose a backing track.

    Only ever looks in the curated music folder. That folder should hold music
    you own and nothing else: the whole point is that the music generates no
    third-party claim, which is defeated the moment someone else's beat gets in.
    """
    if override:
        p = Path(override).expanduser()
        return p if p.exists() else None

    music_dir = Path(cfg.get("music_dir") or (HERE / "music"))
    if not music_dir.exists():
        return None
    tracks = sorted(
        p for p in music_dir.iterdir()
        if p.suffix.lower() in {".wav", ".mp3", ".m4a", ".aac", ".flac"}
    )
    if not tracks:
        return None
    # Deterministic: with one released track there's nothing to choose between,
    # and a stable pick keeps runs reproducible.
    return tracks[0]


def add_music(video: Path, track: Path, workdir: Path, cfg: dict) -> Path:
    """
    Lay the track under the whole video, ducking it beneath speech.

    A flat low volume either buries the music or fights the voiceover.
    sidechaincompress uses the speech track as the trigger: music sits at full
    bed level in the gaps and drops automatically whenever anyone talks.
    """
    out = workdir / "with_music.mp4"
    total = duration_of(video)
    vol = cfg.get("music_volume", 0.18)
    fade_out_at = max(total - 2.0, 0.1)

    chain = (
        f"[1:a]volume={vol},"
        f"afade=t=in:st=0:d=1.5,afade=t=out:st={fade_out_at:.2f}:d=2[bg];"
        f"[0:a]asplit=2[sp1][sp2];"
        f"[bg][sp1]sidechaincompress="
        f"threshold={cfg.get('duck_threshold', 0.03)}:"
        f"ratio={cfg.get('duck_ratio', 12)}:attack=5:release=350[duck];"
        f"[sp2][duck]amix=inputs=2:duration=first:normalize=0[aout]"
    )

    cmd = [
        "ffmpeg", "-y", "-loglevel", "error",
        "-i", str(video),
        "-stream_loop", "-1", "-i", str(track),   # loop if the track is shorter
        "-filter_complex", chain,
        "-map", "0:v", "-map", "[aout]",
        "-c:v", "copy", "-c:a", "aac", "-b:a", "192k",
        "-t", f"{total:.3f}",
        str(out),
    ]
    try:
        run(cmd)
    except RuntimeError:
        # normalize=0 needs a recent ffmpeg; retry without it rather than fail.
        run([c.replace(":normalize=0", "") for c in cmd])
    return out


# --------------------------------------------------------- 7. captions


@dataclass
class Cue:
    start: float
    end: float
    text: str
    emoji: str = ""
    accent: str = ""  # normalised word drawn in the accent colour


def build_cues(words: list[dict], per_cue: int) -> list[Cue]:
    """
    Group words into captions, keeping the transcript's own casing.

    Shouting every caption in capitals is the CapCut look; sentence case is
    what reads as designed.
    """
    # A sentence end closes the caption early, so a line never reads
    # "trouble. You just".
    chunks: list[list[dict]] = [[]]
    for w in words:
        if not w["word"].strip():
            continue
        # 1.5s or more between word starts also begins a new caption — words either
        # side of it were not said together.
        if chunks[-1] and float(w["start"]) - float(chunks[-1][-1]["start"]) > 1.5:
            chunks.append([])
        chunks[-1].append(w)
        if len(chunks[-1]) >= per_cue or w["word"].strip()[-1:] in ".?!":
            chunks.append([])

    cues: list[Cue] = []
    for chunk in chunks:
        if not chunk:
            continue
        text = " ".join(w["word"].strip() for w in chunk).strip(" ,.;:")
        if not text:
            continue
        start = float(chunk[0]["start"])
        # Whisper sometimes stretches a word's end across the silence after
        # it, which held one caption on screen for 14 seconds. Nobody says
        # three words in more than ~2.5s, so cap it.
        end = min(float(chunk[-1]["end"]), start + 0.6 + 0.6 * len(chunk))
        cues.append(Cue(start=start, end=end, text=text))
    return cues


def assign_emoji(cues: list[Cue], cfg: dict) -> list[Cue]:
    """
    One Claude call that styles the captions: an emoji above roughly one line in
    three, and one gold accent word on the lines that carry the punch.

    Both are accents. Used on every line they stop meaning anything, which is
    the difference between a premium caption and a busy one.
    """
    import anthropic

    numbered = "\n".join(f"{i}: {c.text}" for i, c in enumerate(cues))
    client = anthropic.Anthropic(api_key=cfg["anthropic_api_key"])
    # Text-only and trivial — the cheapest model that can read a caption.
    model = cfg.get("emoji_model", "claude-haiku-4-5")
    response = client.messages.create(
        model=model,
        max_tokens=2000,
        **thinking_arg(cfg, model),
        output_config={
            **effort_arg(cfg, model, "low"),
            "format": {
                "type": "json_schema",
                "schema": {
                    "type": "object",
                    "properties": {
                        "lines": {
                            "type": "array",
                            "items": {
                                "type": "object",
                                "properties": {
                                    "index": {"type": "integer"},
                                    "emoji": {"type": "string"},
                                    "accent": {"type": "string"},
                                },
                                "required": ["index", "emoji", "accent"],
                                "additionalProperties": False,
                            },
                        }
                    },
                    "required": ["lines"],
                    "additionalProperties": False,
                },
            },
        },
        messages=[{
            "role": "user",
            "content": (
                "These are caption lines from a short animal video, in order.\n\n"
                f"{numbered}\n\n"
                "Style them. Return an entry only for lines you change.\n"
                "- emoji: on roughly one third of lines, a single emoji matching the "
                "emotional beat. Favour expressive faces and animals. Empty string "
                "if none.\n"
                "- accent: on roughly half the lines, the ONE word that carries the "
                "punch (a name, a feeling, the surprise), copied exactly as it "
                "appears in the line. Never a filler word. Empty string if none."
            ),
        }],
    )
    record_usage("caption style", model, response)
    if response.stop_reason == "refusal":
        return cues

    text = "".join(b.text for b in response.content if b.type == "text")
    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        return cues

    for item in data.get("lines", []):
        idx = item.get("index")
        if not (isinstance(idx, int) and 0 <= idx < len(cues)):
            continue
        emoji = (item.get("emoji") or "").strip()
        if emoji:
            cues[idx].emoji = emoji[:2]  # guard against a whole sentence
        accent = _norm(item.get("accent") or "")
        # Only accept a word that is actually in the line — otherwise nothing
        # would light up and the instruction silently did nothing.
        if accent and accent in {_norm(w) for w in cues[idx].text.split()}:
            cues[idx].accent = accent
    return cues


def _norm(word: str) -> str:
    """Compare words ignoring case and punctuation."""
    return "".join(ch for ch in word.lower() if ch.isalnum() or ch in "'$£")


def render_emoji_image(char: str, size: int):
    """
    One emoji as a full-colour Pillow image, or None.

    Segoe UI Emoji ships its colour bitmaps at 109px only; Pillow reads those
    colour layers with embedded_color=True (libass and ffmpeg's drawtext both
    flatten them to monochrome), so render at 109 and scale.
    """
    from PIL import Image, ImageDraw, ImageFont

    font_path = Path(os.environ.get("WINDIR", r"C:\Windows")) / "Fonts" / "seguiemj.ttf"
    if not font_path.exists():
        return None
    native = 109
    img = Image.new("RGBA", (native * 2, native * 2), (0, 0, 0, 0))
    try:
        font = ImageFont.truetype(str(font_path), native)
        ImageDraw.Draw(img).text(
            (native, native), char, font=font, anchor="mm", embedded_color=True
        )
    except Exception:
        return None
    box = img.getbbox()
    if not box:
        return None
    return img.crop(box).resize((size, size), Image.LANCZOS)


# ----------------------------------------------------------------- captions
#
# The look is the TikTok Shop one: Poppins ExtraBold in white, lifted off the
# footage by a soft blurred shadow rather than a thick black outline, with one
# champagne-gold word per line. The thick outline is what reads as "CapCut
# default"; a soft shadow is what Apple's own type does on imagery.
#
# Each caption is drawn by Pillow into a transparent 1080x1920 PNG — real
# Gaussian blur, exact font metrics, colour emoji in the same image. The PNGs
# are then strung into one timed overlay track with ffmpeg's concat demuxer, so
# the video gets a single overlay however many captions there are.

WHITE = (255, 255, 255, 255)


def _hex_rgba(value: str) -> tuple[int, int, int, int]:
    value = value.lstrip("#")
    return (int(value[0:2], 16), int(value[2:4], 16), int(value[4:6], 16), 255)


@functools.lru_cache(maxsize=16)
def _caption_font(path: str, size: int):
    from PIL import ImageFont

    try:
        return ImageFont.truetype(path, size)
    except OSError:
        # Font file missing — fall back to Windows' bold Segoe so captions
        # still render, just not in Poppins.
        fallback = Path(os.environ.get("WINDIR", r"C:\Windows")) / "Fonts" / "seguisb.ttf"
        return ImageFont.truetype(str(fallback), size)


def caption_font_path(cfg: dict) -> str:
    path = Path(cfg.get("caption_font_file", "fonts/Poppins-ExtraBold.ttf"))
    return str(path if path.is_absolute() else HERE / path)


def wrap_words(words: list[str], font, max_width: float) -> list[list[str]]:
    """Greedy wrap on measured widths."""
    lines: list[list[str]] = [[]]
    for word in words:
        trial = " ".join(lines[-1] + [word])
        if lines[-1] and font.getlength(trial) > max_width:
            lines.append([word])
        else:
            lines[-1].append(word)
    return lines


def render_caption(cue: Cue, cfg: dict, width: int, height: int, out: Path) -> None:
    """Draw one caption (and its emoji) onto a transparent full-frame PNG."""
    from PIL import Image, ImageDraw, ImageFilter

    k = width / TARGET_W
    base_px = int(cfg.get("caption_font_size_px", 80) * k)
    margin = int(width * cfg.get("caption_margin_fraction", 0.075))
    usable = width - 2 * margin
    max_lines = cfg.get("caption_max_lines", 2)
    accent_rgba = _hex_rgba(cfg.get("caption_accent_color", "#F3BE5C"))
    font_path = caption_font_path(cfg)

    # Shrink only as a last resort, when a cue won't fit in max_lines.
    words = cue.text.split()
    size = base_px
    while True:
        font = _caption_font(font_path, size)
        lines = wrap_words(words, font, usable)
        if len(lines) <= max_lines or size <= base_px * 0.6:
            break
        size = int(size * 0.92)

    ascent, descent = font.getmetrics()
    line_h = int((ascent + descent) * 1.02)
    block_h = line_h * len(lines)
    centre_y = int(height * cfg.get("caption_y_fraction", 0.60))
    top = centre_y - block_h // 2
    space = font.getlength(" ")

    # Lay out every word once, so the shadow and the text land in the same place.
    placed: list[tuple[float, int, str]] = []
    for row, line in enumerate(lines):
        line_w = font.getlength(" ".join(line))
        x = (width - line_w) / 2
        y = top + row * line_h
        for word in line:
            placed.append((x, y, word))
            x += font.getlength(word) + space

    canvas = Image.new("RGBA", (width, height), (0, 0, 0, 0))

    # Two shadows: a wide soft one for depth, a tight one so the letter edges
    # still hold on bright footage (snow, white dogs) without needing an outline.
    for blur, dy, alpha in ((14 * k, 6 * k, 160), (4 * k, 2 * k, 190)):
        layer = Image.new("RGBA", (width, height), (0, 0, 0, 0))
        d = ImageDraw.Draw(layer)
        for x, y, word in placed:
            d.text((x, y + dy), word, font=font, fill=(0, 0, 0, alpha))
        canvas.alpha_composite(layer.filter(ImageFilter.GaussianBlur(max(1, blur))))

    # A hairline translucent edge — invisible on dark footage, but it is what
    # keeps white letters separate from a white background.
    hairline = max(1, round(2 * k))
    d = ImageDraw.Draw(canvas)
    for x, y, word in placed:
        colour = accent_rgba if cue.accent and _norm(word) == cue.accent else WHITE
        d.text((x, y), word, font=font, fill=colour,
               stroke_width=hairline, stroke_fill=(0, 0, 0, 90))

    if cue.emoji:
        emoji_px = max(16, int(cfg.get("emoji_size_px", 120) * k))
        img = render_emoji_image(cue.emoji, emoji_px)
        if img is not None:
            gap = int(cfg.get("emoji_gap_px", 30) * k)
            canvas.alpha_composite(
                img, ((width - img.width) // 2, max(10, top - gap - img.height))
            )

    canvas.save(out)


def write_caption_track(
    cues: list[Cue], workdir: Path, cfg: dict, width: int, height: int, total: float
) -> Path:
    """
    Render every caption and write a concat list that times them.

    Gaps between captions get a blank frame. A gap shorter than 0.3s is closed
    instead — the caption holds until the next one — because a flash of empty
    frame between words reads as flicker.
    """
    from PIL import Image

    cap_dir = workdir / "captions"
    cap_dir.mkdir(exist_ok=True)
    Image.new("RGBA", (width, height), (0, 0, 0, 0)).save(cap_dir / "blank.png")

    entries: list[tuple[str, float]] = []
    cursor = 0.0
    for i, cue in enumerate(cues):
        start = max(cue.start, cursor)
        nxt = cues[i + 1].start if i + 1 < len(cues) else total
        end = nxt if 0 <= nxt - cue.end < 0.3 else cue.end
        end = min(max(end, start + 0.05), total)
        if start >= total:
            break
        if start - cursor > 0.001:
            entries.append(("blank.png", start - cursor))
        name = f"c{i:03d}.png"
        render_caption(cue, cfg, width, height, cap_dir / name)
        entries.append((name, end - start))
        cursor = end
    if total - cursor > 0.001:
        entries.append(("blank.png", total - cursor))

    lines = ["ffconcat version 1.0"]
    for name, dur in entries:
        lines += [f"file '{name}'", f"duration {dur:.3f}"]
    # The concat demuxer ignores the last entry's duration unless the file is
    # listed once more after it.
    lines.append(f"file '{entries[-1][0]}'")
    track = cap_dir / "track.txt"
    track.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return track


def burn_captions(
    video: Path, cues: list[Cue], out_path: Path, workdir: Path, cfg: dict,
    width: int, height: int,
) -> Path:
    """Overlay the caption track on the video in the single delivery encode."""
    track = write_caption_track(cues, workdir, cfg, width, height, duration_of(video))
    run(
        [
            "ffmpeg", "-y", "-loglevel", "error",
            "-i", str(video.resolve()),
            "-f", "concat", "-safe", "0", "-i", track.name,
            "-filter_complex",
            "[1:v]format=rgba[cap];[0:v][cap]overlay=0:0:eof_action=pass:format=auto[v]",
            "-map", "[v]", "-map", "0:a?",
            *DELIVERY_V,
            "-c:a", "copy",
            str(out_path.resolve()),
        ],
        cwd=str(track.parent),
    )
    return out_path


# ------------------------------------------------------------- driver


def build_short(
    video: Path,
    out_path: Path,
    cfg: dict,
    script: str | None = None,
    music: str | None = None,
    no_music: bool = False,
    keep_temp: bool = False,
) -> dict:
    """
    Build one finished Short and return what was made.

    The whole pipeline as a callable, so `make_short.py` can run it as part of a
    chain instead of shelling out and scraping stdout for the output path.

    Returns {output, width, height, duration, title, description, hashtags,
    script, source_width, source_height}.
    """
    require_binaries()
    video = video.resolve()
    out_path = out_path.resolve()

    workdir = Path(tempfile.mkdtemp(prefix="reactradar-"))
    print(f"working in {workdir}")

    try:
        max_total = cfg.get("max_output_seconds", 60)
        # Reserve room for the voiceover: it plays before the clip restarts, so
        # the clip itself can only occupy what's left of the 60s budget.
        reserve = cfg.get("narration_reserve_seconds", 14)
        max_clip = max_total - reserve
        # "single" plays the clip once under the voice (see assemble_single).
        # "two_pass" is the original muted-copy-then-replay structure.
        fmt = cfg.get("format", "two_pass")
        if fmt == "single":
            # Shorter is the point: the breakouts kept ~80% of viewers to the
            # end, and that is far easier at 20-35s than at 55s.
            max_clip = min(max_total, cfg.get("single_max_clip_seconds", 35))
        print(f"     format: {fmt}")
        source_len = duration_of(video)
        src_w, src_h = dimensions_of(video)

        if min(src_w, src_h) < 700:
            print(
                f"  ! source is only {src_w}x{src_h}. That is a scoring preview, not a\n"
                f"    master — no amount of processing recovers detail that was never\n"
                f"    downloaded. Fetch the real file first:\n"
                f"      python harvest.py --master <video url>"
            )

        if source_len > max_clip:
            print(f"1/8  clip is {source_len:.0f}s — editing it down to {max_clip:.0f}s")
            try:
                if not cfg.get("smart_edit", True):
                    raise RuntimeError("smart_edit is off")
                segs = plan_edit(video, workdir, cfg, max_clip)
                video = prepare_segments(video, workdir, segs)
            except Exception as exc:  # any planner failure: fall back, don't die
                print(f"     smart edit unavailable ({exc}) — using one window")
                start, length = pick_window(video, workdir, cfg, max_clip)
                video = prepare(video, workdir, start, length)
        else:
            print("1/8  clip fits — no trimming needed")
            video = prepare(video, workdir)
        print(f"     normalised {src_w}x{src_h} -> {TARGET_W}x{TARGET_H}")

        print("2/8  analysing clip")
        frames = extract_frames(
            video, workdir,
            cfg.get("frames_for_analysis", 6),
            cfg.get("frame_width_px", 384),
        )
        source_audio = extract_audio(video, workdir)
        transcript = transcribe(source_audio, cfg).get("text", "")

        if script:
            # A hand-written script skips the Claude call, so there is no
            # generated metadata to go with it.
            meta = {"script": script, "title": "", "description": "", "hashtags": []}
        else:
            print("3/8  writing commentary")
            meta = write_commentary(frames, transcript, cfg)
        commentary = meta["script"]
        print(f"     > {commentary}")
        if meta["title"]:
            print(f"     title: {meta['title']}")
            print(f"     tags:  {' '.join(meta['hashtags'])}")

        # Thumbnail from the clean, caption-free clip. Never fatal.
        thumb = None
        if cfg.get("thumbnails", True):
            from thumbnail import make_thumbnail

            thumb = make_thumbnail(video, workdir, cfg, meta.get("title") or "",
                                   out_path.with_name(out_path.stem + "_thumb.jpg"))

        print("4/8  generating voiceover")
        narration = speed_and_trim(synthesize(commentary, workdir, cfg), workdir, cfg)

        print("5/8  handling original audio")
        body_audio = source_audio
        if cfg.get("strip_music", True):
            body_audio = strip_music(source_audio, workdir)

        print("6/8  assembling")
        if fmt == "single":
            assembled = assemble_single(video, narration, body_audio, workdir, cfg)
        else:
            assembled = assemble(video, narration, body_audio, workdir)

        total = duration_of(assembled)
        if total > max_total:
            print(f"     {total:.0f}s exceeds {max_total}s — trimming the tail")
            assembled = trim_tail(assembled, max_total, workdir)

        # Off unless use_music is true in config.json.
        if cfg.get("use_music", False) and not no_music:
            track = pick_track(cfg, music)
            if track:
                print(f"7/8  music: {track.name}")
                assembled = add_music(assembled, track, workdir, cfg)
            else:
                print("7/8  no track found — skipping music")
        else:
            print("7/8  music off")

        if cfg.get("burn_captions", True):
            print("8/8  burning captions")
            width, height = dimensions_of(assembled)
            if fmt == "single":
                # Whisper on the mixed track skipped 23 seconds of the clip's
                # speech once the voiceover had overlapped it. Both sources
                # exist separately and share the output timeline (the clip
                # starts at 0), so transcribe each clean and merge: the
                # voiceover's words, then the clip's words after it stops.
                narr_words = transcribe(narration, cfg, word_timestamps=True).get("words", [])
                narr_end = float(narr_words[-1]["end"]) if narr_words else duration_of(narration)
                body_words = transcribe(body_audio, cfg, word_timestamps=True).get("words", [])
                words = narr_words + [w for w in body_words if float(w["start"]) >= narr_end + 0.1]
            else:
                final_audio = extract_audio(assembled, workdir, "final_audio.wav")
                words = transcribe(final_audio, cfg, word_timestamps=True).get("words", [])
            if words:
                cues = build_cues(words, cfg.get("caption_words_per_cue", 3))
                if cfg.get("emoji_captions", True):
                    cues = assign_emoji(cues, cfg)
                    n = sum(1 for c in cues if c.emoji)
                    print(f"     {len(cues)} captions, {n} with emoji")
                burn_captions(assembled, cues, out_path, workdir, cfg, width, height)
            else:
                print("     no words detected — skipping captions")
                finalize_copy(assembled, out_path)
        else:
            finalize_copy(assembled, out_path)

        w, h = dimensions_of(out_path)
        seconds = duration_of(out_path)
        print(f"\ndone: {out_path}  ({seconds:.0f}s, {w}x{h})")
        print("     Claude cost this run:")
        print(cost_summary())

        return {
            "output": str(out_path),
            "thumbnail": str(thumb) if thumb else None,
            "width": w,
            "height": h,
            "duration": round(seconds, 2),
            "source_width": src_w,
            "source_height": src_h,
            **meta,
        }

    finally:
        if keep_temp:
            print(f"temp kept at {workdir}")
        else:
            shutil.rmtree(workdir, ignore_errors=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Build a React Radar Short.")
    parser.add_argument("video", type=Path, help="source clip")
    parser.add_argument("--out", type=Path, help="output path")
    parser.add_argument("--script", help="skip Claude and use this commentary")
    parser.add_argument("--music", help="use this track instead of the default")
    parser.add_argument("--no-music", action="store_true", help="no backing track")
    parser.add_argument("--keep-temp", action="store_true")
    args = parser.parse_args()

    cfg = load_config()
    video = args.video.resolve()
    if not video.exists():
        sys.exit(f"No such file: {video}")

    build_short(
        video,
        (args.out or video.with_name(video.stem + "_short.mp4")),
        cfg,
        script=args.script,
        music=args.music,
        no_music=args.no_music,
        keep_temp=args.keep_temp,
    )


if __name__ == "__main__":
    main()
