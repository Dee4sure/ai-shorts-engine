"""
React Radar candidate discovery.

Searches YouTube, ranks by view velocity, then scores the survivors against the
criteria that actually separated your breakout videos from your flops:
a fixed camera, a person in frame, and a payoff you can see rather than one a
voice explains.

It shortlists. You still pick.

Usage:
    python harvest.py "husky funny"
    python harvest.py "cat surprised" --count 60 --shortlist 8
    python harvest.py --channel "https://www.youtube.com/@somechannel"
"""

from __future__ import annotations

import argparse
import base64
import json
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from pipeline import CONFIG_PATH, load_config, run  # noqa: E402

# Windows consoles default to cp1252 and YouTube titles are full of emoji.
# Without this, printing a title crashes the whole run.
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

def _download_dir() -> Path:
    try:
        value = json.loads(CONFIG_PATH.read_text(encoding="utf-8-sig")).get("download_dir")
    except (OSError, json.JSONDecodeError):
        value = None
    return Path(value).expanduser() if value else Path.home() / "Downloads" / "shorts-engine-candidates"


DOWNLOAD_DIR = _download_dir()
# Previews are throwaway low-res copies used only for scoring. They live in
# their own folder so they can never be mistaken for something to build from —
# feeding a 360p preview into the pipeline is exactly how you get a soft Short.
PREVIEW_DIR = DOWNLOAD_DIR / "previews"


SCORING_PROMPT = """\
These frames are sampled in order from one short animal video.

Score it as raw material for a reaction Short. The things that matter, learned \
from which videos actually converted subscribers:

- Legibility: is the subject clear and centred in every frame, or is it lost in \
visual noise? A cluttered, fast-moving frame performs badly.
- Fixed camera: a still or steady camera beats a handheld one that swings around.
- Person in frame: a visible human face gives viewers someone to identify with. \
Videos with one converted far better.
- Visual payoff: can you SEE the funny or moving moment happen, or would you have \
to listen to dialogue to understand it? Seeing beats hearing.
- Shareable in one sentence: could someone describe this to a friend in a sentence \
and have them get it?

Be strict. Most videos are mediocre; say so."""


def ytdlp_json(args: list[str]) -> dict | None:
    """Run yt-dlp and parse its JSON, returning None on any failure."""
    try:
        proc = subprocess.run(
            ["yt-dlp", *args, "-J", "--no-warnings"],
            capture_output=True, text=True, encoding="utf-8", errors="replace",
            timeout=120,
        )
    except (subprocess.TimeoutExpired, FileNotFoundError):
        return None
    if proc.returncode != 0 or not proc.stdout.strip():
        return None
    try:
        return json.loads(proc.stdout)
    except json.JSONDecodeError:
        return None


def search(query: str | None, channel: str | None, count: int) -> list[dict]:
    """
    One cheap flat request that returns many candidates with basic metadata.

    Channel mode is far more productive than search: plain YouTube search
    surfaces long compilations (only ~3% of results are usable Shorts), whereas
    a channel's /shorts tab is nothing but Shorts. So a bare channel URL gets
    /shorts appended automatically.
    """
    if channel:
        target = channel.rstrip("/")
        if not target.endswith(("/shorts", "/videos")):
            target += "/shorts"
    else:
        target = f"ytsearch{count}:{query}"

    data = ytdlp_json([target, "--flat-playlist", "--playlist-end", str(count)])
    if not data:
        return []
    return [e for e in (data.get("entries") or []) if e and e.get("id")]


def enrich(video_id: str) -> dict | None:
    """Second pass — flat search omits upload date, which we need for velocity."""
    return ytdlp_json([f"https://www.youtube.com/watch?v={video_id}"])


def views_per_day(views: int, upload_date: str | None) -> float:
    """
    Velocity, not raw views. A clip with 50k views in two days is a better
    candidate than one with 2M accumulated over three years — the first is
    still spreading, the second is finished.
    """
    if not upload_date:
        return 0.0
    try:
        posted = datetime.strptime(upload_date, "%Y%m%d").replace(tzinfo=timezone.utc)
    except ValueError:
        return 0.0
    days = max((datetime.now(timezone.utc) - posted).days, 1)
    return views / days


def download_preview(video_id: str, dest: Path) -> Path | None:
    """
    Low-res copy, purely so frames can be scored. Small and quick.

    Never build from one of these — scoring only needs to see what is in the
    frame, so paying for full quality on six candidates you will discard is
    wasted bandwidth. `download_master` is what production uses.
    """
    dest.mkdir(parents=True, exist_ok=True)
    out = dest / f"{video_id}.mp4"
    if out.exists():
        return out
    proc = subprocess.run(
        [
            "yt-dlp",
            "-f", "best[height<=480]/best",
            "--no-warnings", "--no-playlist",
            "-o", str(out),
            f"https://www.youtube.com/watch?v={video_id}",
        ],
        capture_output=True, text=True, encoding="utf-8", errors="replace",
        timeout=300,
    )
    return out if (proc.returncode == 0 and out.exists()) else None


def download_master(video_id: str, dest: Path) -> Path | None:
    """
    Full-quality copy — the file the pipeline should actually be given.

    YouTube serves video and audio as separate streams above 360p, so the
    single-file `best` selector silently caps you at 360p. Requesting
    `bestvideo+bestaudio` and merging is what gets 1080x1920, falling back
    through 720 and then to whatever exists for old uploads.
    """
    dest.mkdir(parents=True, exist_ok=True)
    out = dest / f"{video_id}_master.mp4"
    if out.exists():
        return out
    # Three tries: the full-quality merge, the same again after a pause (a run
    # that starts right after the laptop wakes can beat the network back up,
    # which is what failed on 25 Nov 2026), then any single file at all.
    attempts = [
        ["-f", "bv*[height<=1920]+ba/b[height<=1920]/bv*+ba/b",
         "-S", "res,fps,vcodec:h264", "--merge-output-format", "mp4"],
        ["-f", "bv*[height<=1920]+ba/b[height<=1920]/bv*+ba/b",
         "-S", "res,fps,vcodec:h264", "--merge-output-format", "mp4"],
        ["-f", "b", "--merge-output-format", "mp4"],
    ]
    for n, fmt in enumerate(attempts):
        if n:
            time.sleep(20)
        try:
            proc = subprocess.run(
                ["yt-dlp", *fmt, "--no-warnings", "--no-playlist", "-o", str(out),
                 f"https://www.youtube.com/watch?v={video_id}"],
                capture_output=True, text=True, encoding="utf-8", errors="replace",
                timeout=600,
            )
        except subprocess.TimeoutExpired:
            continue
        if proc.returncode == 0 and out.exists():
            return out
        print(f"  master download attempt {n + 1} failed: "
              f"{(proc.stderr or '').strip().splitlines()[-1:] or ['no error text']}")
    return None


def video_id_from(text: str) -> str:
    """Accept a bare id or any of the URL shapes YouTube hands out."""
    text = text.strip()
    for marker in ("watch?v=", "/shorts/", "youtu.be/", "/embed/"):
        if marker in text:
            text = text.split(marker, 1)[1]
            break
    return text.split("&")[0].split("?")[0].split("/")[0]


def describe(video: Path) -> str:
    """Resolution of a downloaded file, for the confirmation line."""
    try:
        return run([
            "ffprobe", "-v", "error", "-select_streams", "v:0",
            "-show_entries", "stream=width,height",
            "-of", "csv=p=0:s=x", str(video),
        ]).stdout.strip()
    except Exception:
        return "unknown size"


def score(video: Path, cfg: dict) -> dict | None:
    """Sample a few frames and have Claude judge them against the criteria."""
    import anthropic

    frames_dir = video.parent / "frames"
    frames_dir.mkdir(exist_ok=True)

    try:
        dur = float(run([
            "ffprobe", "-v", "error", "-show_entries", "format=duration",
            "-of", "default=noprint_wrappers=1:nokey=1", str(video),
        ]).stdout.strip())
    except Exception:
        return None

    content: list[dict] = []
    for i in range(5):
        t = dur * (0.05 + 0.9 * i / 4)
        frame = frames_dir / f"{video.stem}_{i}.jpg"
        try:
            run([
                "ffmpeg", "-y", "-loglevel", "error",
                "-ss", f"{t:.2f}", "-i", str(video),
                "-frames:v", "1", "-vf", "scale=320:-2", "-q:v", "7",
                str(frame),
            ])
        except RuntimeError:
            continue
        if frame.exists():
            content.append({
                "type": "image",
                "source": {
                    "type": "base64",
                    "media_type": "image/jpeg",
                    "data": base64.standard_b64encode(frame.read_bytes()).decode(),
                },
            })

    if not content:
        return None
    content.append({"type": "text", "text": SCORING_PROMPT})

    client = anthropic.Anthropic(api_key=cfg["anthropic_api_key"])
    response = client.messages.create(
        model=cfg.get("scout_model", "claude-sonnet-5"),
        max_tokens=1500,
        output_config={
            "effort": "low",
            "format": {
                "type": "json_schema",
                "schema": {
                    "type": "object",
                    "properties": {
                        "legibility": {"type": "integer"},
                        "fixed_camera": {"type": "boolean"},
                        "person_in_frame": {"type": "boolean"},
                        "visual_payoff": {"type": "boolean"},
                        "overall": {"type": "integer"},
                        "verdict": {"type": "string"},
                    },
                    "required": [
                        "legibility", "fixed_camera", "person_in_frame",
                        "visual_payoff", "overall", "verdict",
                    ],
                    "additionalProperties": False,
                },
            },
        },
        messages=[{"role": "user", "content": content}],
    )
    if response.stop_reason == "refusal":
        return None
    try:
        return json.loads("".join(b.text for b in response.content if b.type == "text"))
    except json.JSONDecodeError:
        return None


def main() -> None:
    ap = argparse.ArgumentParser(description="Find React Radar candidates on YouTube.")
    ap.add_argument("query", nargs="?", help="search terms")
    ap.add_argument("--channel", help="a channel URL instead of a search")
    ap.add_argument("--count", type=int, default=40, help="candidates to pull (default 40)")
    ap.add_argument("--shortlist", type=int, default=6, help="how many to score (default 6)")
    ap.add_argument("--min-duration", type=int, default=8)
    ap.add_argument("--max-duration", type=int, default=90)
    ap.add_argument("--min-views", type=int, default=5000)
    ap.add_argument("--no-score", action="store_true", help="rank only, skip the AI scoring")
    ap.add_argument("--master", help="skip the search: download one clip at full quality")
    args = ap.parse_args()

    DOWNLOAD_DIR.mkdir(parents=True, exist_ok=True)

    if args.master:
        vid = video_id_from(args.master)
        print(f"fetching master for {vid} ...")
        master = download_master(vid, DOWNLOAD_DIR)
        if not master:
            sys.exit("download failed — check the URL, or yt-dlp may need updating")
        pipeline_py = Path(__file__).parent / "pipeline.py"
        print(f"got {describe(master)}: {master}\n")
        print(f'  python "{pipeline_py}" "{master}"')
        return

    if not args.query and not args.channel:
        ap.error("give a search term or --channel")

    cfg = load_config()

    label = args.channel or f'"{args.query}"'
    print(f"searching {label} ...")
    entries = search(args.query, args.channel, args.count)
    if not entries:
        sys.exit("nothing came back — check the search term, or yt-dlp may need updating")
    print(f"  {len(entries)} results")

    def duration_ok(d: int | None) -> bool:
        # Channel /shorts tabs omit duration in flat mode. Unknown means "let it
        # through" — the enrich pass below has the real figure and re-checks.
        return d is None or args.min_duration <= d <= args.max_duration

    pool = [
        e for e in entries
        if duration_ok(e.get("duration"))
        and (e.get("view_count") or 0) >= args.min_views
    ]
    print(f"  {len(pool)} within {args.min_duration}-{args.max_duration}s "
          f"and over {args.min_views:,} views")
    if not pool:
        sys.exit("nothing survived the filters — try --min-views 0 or a wider duration range")

    pool.sort(key=lambda e: e.get("view_count") or 0, reverse=True)
    probe_n = min(len(pool), max(args.shortlist * 2, 10))
    print(f"\nchecking upload dates for the top {probe_n} ...")

    ranked: list[dict] = []
    for e in pool[:probe_n]:
        full = enrich(e["id"])
        if not full:
            continue
        # Now we have the real duration — apply the range properly.
        dur = full.get("duration") or 0
        if not (args.min_duration <= dur <= args.max_duration):
            continue
        vpd = views_per_day(full.get("view_count") or 0, full.get("upload_date"))
        ranked.append({
            "id": e["id"],
            "title": (full.get("title") or "")[:70],
            "channel": full.get("channel") or "",
            "duration": full.get("duration") or 0,
            "views": full.get("view_count") or 0,
            "likes": full.get("like_count") or 0,
            "upload_date": full.get("upload_date"),
            "license": full.get("license"),
            "views_per_day": round(vpd),
            "url": f"https://www.youtube.com/watch?v={e['id']}",
        })

    ranked.sort(key=lambda r: r["views_per_day"], reverse=True)
    shortlist = ranked[: args.shortlist]

    if not args.no_score:
        print(f"\ndownloading and scoring the top {len(shortlist)} ...")
        for r in shortlist:
            preview = download_preview(r["id"], PREVIEW_DIR)
            if not preview:
                r["error"] = "download failed"
                continue
            r["preview"] = str(preview)
            result = score(preview, cfg)
            if result:
                r.update(result)

    shortlist.sort(key=lambda r: (r.get("overall", 0), r["views_per_day"]), reverse=True)

    print("\n" + "=" * 78)
    print("SHORTLIST".center(78))
    print("=" * 78)
    for i, r in enumerate(shortlist, 1):
        flags = []
        if r.get("fixed_camera"):
            flags.append("fixed cam")
        if r.get("person_in_frame"):
            flags.append("person")
        if r.get("visual_payoff"):
            flags.append("visual payoff")
        if (r.get("license") or "").lower().startswith("creative"):
            flags.append("** CREATIVE COMMONS **")

        score_txt = f"{r['overall']}/10" if "overall" in r else "not scored"
        print(f"\n{i}. [{score_txt}]  {r['title']}")
        print(f"   {r['channel']}  ·  {r['duration']}s  ·  "
              f"{r['views']:,} views  ·  {r['views_per_day']:,}/day")
        if flags:
            print(f"   {' | '.join(flags)}")
        if r.get("verdict"):
            print(f"   {r['verdict']}")
        if r.get("error"):
            print(f"   ({r['error']})")
        print(f"   {r['url']}")

    print(f"\nreport: {DOWNLOAD_DIR / 'shortlist.json'}")
    print(f"previews (scoring only, do not build from these): {PREVIEW_DIR}")

    # Scoring ran on a 360p preview; building must not. Pull the real file for
    # the top pick so the command printed below points at something worth
    # encoding.
    best = next((r for r in shortlist if r.get("preview")), None)
    if best:
        print(f"\nfetching the master for the top pick ...")
        master = download_master(best["id"], DOWNLOAD_DIR)
        if master:
            best["master"] = str(master)
            pipeline_py = Path(__file__).parent / "pipeline.py"
            print(f"  {describe(master)}  {master}")
            print(f"\nto build it:\n")
            print(f'  python "{pipeline_py}" "{master}"')
        else:
            print("  master download failed — retry with:")
            print(f'  python "{Path(__file__).name}" --master {best["url"]}')

    report = DOWNLOAD_DIR / "shortlist.json"
    report.write_text(json.dumps(shortlist, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
