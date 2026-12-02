"""
React Radar: a clip in, a finished Short out.

Run it with no arguments and it asks what you want to build from:

    python make_short.py

Or say it up front:

    python make_short.py "C:\\path\\to\\my-clip.mp4"      # your own file
    python make_short.py "https://youtube.com/shorts/ID"  # a YouTube clip
    python make_short.py --channel "https://youtube.com/@someone"

**It stops at the output file.** Uploading is opt-in — pass `--upload` when you
want it. Nothing reaches YouTube otherwise, and no upload is ever public unless
you also pass `--privacy public`.
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

import harvest  # noqa: E402
from pipeline import build_short, load_config  # noqa: E402

def _setting_path(key: str, default: Path) -> Path:
    """A folder from config.json, read at import so every script agrees on it."""
    try:
        cfg = json.loads((Path(__file__).parent / "config.json").read_text(encoding="utf-8-sig"))
    except (OSError, json.JSONDecodeError):
        cfg = {}
    value = cfg.get(key)
    return Path(value).expanduser() if value else default


# The log is a record of what was made, and it outlives any particular version
# of the pipeline, so it can live outside the code folder (`data_dir`).
DATA_DIR = _setting_path("data_dir", Path(__file__).resolve().parent / "data")
LOG_JSONL = DATA_DIR / "production-log.jsonl"
LOG_MD = DATA_DIR / "production-log.md"
# Where batch.py and daily.py read clips and write finished Shorts.
WORK_DIR = _setting_path("work_dir", Path.home() / "Videos" / "ShortsEngine")


# ------------------------------------------------------------ production log


def append_log(entry: dict) -> None:
    """
    Append one build to the JSONL record, then re-render the markdown view.

    JSONL is the source of truth because entries get updated later — the shares
    count is the metric that actually predicted growth on the channel, and it is not
    knowable at upload time. The markdown is a read-only mirror for skimming.
    """
    LOG_JSONL.parent.mkdir(parents=True, exist_ok=True)
    with LOG_JSONL.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(entry, ensure_ascii=False) + "\n")
    render_log()


def read_log() -> list[dict]:
    if not LOG_JSONL.exists():
        return []
    rows = []
    for line in LOG_JSONL.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return rows


def render_log() -> None:
    """Rebuild the markdown mirror from the JSONL."""
    rows = read_log()
    lines = [
        "# React Radar production log",
        "",
        "Generated from `production-log.jsonl` — edit that, not this file.",
        "",
        "`shares` is blank until you fill it in from YouTube Studio. It is the",
        "metric that moves a video from the swipe feed onto browse surfaces, and",
        "browse traffic is what subscribes. Likes predicted nothing.",
        "",
        "| Date | Title | Source | Score | Output | Video | Privacy | Shares |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for r in reversed(rows):
        vid = r.get("video_id") or ""
        video_cell = f"[{vid}]({r['url']})" if r.get("url") else "not uploaded"
        # A locally-supplied clip has no source URL — show the name, not a dead link.
        source_id = r.get("source_id") or "?"
        source_cell = (
            f"[{source_id}]({r['source_url']})" if r.get("source_url") else source_id
        )
        lines.append(
            f"| {r.get('date', '')[:10]} "
            f"| {r.get('title') or '—'} "
            f"| {source_cell} "
            f"| {'—' if r.get('score') is None else r['score']} "
            f"| {r.get('output_resolution', '—')} "
            f"| {video_cell} "
            f"| {r.get('privacy', '—')} "
            f"| {r.get('shares', '') or ''} |"
        )
    LOG_MD.write_text("\n".join(lines) + "\n", encoding="utf-8")


def schedule_settings(cfg: dict) -> tuple[str, str]:
    """(HH:MM, timezone) for scheduled posts. One place, so every script agrees."""
    hhmm = cfg.get("schedule_time") or cfg.get("schedule_time_uk") or "15:00"
    return hhmm, cfg.get("schedule_tz", "Europe/London")


def scheduled_days(tz: str = "Europe/London") -> set:
    """
    Dates (in `tz`) that already have a Short scheduled, from the production log.

    The upload-only token can't list the channel's videos, so the log is the
    record. A Short you schedule by hand in Studio isn't in it — keep those
    on days the engine won't pick, or add a log line.
    """
    from upload import get_tz

    zone = get_tz(tz)
    days = set()
    for row in read_log():
        if row.get("publish_at"):
            try:
                when = datetime.fromisoformat(row["publish_at"])
                days.add(when.astimezone(zone).date())
            except ValueError:
                continue
    return days


# ------------------------------------------------------------------- naming


def slugify(title: str, limit: int = 60) -> str:
    """'Husky argues back!' -> 'husky-argues-back'. Safe on Windows."""
    words = "".join(c.lower() if c.isalnum() else " " for c in title).split()
    slug = "-".join(words)[:limit].rstrip("-")
    return slug or "short"


def unique_path(path: Path) -> Path:
    """Never overwrite an earlier Short with the same title."""
    n, candidate = 2, path
    while candidate.exists():
        candidate = path.with_name(f"{path.stem}-{n}{path.suffix}")
        n += 1
    return candidate


# ------------------------------------------------------------------- driver


def pick_from_channel(channel: str, cfg: dict, shortlist: int) -> tuple[str, int | None]:
    """Harvest a channel and return the top-scoring candidate's id and score."""
    entries = harvest.search(None, channel, 40)
    if not entries:
        sys.exit("nothing came back — check the channel URL, or update yt-dlp")

    ranked = []
    for e in entries[: shortlist * 3]:
        full = harvest.enrich(e["id"])
        if not full:
            continue
        dur = full.get("duration") or 0
        if not (8 <= dur <= 90):
            continue
        ranked.append({
            "id": e["id"],
            "vpd": harvest.views_per_day(
                full.get("view_count") or 0, full.get("upload_date")
            ),
        })
    ranked.sort(key=lambda r: r["vpd"], reverse=True)
    if not ranked:
        sys.exit("no candidates survived the duration filter")

    print(f"scoring the top {min(shortlist, len(ranked))} ...")
    best, best_score = None, -1
    for r in ranked[:shortlist]:
        preview = harvest.download_preview(r["id"], harvest.PREVIEW_DIR)
        if not preview:
            continue
        result = harvest.score(preview, cfg) or {}
        overall = result.get("overall", 0)
        print(f"  {r['id']}: {overall}/10")
        if overall > best_score:
            best, best_score = r["id"], overall

    if best is None:
        sys.exit("could not score any candidate")
    # 7 is the bar — it is what the one genuinely successful video scores.
    if best_score < 7:
        print(f"\n  ! best candidate only scored {best_score}/10. The bar is 7.")
        print("    Building it anyway, but consider a different channel.")
    return best, best_score


def ask_source() -> tuple[str, str]:
    """
    Interactive picker for when the script is run bare.

    Returns (kind, value) where kind is 'file' or 'url'.

    Channel search is deliberately not offered here — it pays Claude to score
    several candidates you will not use. It still exists as `--channel` for when
    you explicitly want it.
    """
    print("\nWhat do you want to build from?\n")
    print("  1. A video file on this computer")
    print("  2. A YouTube link\n")

    while True:
        choice = input("Choose 1 or 2: ").strip()
        if choice == "1":
            while True:
                # Windows paste often carries surrounding quotes; drop them.
                raw = input("Path to the video file: ").strip().strip('"').strip("'")
                if not raw:
                    continue
                path = Path(raw).expanduser()
                if path.is_file():
                    return "file", str(path)
                print(f"  no file at {path} — try again")
        elif choice == "2":
            raw = input("YouTube URL: ").strip()
            if raw:
                return "url", raw
        else:
            print("  pick 1 or 2")


def main() -> None:
    ap = argparse.ArgumentParser(description="React Radar: clip in, finished Short out.")
    ap.add_argument("source", nargs="?", help="a local video file or a YouTube URL")
    ap.add_argument("--channel", help="harvest this channel and build its top pick")
    ap.add_argument("--shortlist", type=int, default=4, help="candidates to score")
    ap.add_argument("--out", type=Path, help="output path for the finished Short")
    ap.add_argument("--outdir", type=Path, help="folder for the finished Short (still named by title)")
    ap.add_argument(
        "--upload", action="store_true",
        help="also upload to YouTube — off by default, the script stops at the file",
    )
    ap.add_argument(
        "--schedule", nargs="?", const="config", metavar="HH:MM",
        help="upload and let YouTube publish it at the next HH:MM UK time "
             "(default: schedule_time / schedule_tz in config)",
    )
    ap.add_argument(
        "--credit", default="",
        help="line added to the top of the description, e.g. the original creator",
    )
    ap.add_argument("--no-music", action="store_true")
    ap.add_argument(
        "--privacy", default="private", choices=["private", "unlisted", "public"],
        help="only used with --upload; default private",
    )
    args = ap.parse_args()

    if args.channel:
        kind, value = "channel", args.channel
    elif args.source:
        # A path that exists is a file; anything else is treated as a URL.
        kind = "file" if Path(args.source).expanduser().is_file() else "url"
        value = args.source
    else:
        kind, value = ask_source()
        # The double-click launcher can't pass --upload, so ask. Private only —
        # going public stays a deliberate command-line choice.
        if not args.upload and not args.schedule:
            answer = input("\nUpload to YouTube as PRIVATE when done? (y/n): ")
            args.upload = answer.strip().lower().startswith("y")
            if args.upload:
                answer = input("Schedule it to go public at the next free daily slot? (y/n): ")
                if answer.strip().lower().startswith("y"):
                    args.schedule = "config"

    cfg = load_config()
    harvest.DOWNLOAD_DIR.mkdir(parents=True, exist_ok=True)

    # Work out the slot before the build, so a bad time fails in a second
    # rather than after a five-minute render.
    publish_at = None
    if args.schedule:
        from upload import next_slot

        args.upload = True
        hhmm, tz = schedule_settings(cfg)
        if args.schedule != "config":
            hhmm = args.schedule
        publish_at = next_slot(hhmm, scheduled_days(tz), tz)
        print(f"\n  will publish at {publish_at:%a %d %b %H:%M} {tz}")

    score = None
    video_id = None
    source_url = None

    if kind == "file":
        master = Path(value).expanduser().resolve()
        stem = master.stem
        print(f"\n[1/4] using your file: {master.name}")
        print(f"      {harvest.describe(master)}")
    else:
        if kind == "channel":
            video_id, score = pick_from_channel(value, cfg, args.shortlist)
        else:
            video_id = harvest.video_id_from(value)
        source_url = f"https://www.youtube.com/watch?v={video_id}"
        stem = video_id

        print(f"\n[1/4] fetching master for {video_id}")
        master = harvest.download_master(video_id, harvest.DOWNLOAD_DIR)
        if not master:
            sys.exit("master download failed — check the URL, or update yt-dlp")
        print(f"      {harvest.describe(master)}  {master.name}")

    print("\n[2/4] building the Short")
    out_dir = args.outdir or master.parent
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = args.out or out_dir / f"{stem}_short.mp4"
    result = build_short(master, out_path, cfg, no_music=args.no_music)

    # Name the file after what it is, not where it came from. ssstik.io_1790...
    # tells you nothing in a folder of 90 Shorts; the title does. Naming
    # rule: YYYY-MM-DD-descriptive-name.
    if result["title"] and not args.out:
        named = unique_path(Path(result["output"]).with_name(
            f"{datetime.now():%Y-%m-%d}-{slugify(result['title'])}.mp4"
        ))
        Path(result["output"]).replace(named)
        result["output"] = str(named)
        print(f"      renamed to {named.name}")
        # The thumbnail follows the Short's name so the pair stays together.
        if result.get("thumbnail") and Path(result["thumbnail"]).exists():
            thumb = named.with_name(named.stem + "_thumb.jpg")
            Path(result["thumbnail"]).replace(thumb)
            result["thumbnail"] = str(thumb)

    # Credit goes first in the description, where viewers (and the creator)
    # see it without expanding anything.
    if args.credit:
        result["description"] = f"{args.credit}\n\n{result['description']}".strip()

    entry = {
        "date": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "source_id": video_id or master.name,
        "source_url": source_url,
        "score": score,
        "master_resolution": harvest.describe(master),
        "output": result["output"],
        "output_resolution": f"{result['width']}x{result['height']}",
        "duration": result["duration"],
        "title": result["title"],
        "description": result["description"],
        "hashtags": result["hashtags"],
        "script": result["script"],
        "thumbnail": result.get("thumbnail"),
        "shares": None,
    }

    if not args.upload:
        print("\n[3/4] not uploading — pass --upload if you want that")
    elif not result["title"]:
        print("\n[3/4] upload skipped — no generated title (was --script used?)")
    else:
        print("\n[3/4] uploading")
        from upload import upload_video

        # upload_video exits on failure; catch that so the finished Short still
        # gets logged and can be uploaded later with upload.py.
        try:
            uploaded = upload_video(
                Path(result["output"]),
                result["title"],
                result["description"],
                result["hashtags"],
                privacy=args.privacy,
                publish_at=publish_at,
            )
            entry.update(uploaded)
            if result.get("thumbnail"):
                from upload import set_thumbnail

                ok, msg = set_thumbnail(uploaded["video_id"], Path(result["thumbnail"]))
                entry["thumbnail_set"] = ok if ok else msg
                print(f"      thumbnail: {'set on YouTube' if ok else 'not set — ' + msg}")
        except SystemExit as exc:
            print(f"      upload failed: {exc}\n      the Short is saved; retry with upload.py")

    print("\n[4/4] writing production log")
    append_log(entry)
    print(f"      {LOG_MD}")

    print(f"\n{'=' * 60}")
    print(f"  {result['title'] or '(no title)'}")
    print(f"  {result['output']}")
    print(f"  {result['width']}x{result['height']}, {result['duration']:.0f}s")
    if entry.get("url"):
        print(f"  {entry['url']}  ({entry['privacy']})")
        if entry["privacy"] == "private":
            print("\n  Private. Watch it in YouTube Studio, then publish there.")
        elif entry["privacy"] == "scheduled":
            print(f"\n  Scheduled: goes public {publish_at:%a %d %b %H:%M} {publish_at.tzname()}.")
            print("  Private until then — watch it in Studio; cancel there if it's wrong.")
    print("=" * 60)


if __name__ == "__main__":
    main()
