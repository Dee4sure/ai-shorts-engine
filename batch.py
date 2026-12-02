"""
React Radar daily batch: every clip in the inbox becomes a scheduled Short.

    python batch.py            # build, upload, schedule everything in the inbox
    python batch.py --dry-run  # just show which clip would go out on which day

Folders, inside `work_dir` from config.json (default ~/Videos/ShortsEngine):
    1-inbox    drop raw clips here
    2-done     raw clips move here once their Short is uploaded
    3-shorts   the finished Shorts

Each clip runs through make_short.py --schedule, which builds it, uploads it as
private, and sets it to go public at the next free daily slot (schedule_time /
schedule_tz in config.json). A clip is only
moved to 2-done after its upload succeeded, so anything that failed stays in
the inbox and is picked up next time. Nothing is ever deleted.

YouTube allows about 6 uploads a day on the free API quota. The batch stops at
6, and stops early if an upload fails, since that is usually the quota.
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

import make_short as M  # noqa: E402
from pipeline import load_config  # noqa: E402
from upload import next_slot  # noqa: E402

HERE = Path(__file__).parent
ROOT = M.WORK_DIR
INBOX, DONE, SHORTS = ROOT / "1-inbox", ROOT / "2-done", ROOT / "3-shorts"
VIDEO_EXT = {".mp4", ".mov", ".m4v", ".webm", ".mkv"}
DAILY_LIMIT = 6


def main() -> None:
    ap = argparse.ArgumentParser(description="Schedule every clip in the inbox.")
    ap.add_argument("--dry-run", action="store_true", help="show the plan, change nothing")
    ap.add_argument("--limit", type=int, default=DAILY_LIMIT)
    args = ap.parse_args()

    for d in (INBOX, DONE, SHORTS):
        d.mkdir(parents=True, exist_ok=True)

    # Listed once, up front: finished Shorts never land in the inbox, but a
    # fixed list means nothing added mid-run gets swept in either.
    clips = sorted(p for p in INBOX.iterdir() if p.suffix.lower() in VIDEO_EXT)
    if not clips:
        print(f"Inbox is empty: {INBOX}")
        return
    clips = clips[: args.limit]

    # Show the plan first: which clip gets which day.
    hhmm, tz = M.schedule_settings(load_config())
    taken = M.scheduled_days(tz)
    print(f"\n{len(clips)} clip(s) in the inbox. Plan:\n")
    for clip in clips:
        slot = next_slot(hhmm, taken, tz)
        taken.add(slot.date())
        print(f"  {slot:%a %d %b %H:%M} {tz}   {clip.name}")
    if args.dry_run:
        print("\nDry run, nothing built or uploaded.")
        return

    results = []
    for i, clip in enumerate(clips, 1):
        print(f"\n{'#' * 60}\n  [{i}/{len(clips)}] {clip.name}\n{'#' * 60}")
        before = len(M.read_log())
        # A separate process per clip: make_short exits on some errors, and
        # one bad clip must not take the rest of the batch down with it.
        proc = subprocess.run(
            [sys.executable, str(HERE / "make_short.py"), str(clip),
             "--schedule", "--outdir", str(SHORTS)],
            cwd=str(HERE),
        )
        rows = M.read_log()
        entry = rows[-1] if len(rows) > before else {}

        if proc.returncode == 0 and entry.get("video_id"):
            shutil.move(str(clip), str(M.unique_path(DONE / clip.name)))
            results.append(("ok", clip.name, entry))
        else:
            reason = "build failed" if not entry else "upload failed"
            results.append((reason, clip.name, entry))
            if entry:
                # Built but not uploaded: almost always the daily quota. Every
                # later clip would fail the same way, so stop here.
                print("\n  Upload failed, probably the daily YouTube quota. Stopping;"
                      "\n  the remaining clips stay in the inbox for tomorrow.")
                break

    print(f"\n{'=' * 60}\n  BATCH SUMMARY\n{'=' * 60}")
    for status, name, entry in results:
        if status == "ok":
            print(f"  OK    {entry.get('publish_at', '')[:16].replace('T', ' ')}  "
                  f"{entry.get('title')}\n        {entry.get('url')}")
        else:
            print(f"  FAIL  {name}: {status} (left in inbox)")
    left = [p.name for p in INBOX.iterdir() if p.suffix.lower() in VIDEO_EXT]
    print(f"\n  Still in inbox: {len(left)}")
    print("  Watch each one in YouTube Studio before its publish time.")


if __name__ == "__main__":
    main()
