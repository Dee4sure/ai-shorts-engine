"""
React Radar daily engine: picks one clip from the source channels, builds it,
and schedules it for the next free daily slot. Meant to run once a day from
Windows Task Scheduler (see register_daily_task.ps1), but safe to run by hand:

    python daily.py            # do tonight's run
    python daily.py --dry-run  # pick and score a clip, build/upload nothing

What one run does:
1. Checks the queue. If `queue_days` Shorts are already scheduled ahead, it
   stops; there's no point stacking up a week of posts from one night.
2. Takes the next channel in rotation from sources.json. One creator per day
   keeps the feed varied and avoids leaning on any single creator.
3. Lists that channel's recent Shorts, drops anything already used or already
   rejected, ranks the rest by views per day, and scores the top few.
4. If the best clears the channel's min_score, it runs make_short.py on it:
   download the master, smart-edit, voiceover, captions, upload as private,
   schedule. If not, it tries the next channel.
5. Records the clip as used, so it can never be posted twice, and writes a
   line to content/daily-engine-log.md.

Every scheduled Short stays private until its publish time, so there is always
a window to watch it in Studio and cancel.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

import harvest  # noqa: E402
import make_short as M  # noqa: E402
from pipeline import load_config  # noqa: E402
from upload import next_slot  # noqa: E402

HERE = Path(__file__).parent
SOURCES = HERE / "sources.json"
STATE = M.DATA_DIR / "daily-engine-state.json"
RUN_LOG = M.DATA_DIR / "daily-engine-log.md"
SHORTS = M.WORK_DIR / "3-shorts"
LOCK = HERE / ".daily.lock"

SCORE_PER_CHANNEL = 3     # previews scored per channel tried (~1p each)
ENRICH_PER_CHANNEL = 8    # metadata lookups to find durations and dates


def load_state() -> dict:
    if STATE.exists():
        return json.loads(STATE.read_text(encoding="utf-8"))
    return {"next_channel": 0, "used": [], "rejected": {}}


def save_state(state: dict) -> None:
    STATE.write_text(json.dumps(state, indent=1, ensure_ascii=False), encoding="utf-8")


def log_line(text: str) -> None:
    """Append to the human-readable run log, newest at the bottom."""
    if not RUN_LOG.exists():
        RUN_LOG.write_text(
            "# React Radar daily engine log\n\nOne line per run. Written by daily.py.\n\n",
            encoding="utf-8",
        )
    stamp = datetime.now().strftime("%Y-%m-%d %H:%M")
    with RUN_LOG.open("a", encoding="utf-8") as fh:
        fh.write(f"- {stamp}  {text}\n")
    print(text)


def used_ids(state: dict) -> set[str]:
    """Everything already posted, from the state file and the production log."""
    ids = set(state["used"])
    for row in M.read_log():
        if row.get("source_id"):
            ids.add(row["source_id"])
    return ids


def future_scheduled() -> int:
    """Shorts scheduled but not yet public: publish time still in the future."""
    now = datetime.now(timezone.utc)
    count = 0
    for row in M.read_log():
        try:
            if row.get("publish_at") and datetime.fromisoformat(row["publish_at"]) > now:
                count += 1
        except ValueError:
            continue
    return count


def best_clip(
    channel: dict, skip: set[str], cfg: dict, bad_words: list[str]
) -> tuple[str, int, dict] | None:
    """Score this channel's best unused recent Shorts; return (id, score, info) or None."""
    url = f"https://www.youtube.com/channel/{channel['id']}"
    # Creators' own announcements ("YouTube suspended our monetization...")
    # are talking heads, not moments, and reposting someone's appeal is a bad
    # look. The scorer let one through at 7/10, so filter by title before paying
    # to score.
    entries = [
        e for e in harvest.search(None, url, 30)
        if e["id"] not in skip
        and not any(w in (e.get("title") or "").lower() for w in bad_words)
    ]
    if not entries:
        print("  nothing new on this channel")
        return None

    ranked = []
    for e in entries[:ENRICH_PER_CHANNEL]:
        full = harvest.enrich(e["id"])
        if not full:
            continue
        dur = full.get("duration") or 0
        if not (8 <= dur <= 75):
            continue
        ranked.append({
            "id": e["id"],
            "title": full.get("title", ""),
            "vpd": harvest.views_per_day(full.get("view_count") or 0, full.get("upload_date")),
        })
    ranked.sort(key=lambda r: r["vpd"], reverse=True)

    best = None
    for r in ranked[:SCORE_PER_CHANNEL]:
        preview = harvest.download_preview(r["id"], harvest.PREVIEW_DIR)
        if not preview:
            continue
        result = harvest.score(preview, cfg) or {}
        s = int(result.get("overall", 0))
        print(f"  {s}/10  {r['id']}  {r['title'][:60]}")
        r["score"] = s
        if best is None or s > best["score"]:
            best = r
    if best is None:
        return None
    return best["id"], best["score"], best


def upload_pending(state: dict, hhmm: str, tz: str, limit: int) -> tuple[int, bool]:
    """
    Upload Shorts that were built on an earlier run but whose upload failed.

    Before this, a failed upload (expired login, 25-28 Nov 2026) threw the
    finished Short away: the clip was marked used and the next run paid to
    build a new one. Now its id goes in state["pending"], and the next run
    uploads the saved file first. Returns (uploaded, all_ok).
    """
    from upload import upload_video

    made = 0
    for vid in list(state.get("pending", [])):
        if made >= limit:
            break
        rows = M.read_log()
        idx = next((n for n in range(len(rows) - 1, -1, -1)
                    if rows[n].get("source_id") == vid and not rows[n].get("video_id")), None)
        if idx is None or not Path(rows[idx]["output"]).exists():
            state["pending"].remove(vid)   # nothing left to upload
            continue
        row = rows[idx]
        slot = next_slot(hhmm, M.scheduled_days(tz), tz)
        print(f"\npending upload: {row.get('title')} -> {slot:%a %d %b %H:%M} {tz}")
        try:
            res = upload_video(Path(row["output"]), row.get("title") or "",
                               row.get("description") or "", row.get("hashtags") or [],
                               publish_at=slot)
        except SystemExit as exc:
            log_line(f"FAIL pending {vid}: upload failed ({str(exc).splitlines()[0]})")
            return made, False
        row.update(res)
        if row.get("thumbnail"):
            from upload import set_thumbnail

            ok, msg = set_thumbnail(res["video_id"], Path(row["thumbnail"]))
            row["thumbnail_set"] = ok if ok else msg
        rows[idx] = row
        M.LOG_JSONL.write_text(
            "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
        M.render_log()
        state["pending"].remove(vid)
        save_state(state)
        made += 1
        log_line(f"OK  pending {vid} -> {res.get('url')} at "
                 f"{(res.get('publish_at') or '')[:16].replace('T', ' ')} | {row.get('title')}")
    return made, True


def main() -> None:
    ap = argparse.ArgumentParser(description="React Radar daily engine.")
    ap.add_argument("--dry-run", action="store_true", help="pick and score only")
    args = ap.parse_args()

    # A second copy starting while one is mid-build (a manual run overlapping
    # the scheduled one) would double-post. The lock prevents that.
    if LOCK.exists() and (datetime.now().timestamp() - LOCK.stat().st_mtime) < 3 * 3600:
        print("Another run is in progress (or crashed under 3h ago). Exiting.")
        return
    LOCK.write_text(str(datetime.now()), encoding="utf-8")

    try:
        cfg = load_config()
        hhmm, tz = M.schedule_settings(cfg)
        # Keep `queue_days` Shorts waiting ahead. The laptop slept through
        # 19-22 Nov 2026 and, filling only one day per run, the channel went
        # four days without a post. Topping up to 3 ahead means a few nights
        # asleep cost nothing.
        queue_days = cfg.get("queue_days", 3)
        max_per_run = cfg.get("max_uploads_per_run", 3)

        queued = future_scheduled()
        if queued >= queue_days:
            log_line(f"skipped: {queued} Shorts already queued (queue_days={queue_days})")
            return

        source_cfg = json.loads(SOURCES.read_text(encoding="utf-8"))
        sources = source_cfg["channels"]
        bad_words = [w.lower() for w in source_cfg.get("skip_title_words", [])]
        state = load_state()
        skip = used_ids(state)
        for ids in state["rejected"].values():
            skip.update(ids)

        state.setdefault("pending", [])
        made = 0
        if state["pending"] and not args.dry_run:
            made, ok = upload_pending(state, hhmm, tz, max_per_run)
            if not ok:
                save_state(state)
                return

        attempts = 0
        i = state["next_channel"] % len(sources)
        # Each channel gets at most two goes per run, so a run always ends.
        while (future_scheduled() < queue_days and made < max_per_run
               and attempts < 2 * len(sources)):
            channel = sources[i]
            i = (i + 1) % len(sources)
            attempts += 1

            slot = next_slot(hhmm, M.scheduled_days(tz), tz)
            print(f"\nnext slot: {slot:%a %d %b %H:%M} {tz}")
            print(f"== {channel['name']} (needs {channel['min_score']}/10)")
            pick = best_clip(channel, skip, cfg, bad_words)
            if not pick:
                continue
            vid, score, info = pick
            if score < channel["min_score"]:
                # Remember the rejects so tomorrow doesn't pay to score them again.
                state["rejected"].setdefault(channel["id"], []).append(vid)
                skip.add(vid)
                print(f"  best was {score}/10, below the bar, trying the next channel")
                continue

            if args.dry_run:
                print(f"\nDRY RUN: would build {vid} ({score}/10) from {channel['name']} "
                      f"for {slot:%a %d %b %H:%M} {tz}")
                return

            credit = (f"Original video by {channel['name']}: "
                      f"https://www.youtube.com/shorts/{vid}")
            before = len(M.read_log())
            proc = subprocess.run(
                [sys.executable, str(HERE / "make_short.py"),
                 f"https://www.youtube.com/watch?v={vid}",
                 "--schedule", "--outdir", str(SHORTS), "--credit", credit],
                cwd=str(HERE),
            )
            rows = M.read_log()
            entry = rows[-1] if len(rows) > before else {}

            # Used either way: a clip that failed to build will probably fail
            # again, and retrying it nightly would block the rotation.
            state["used"].append(vid)
            skip.add(vid)
            state["next_channel"] = i
            save_state(state)

            if proc.returncode == 0 and entry.get("video_id"):
                made += 1
                when = (entry.get("publish_at") or "")[:16].replace("T", " ")
                log_line(f"OK  {channel['name']} {vid} ({score}/10) -> "
                         f"{entry.get('url')} at {when} | {entry.get('title')}")
            elif entry:
                # Built but not uploaded: the quota or the YouTube login. Keep
                # the finished Short for the next run, and stop, since every
                # further attempt would fail the same way.
                state["pending"].append(vid)
                save_state(state)
                log_line(f"FAIL {channel['name']} {vid} ({score}/10): upload failed, "
                         "saved for the next run (quota or YouTube login)")
                break
            else:
                # Build failed (a download glitch, usually): try another clip
                # rather than leave the day empty.
                log_line(f"FAIL {channel['name']} {vid} ({score}/10): build failed, "
                         "trying the next channel")

        save_state(state)
        if made == 0:
            log_line("nothing scheduled this run")

    finally:
        LOCK.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
