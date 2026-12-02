"""
Upload a finished Short to YouTube.

Uploads are **private by default**. Nothing this script does makes a video
public unless you pass `--privacy public` yourself, deliberately, at the command
line. That is the point: a private upload (or a scheduled one, which stays
private until its publish time) keeps a human between the pipeline and the
audience.

First run opens a browser so you can grant access to your own channel. The token
is cached afterwards, so it only happens once.

Usage:
    python upload.py video.mp4 --title "..." --description "..." --tags "#dog,#husky"
    python upload.py video.mp4 --meta metadata.json
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

# Windows consoles default to cp1252 and mangle the dashes in these messages.
# stderr matters as much as stdout here — the setup instructions are printed by
# sys.exit(), which writes to stderr.
for _stream in (sys.stdout, sys.stderr):
    if hasattr(_stream, "reconfigure"):
        _stream.reconfigure(encoding="utf-8", errors="replace")

HERE = Path(__file__).parent
CLIENT_SECRET = HERE / "client_secret.json"
TOKEN_PATH = HERE / "token.json"

# Uploading is the only scope needed. `youtube.upload` cannot read analytics,
# cannot delete anything, and cannot touch other videos — if this token leaks,
# the blast radius is "someone can add a video to the channel".
SCOPES = ["https://www.googleapis.com/auth/youtube.upload"]

# 15 = Pets & Animals. Full list: youtube.videoCategories.list
DEFAULT_CATEGORY = "15"


def get_credentials():
    """
    Load cached credentials, refreshing or running the consent flow as needed.

    The consent flow is interactive on purpose — it opens a browser and you
    approve access to your own channel. No credential ever passes through this
    script's arguments or its output.
    """
    try:
        from google.auth.exceptions import RefreshError
        from google.auth.transport.requests import Request
        from google.oauth2.credentials import Credentials
        from google_auth_oauthlib.flow import InstalledAppFlow
    except ImportError:
        sys.exit(
            "Missing Google client libraries. Install them with:\n"
            "  pip install google-api-python-client google-auth-oauthlib"
        )

    creds = None
    if TOKEN_PATH.exists():
        creds = Credentials.from_authorized_user_file(str(TOKEN_PATH), SCOPES)

    if creds and creds.valid:
        return creds

    if creds and creds.expired and creds.refresh_token:
        try:
            creds.refresh(Request())
        except RefreshError:
            # Google revoked the saved login. While the OAuth app is in Testing
            # mode it does this to every refresh token after 7 days, which is
            # what broke uploads after the first one. Set the app aside and sign
            # in again rather than crashing; the stale token is kept, not deleted.
            stale = TOKEN_PATH.with_name("token.expired.json")
            TOKEN_PATH.replace(stale)
            print(
                "  saved YouTube login has expired — a browser will open to sign in again.\n"
                "  To stop this recurring every 7 days: Google Auth Platform -> Audience\n"
                "  -> Publish app (moves it from Testing to In production)."
            )
            creds = None

    if not (creds and creds.valid):
        if not CLIENT_SECRET.exists():
            sys.exit(
                f"No OAuth client at {CLIENT_SECRET}\n\n"
                "Set one up once, in your own Google account. Google renamed the\n"
                "'OAuth consent screen' to 'Google Auth Platform' — these are the\n"
                "current names:\n\n"
                "  1. console.cloud.google.com -> create a project\n"
                "  2. APIs & Services -> Library -> enable 'YouTube Data API v3'\n"
                "  3. Google Auth Platform -> Overview -> Get started\n"
                "       app name, support email, Audience = External\n"
                "  4. Google Auth Platform -> Audience -> Test users -> Add users\n"
                "       add the channel's account. In Testing mode ONLY listed test\n"
                "       users can authorise; skipping this fails with access_denied\n"
                "       at the very end of the browser flow.\n"
                "  5. Google Auth Platform -> Clients -> Create client\n"
                "       Application type = Desktop app -> Download JSON\n"
                f"  6. Save it as {CLIENT_SECRET}\n\n"
                "Sign in with the Google account that owns the target channel."
            )
        if os.environ.get("REACTRADAR_UNATTENDED"):
            # Nobody is at the keyboard (Task Scheduler), so a browser sign-in
            # would sit waiting until the task times out. Fail fast with the fix.
            sys.exit(
                "YouTube login has expired and this run is unattended. Run once by hand:\n"
                "  python upload.py --setup\n"
                "If this keeps happening weekly, the Google app is still in Testing:\n"
                "  Google Auth Platform -> Audience -> Publish app"
            )
        flow = InstalledAppFlow.from_client_secrets_file(str(CLIENT_SECRET), SCOPES)
        creds = flow.run_local_server(port=0)

    TOKEN_PATH.write_text(creds.to_json(), encoding="utf-8")
    # The token grants upload access to the channel; keep it out of git.
    print(f"  token cached at {TOKEN_PATH}")
    return creds


def build_description(description: str, hashtags: list[str]) -> str:
    """Hashtags go on their own line at the end, which is where YouTube reads them."""
    body = description.strip()
    if hashtags:
        body = f"{body}\n\n{' '.join(hashtags)}"
    return body[:4900]


def upload_video(
    video: Path,
    title: str,
    description: str,
    hashtags: list[str] | None = None,
    privacy: str = "private",
    category: str = DEFAULT_CATEGORY,
    made_for_kids: bool = False,
    publish_at: datetime | None = None,
) -> dict:
    """
    Upload one video. Returns {video_id, url, privacy, publish_at}.

    With publish_at, the video uploads as private and YouTube itself flips it
    to public at that moment. That is the only way the API schedules: a
    scheduled video must be private until its time.

    Resumable upload — these are 40 MB files and a dropped connection halfway
    through should not mean starting again.
    """
    try:
        from googleapiclient.discovery import build
        from googleapiclient.errors import HttpError
        from googleapiclient.http import MediaFileUpload
    except ImportError:
        sys.exit(
            "Missing Google client libraries. Install them with:\n"
            "  pip install google-api-python-client google-auth-oauthlib"
        )

    if not video.exists():
        sys.exit(f"No such file: {video}")
    if privacy not in {"private", "unlisted", "public"}:
        sys.exit(f"privacy must be private, unlisted or public — got {privacy!r}")

    hashtags = hashtags or []
    youtube = build("youtube", "v3", credentials=get_credentials())

    body = {
        "snippet": {
            "title": title,
            "description": build_description(description, hashtags),
            # YouTube wants tags without the leading '#'.
            "tags": [t.lstrip("#") for t in hashtags],
            "categoryId": category,
        },
        "status": {
            "privacyStatus": privacy,
            "selfDeclaredMadeForKids": made_for_kids,
        },
    }
    if publish_at is not None:
        body["status"]["privacyStatus"] = "private"
        body["status"]["publishAt"] = (
            publish_at.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        )
        privacy = "scheduled"

    media = MediaFileUpload(str(video), chunksize=4 * 1024 * 1024, resumable=True)
    request = youtube.videos().insert(part="snippet,status", body=body, media_body=media)

    print(f"  uploading {video.name} ({video.stat().st_size / 1e6:.1f} MB) as {privacy}")
    response = None
    last_pct = -10
    try:
        while response is None:
            status, response = request.next_chunk()
            if status:
                pct = int(status.progress() * 100)
                if pct >= last_pct + 10:
                    print(f"    {pct}%")
                    last_pct = pct
    except HttpError as exc:
        sys.exit(f"upload failed: {exc}")

    video_id = response["id"]
    return {
        "video_id": video_id,
        "url": f"https://youtu.be/{video_id}",
        "privacy": privacy,
        "publish_at": publish_at.isoformat() if publish_at else None,
    }


def set_thumbnail(video_id: str, image: Path) -> tuple[bool, str]:
    """
    Attach a custom thumbnail to an uploaded video. Returns (ok, message).

    Never raises: a refused thumbnail must not undo a good upload. The usual
    refusal is 403 "doesn't have permissions to upload and set custom video
    thumbnails", which means the channel isn't eligible yet (Shorts thumbnails
    need the Partner Programme, and any custom thumbnail needs a verified
    channel). Costs 50 quota units against the 10,000 daily.
    """
    try:
        from googleapiclient.discovery import build
        from googleapiclient.errors import HttpError
        from googleapiclient.http import MediaFileUpload
    except ImportError:
        return False, "Google client libraries missing"
    if not image or not Path(image).exists():
        return False, "no thumbnail file"
    try:
        youtube = build("youtube", "v3", credentials=get_credentials())
        youtube.thumbnails().set(
            videoId=video_id,
            media_body=MediaFileUpload(str(image), mimetype="image/jpeg"),
        ).execute()
        return True, "set"
    except HttpError as exc:
        reason = getattr(exc, "reason", "") or str(exc)
        return False, f"HTTP {exc.resp.status}: {reason}"[:200]
    except (Exception, SystemExit) as exc:
        return False, str(exc)[:200]


def get_tz(name: str):
    """
    A tzinfo for `name`, without needing the tzdata package for UTC.

    Windows has no system timezone database, so ZoneInfo needs the `tzdata`
    pip package for anything, even "UTC". The sandbox Claude tests in happened
    to have it and the real Python didn't, so the first scheduled run crashed.
    UTC needs no data at all, so it is handled directly.
    """
    if name.upper() in {"UTC", "ETC/UTC", "GMT", "Z"}:
        return timezone.utc
    from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

    try:
        return ZoneInfo(name)
    except ZoneInfoNotFoundError:
        sys.exit(f"No timezone data for {name!r}. Install it once with:  pip install tzdata")


def next_slot(hhmm: str, taken: set | None = None, tz: str = "Europe/London") -> datetime:
    """
    The next free HH:MM slot in timezone `tz`, as an aware datetime.

    `taken` is a set of dates (in `tz`) that already have a Short going out.
    Studio data showed a second upload on the same day gets ~10-50 views, so a
    busy day is skipped and the Short goes to the next empty one.

    `tz` comes from config `schedule_tz`. Europe/London keeps a slot on UK
    clocks across the clock changes; UTC keeps it fixed, so 09:00 UTC is 9am UK
    in winter and 10am UK in summer. If today's slot is less than 15 minutes
    away (or gone), use tomorrow's: YouTube needs time to finish processing.
    """
    now = datetime.now(get_tz(tz))
    hour, minute = (int(x) for x in hhmm.split(":"))
    slot = now.replace(hour=hour, minute=minute, second=0, microsecond=0)
    if slot - now < timedelta(minutes=15):
        slot += timedelta(days=1)
    taken = taken or set()
    while slot.date() in taken:
        slot += timedelta(days=1)
    return slot


def main() -> None:
    ap = argparse.ArgumentParser(description="Upload a Short to YouTube.")
    ap.add_argument("video", type=Path, nargs="?")
    ap.add_argument(
        "--setup", action="store_true",
        help="do the one-time authorisation and exit — no upload",
    )
    ap.add_argument("--title")
    ap.add_argument("--description", default="")
    ap.add_argument("--tags", default="", help="comma-separated, e.g. '#dog,#husky'")
    ap.add_argument("--meta", type=Path, help="JSON file with title/description/hashtags")
    ap.add_argument(
        "--privacy", default="private", choices=["private", "unlisted", "public"],
        help="default private — pass 'public' only when you mean it",
    )
    ap.add_argument("--category", default=DEFAULT_CATEGORY)
    args = ap.parse_args()

    if args.setup:
        # Authorise once, up front, so the first real upload isn't the thing
        # that discovers the credential is missing.
        get_credentials()
        print("\nAuthorised. token.json is cached — uploads will not ask again.")
        return

    if not args.video:
        ap.error("give a video path, or --setup to authorise for the first time")

    title, description, hashtags = args.title, args.description, []
    if args.tags:
        hashtags = [t.strip() for t in args.tags.split(",") if t.strip()]

    if args.meta:
        meta = json.loads(args.meta.read_text(encoding="utf-8"))
        title = title or meta.get("title")
        description = description or meta.get("description", "")
        hashtags = hashtags or meta.get("hashtags", [])

    if not title:
        sys.exit("a --title is required (or supply one via --meta)")

    result = upload_video(
        args.video.resolve(), title, description, hashtags,
        privacy=args.privacy, category=args.category,
    )
    print(f"\ndone: {result['url']}  ({result['privacy']})")
    if result["privacy"] == "private":
        print("It is private. Review it in YouTube Studio, then publish there.")


if __name__ == "__main__":
    main()
