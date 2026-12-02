# AI Shorts Engine

An autonomous pipeline that turns short video clips into finished, captioned,
voiced YouTube Shorts, and publishes one a day without anyone at the keyboard.

Every evening it picks a clip, edits it down to a coherent story, writes and
records commentary, burns in styled captions with emoji, mixes in music, makes
a thumbnail, uploads, and schedules the Short for the next free morning slot. It
was built for, and runs, a live animal-Shorts channel.

**Stack:** Python · Claude (vision + structured outputs) · OpenAI TTS · Whisper
(Groq) · Demucs · ffmpeg · Pillow · yt-dlp · YouTube Data API · Windows Task Scheduler

## Demo

<table>
<tr>
<td><img src="docs/demo.gif" alt="Raw clip next to the finished Short: same footage, with word-timed captions and the AI voiceover's lines" width="468"></td>
<td><img src="docs/demo-thumbnail.jpg" alt="Generated thumbnail: close-up of the husky with the hook NOT ME!" width="234"></td>
</tr>
<tr>
<td align="center"><sub><b>Raw clip → finished Short</b> (first 6 seconds, no sound in a GIF): the AI voiceover plays over the muted clip, captioned word by word</sub></td>
<td align="center"><sub><b>Generated thumbnail</b>: best frame picked by Claude, hook written for it</sub></td>
</tr>
</table>

Full Short: [youtube.com/shorts/O30UIu98F5Q](https://www.youtube.com/shorts/O30UIu98F5Q).
Original footage by [Maya Husky](https://www.youtube.com/shorts/BRWBNBk7Z_s),
shown here to demonstrate the pipeline.

---

## What one Short goes through

```mermaid
flowchart LR
    A[Source channels] -->|yt-dlp, views/day| B[Rank candidates]
    B -->|Claude vision| C[Score 0-10]
    C -->|clears bar| D[Download master]
    D --> E[Smart edit<br/>Claude + Whisper<br/>cuts between words]
    E --> F[Commentary<br/>title, hashtags]
    F --> G[Voiceover<br/>TTS, 1.2x, pauses cut]
    E --> H[Demucs<br/>remove music]
    G & H --> I[Assemble<br/>two-pass format]
    I --> J[Music<br/>ducked under speech]
    J --> K[Captions<br/>Pillow-rendered + emoji]
    F --> L[Thumbnail<br/>best frame + hook]
    K & L --> M[Upload + schedule<br/>YouTube Data API]
```

| Step | What happens | Tooling |
|---|---|---|
| **Discover** | Rotates through a list of source channels and ranks their recent Shorts by *views per day*, not total views, so it catches clips that are still spreading | yt-dlp |
| **Score** | Five frames per candidate go to Claude, which rates legibility, camera stability, a person in frame, and a visible payoff. Only clips that clear the channel's bar get built | Claude vision, JSON-schema output |
| **Smart edit** | Long clips are cut to ≤46s. Claude sees timestamped frames *and* the timed transcript, picks 1–4 pieces in story order (setup → build → payoff), and every cut is snapped to a gap between words | Claude, Whisper word timestamps, ffmpeg |
| **Commentary** | One call writes the voiceover script, title, description and hashtags from the frames and transcript | Claude |
| **Voiceover** | Text-to-speech, sped up 1.2× with silences removed | OpenAI `gpt-4o-mini-tts`, ffmpeg |
| **Clean audio** | Source-separation strips the original music and keeps only the voices | Demucs |
| **Assemble** | Voiceover over the muted clip, then the clip replays with its own sound. Hard cap 59s | ffmpeg |
| **Music** | Your own track, ducked automatically under speech via sidechain compression | ffmpeg `sidechaincompress` |
| **Captions** | Word-timed, 3 words per line, sentence case, Poppins with a soft shadow, one gold accent word, colour emoji above | Whisper, Pillow, ffmpeg concat overlay |
| **Thumbnail** | Claude picks the most expressive frame and writes a ≤4-word hook, rendered in the caption style | Claude, Pillow |
| **Publish** | Uploads as private with `publishAt`, so YouTube makes it public at the scheduled slot. One per day, never two | YouTube Data API v3 |

---

## Design decisions (and why)

These came from reading the channel's own YouTube Studio data, not guesswork.

- **One Short per day, never more.** On every day with two uploads, one got the
  ~1k-view test batch and the other got 10–50 views. The scheduler reads its
  own log and always takes the next *empty* day.
- **A quality bar before building.** The scoring rubric was calibrated
  against the channel's real winners and losers. A clip costs about 4p to build,
  and a weak one costs a whole day's slot.
- **Views per day, not total views,** when ranking candidates. A clip with 50k
  views in two days is still travelling; one with 2M over three years is done.
- **Captions drawn by Pillow, not libass.** ffmpeg's subtitle renderer can't do
  a real blurred shadow, colour emoji, or a per-word colour. Each caption is
  rendered to a transparent PNG and the PNGs are strung into one timed overlay
  with the concat demuxer: one overlay, however many captions.
- **Transcribe sources separately.** Whisper on the mixed voiceover + clip track
  silently dropped 23 seconds of speech. Transcribing each clean source and
  merging them on the timeline fixed it.
- **Cut between words.** Edit points are snapped to gaps in the word
  timestamps, so nobody is cut off mid-sentence.
- **Runs on a home machine, not a VPS.** YouTube blocks yt-dlp from
  datacentre IPs. A residential connection plus Task Scheduler (with wake
  timers) is more reliable here than a server.
- **Built to survive being left alone:**
  - keeps up to 10 days queued, so a laptop asleep for a few nights leaves no gaps
  - a failed build moves on to the next channel
  - a failed upload keeps the finished Short and retries it first next run
  - downloads retry
  - an expired login fails fast instead of hanging on a browser prompt
  - a lock file prevents double runs

**Cost:** about $0.03–0.05 of model usage per Short. Every run prints the real
per-call token spend from the API.

---

## Files

| File | Role |
|---|---|
| `pipeline.py` | Builds one Short from one clip: edit, voiceover, audio, assembly, music, captions |
| `thumbnail.py` | Frame selection and thumbnail rendering |
| `harvest.py` | Discovery and scoring of candidate clips |
| `make_short.py` | One clip → built, named, uploaded/scheduled, logged |
| `upload.py` | YouTube OAuth, resumable upload, scheduling, thumbnails |
| `daily.py` | The unattended engine: queue check, channel rotation, retries |
| `batch.py` | Manual route: everything in an inbox folder → consecutive days |
| `run_daily.bat`, `register_daily_task.ps1` | Windows Task Scheduler wiring |

---

## Setup

Requires Python 3.12+, `ffmpeg`/`ffprobe` and `yt-dlp` on PATH.

```bash
pip install -r requirements.txt
cp config.example.json config.json      # add your API keys
cp sources.example.json sources.json    # list the channels you'll clip from
```

1. Put `Poppins-ExtraBold.ttf` in `fonts/` (see `fonts/README.md`).
2. Create an OAuth **Desktop** client in Google Cloud with the YouTube Data API
   enabled, save it as `client_secret.json`, then authorise once with
   `python upload.py --setup`. Publish the OAuth app to **In production**, or
   Google expires the login every 7 days.
3. Try it:
   ```bash
   python pipeline.py clip.mp4                  # build only, nothing uploaded
   python make_short.py clip.mp4 --schedule     # build, upload, schedule
   python daily.py --dry-run                    # see what tonight's run would pick
   ```
4. Automate: `.\register_daily_task.ps1` (Windows) registers the nightly run.

Every setting is in `config.json`: models, voice, speed, caption style, format,
schedule time and timezone, queue length, and folders.

---

## Responsible use

This tool edits and republishes video, so **only use footage you own or have
permission to use.** Repeated copyright strikes end YouTube channels, and can
take down other channels run by the same person. The engine credits the original
creator in every description, keeps uploads private until their scheduled time
so a human can review them, and only uses music from a folder you control.

## License

MIT, see [LICENSE](LICENSE).
