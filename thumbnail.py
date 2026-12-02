"""
Thumbnails for React Radar Shorts.

YouTube opened custom Shorts thumbnails to Partner Programme channels in July
2026. They don't show in the Shorts feed (96% of React Radar's views) but do
show in search, on the channel page, in subscriptions and on browse surfaces,
which is where viewers turn into subscribers.

make_thumbnail() works from the *prepared* clip, before captions are burned
in, so the picture is clean:
  1. 8 frames sampled across the clip go to Claude, which picks the most
     expressive one and writes a 2-4 word hook plus one accent word.
  2. That frame is pulled at full resolution, given a soft top scrim, and the
     hook is drawn in the caption style: Poppins ExtraBold, white, soft
     shadow, one champagne-gold word.
  3. Saved as a 1080x1920 JPEG under YouTube's 2 MB limit.
"""

from __future__ import annotations

import base64
import json
from pathlib import Path


def make_thumbnail(video: Path, workdir: Path, cfg: dict, title: str, out: Path) -> Path | None:
    """Build a thumbnail JPEG for this clip. Returns the path, or None on any failure."""
    import anthropic
    from PIL import Image, ImageDraw, ImageFilter

    import pipeline as P

    try:
        total = P.duration_of(video)
        tdir = workdir / "thumb"
        tdir.mkdir(exist_ok=True)

        # Sample frames for Claude to choose from (small, cheap to send).
        times, content = [], []
        for i in range(8):
            t = total * (0.06 + 0.88 * i / 7)
            f = tdir / f"c{i}.jpg"
            P.run(["ffmpeg", "-y", "-loglevel", "error", "-ss", f"{t:.2f}", "-i", str(video),
                   "-frames:v", "1", "-vf", "scale=288:-2", "-q:v", "6", str(f)])
            if f.exists():
                times.append(t)
                content.append({"type": "text", "text": f"frame {len(times) - 1}"})
                content.append({"type": "image", "source": {
                    "type": "base64", "media_type": "image/jpeg",
                    "data": base64.standard_b64encode(f.read_bytes()).decode()}})
        if not times:
            return None

        content.append({"type": "text", "text": (
            f"These are frames from a short animal video titled: {title!r}.\n"
            "Pick the ONE frame that makes the best thumbnail: the animal's face "
            "clearly visible and expressive (mid-reaction, mid-howl, a funny look), "
            "a person's reaction if there is one, sharp, not blurred by motion. "
            "Prefer a frame with no subtitles or text already on it.\n"
            "Some source videos have their own captions burned in. Never copy "
            "words that appear in the frames: the hook must be your own line.\n"
            "Then write a thumbnail hook of 2 to 4 words, never more than 4 "
            "(big text has to read at a glance on a phone), that creates curiosity "
            "without repeating the title, e.g. 'HE SAID NO', 'WAIT FOR IT', "
            "'SHE KNEW'. Give the single word in it to highlight in gold."
        )})

        # Not Haiku: on clips with burned-in subtitles it kept copying their
        # words as the hook despite being told not to. Sonnet follows it.
        model = cfg.get("thumbnail_model") or cfg.get("scout_model", "claude-sonnet-5")
        client = anthropic.Anthropic(api_key=cfg["anthropic_api_key"])
        response = client.messages.create(
            model=model,
            max_tokens=800,
            **P.thinking_arg(cfg, model),
            output_config={
                **P.effort_arg(cfg, model, "low"),
                "format": {"type": "json_schema", "schema": {
                    "type": "object",
                    "properties": {
                        "frame": {"type": "integer"},
                        "hook": {"type": "string"},
                        "accent": {"type": "string"},
                    },
                    "required": ["frame", "hook", "accent"],
                    "additionalProperties": False,
                }},
            },
            messages=[{"role": "user", "content": content}],
        )
        P.record_usage("thumbnail", model, response)
        if response.stop_reason == "refusal":
            return None
        data = json.loads("".join(b.text for b in response.content if b.type == "text"))
        idx = min(max(int(data["frame"]), 0), len(times) - 1)
        hook = P.strip_dashes(str(data["hook"])).strip().upper()[:40]
        accent = P._norm(str(data.get("accent", "")))

        # The chosen moment at full resolution.
        full = tdir / "full.png"
        P.run(["ffmpeg", "-y", "-loglevel", "error", "-ss", f"{times[idx]:.2f}", "-i", str(video),
               "-frames:v", "1", str(full)])
        img = Image.open(full).convert("RGBA")
        W, H = img.size
        k = W / P.TARGET_W

        # Soft dark gradient over the top 45%, so white text reads on any frame.
        col = Image.new("L", (1, H), 0)
        span = H * 0.45
        for y in range(H):
            col.putpixel((0, y), int(150 * max(0.0, 1 - y / span)))
        black = Image.new("RGBA", (W, H), (0, 0, 0, 255))
        black.putalpha(col.resize((W, H)))
        img.alpha_composite(black)

        # Hook text: same type system as the captions, but bigger.
        font_path = P.caption_font_path(cfg)
        size = int(cfg.get("thumbnail_font_size_px", 128) * k)
        usable = W - 2 * int(W * 0.07)
        words = hook.split()
        while True:
            font = P._caption_font(font_path, size)
            lines = P.wrap_words(words, font, usable)
            if len(lines) <= 2 or size < 60 * k:
                break
            size = int(size * 0.92)
        ascent, descent = font.getmetrics()
        line_h = int((ascent + descent) * 1.0)
        top = int(H * 0.11)
        space = font.getlength(" ")
        placed = []
        for row, line in enumerate(lines):
            x = (W - font.getlength(" ".join(line))) / 2
            for w in line:
                placed.append((x, top + row * line_h, w))
                x += font.getlength(w) + space

        for blur, dy, alpha in ((18 * k, 8 * k, 180), (5 * k, 3 * k, 200)):
            layer = Image.new("RGBA", (W, H), (0, 0, 0, 0))
            d = ImageDraw.Draw(layer)
            for x, y, w in placed:
                d.text((x, y + dy), w, font=font, fill=(0, 0, 0, alpha))
            img.alpha_composite(layer.filter(ImageFilter.GaussianBlur(max(1, blur))))
        gold = P._hex_rgba(cfg.get("caption_accent_color", "#F3BE5C"))
        d = ImageDraw.Draw(img)
        for x, y, w in placed:
            d.text((x, y), w, font=font,
                   fill=gold if accent and P._norm(w) == accent else (255, 255, 255, 255),
                   stroke_width=max(1, round(2 * k)), stroke_fill=(0, 0, 0, 90))

        out.parent.mkdir(parents=True, exist_ok=True)
        rgb = img.convert("RGB")
        for q in (92, 85, 75):            # YouTube rejects thumbnails over 2 MB
            rgb.save(out, "JPEG", quality=q, optimize=True)
            if out.stat().st_size < 1_900_000:
                break
        print(f"     thumbnail: frame {idx} at {times[idx]:.1f}s, hook {hook!r}")
        return out
    except Exception as exc:  # a thumbnail must never break a build
        print(f"     thumbnail skipped ({exc})")
        return None
