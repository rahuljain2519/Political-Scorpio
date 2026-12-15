from pathlib import Path
from datetime import datetime, timezone
import os, json, re, subprocess, argparse, asyncio, html, textwrap, base64
from difflib import SequenceMatcher

import requests
import feedparser
import numpy as np
import cv2
from PIL import Image, ImageDraw, ImageFont, ImageFilter
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "output"
ASSETS = ROOT / "assets"
OUT.mkdir(exist_ok=True)
ASSETS.mkdir(exist_ok=True)
load_dotenv(ROOT / ".env")

MODEL = os.getenv("OLLAMA_MODEL", "llama3.2:3b")
OLLAMA_URL = os.getenv("OLLAMA_URL", "http://localhost:11434/api/generate")
VOICE = os.getenv("EDGE_VOICE", "hi-IN-MadhurNeural")
CHANNEL = os.getenv("CHANNEL_NAME", "POLITICAL SCORPIO")
CLOUDFLARE_ACCOUNT_ID = os.getenv("CLOUDFLARE_ACCOUNT_ID", "")
CLOUDFLARE_API_TOKEN = os.getenv("CLOUDFLARE_API_TOKEN", "")
CLOUDFLARE_FLUX_MODEL = "@cf/black-forest-labs/flux-1-schnell"
CLOUDFLARE_TEXT_MODEL = os.getenv("CLOUDFLARE_TEXT_MODEL", "@cf/meta/llama-3.1-8b-instruct")
WIDTH, HEIGHT = 1080, 1920
FPS = 30
TRANSITION_SECONDS = 0.35

KEYWORDS = [
    "राजनीति", "सरकार", "प्रधानमंत्री", "मोदी", "भाजपा", "बीजेपी",
    "कांग्रेस", "राहुल गांधी", "संसद", "लोकसभा", "राज्यसभा", "चुनाव",
    "विधानसभा", "मुख्यमंत्री", "मंत्री", "नीति", "विपक्ष", "चुनाव आयोग",
    "यूपी", "उत्तर प्रदेश", "दिल्ली", "मंत्रालय", "politics", "bjp",
    "congress", "parliament", "election", "government", "minister",
    "policy", "opposition", "lok sabha", "rajya sabha"
]

def log(message):
    print(message, flush=True)

def clean_html(value):
    value = re.sub(r"<[^>]+>", " ", value or "")
    value = html.unescape(value)
    return re.sub(r"\s+", " ", value).strip()

def parse_published(entry):
    parsed = entry.get("published_parsed") or entry.get("updated_parsed")
    if not parsed:
        return ""
    try:
        from time import mktime
        return datetime.fromtimestamp(mktime(parsed), timezone.utc).isoformat()
    except Exception:
        return ""

def fetch_news():
    feeds_file = ROOT / "feeds.json"
    if not feeds_file.exists():
        raise FileNotFoundError("feeds.json was not found in the project folder.")
    urls = json.loads(feeds_file.read_text(encoding="utf-8"))
    items, seen = [], set()
    for url in urls:
        try:
            feed = feedparser.parse(url)
            source_name = feed.feed.get("title", url)
            for entry in feed.entries[:30]:
                title = clean_html(entry.get("title", ""))
                link = entry.get("link", "")
                summary = clean_html(entry.get("summary", entry.get("description", "")))
                image_url = ""
                media = entry.get("media_thumbnail") or entry.get("media_content") or []
                if media and isinstance(media, list):
                    image_url = media[0].get("url", "")
                if not image_url:
                    for enc in entry.get("enclosures", []):
                        if str(enc.get("type", "")).startswith("image/"):
                            image_url = enc.get("href") or enc.get("url", "")
                            break
                key = title.lower()
                combined = (title + " " + summary).lower()
                if not title or not link or key in seen:
                    continue
                if not any(word.lower() in combined for word in KEYWORDS):
                    continue
                seen.add(key)
                items.append({
                    "title": title,
                    "link": link,
                    "summary": summary[:1200],
                    "image_url": image_url,
                    "source": source_name,
                    "published": parse_published(entry)
                })
        except Exception as exc:
            log(f"Feed warning ({url}): {exc}")
    # Prefer recent entries when feeds provide publication dates.
    items.sort(key=lambda x: x.get("published", ""), reverse=True)
    return items[:20]

def source_text(items):
    return "\n".join(
        f"[S{i+1}] {x['title']}\nSummary: {x['summary']}\nPublisher: {x['source']}\nURL: {x['link']}"
        for i, x in enumerate(items[:8])
    )

def safe_fallback(items):
    first = items[0]
    title = first["title"]
    summary = first.get("summary", "")
    detail = summary if summary else "इस रिपोर्ट के उपलब्ध शीर्षक में इतना ही विवरण दिया गया है।"
    narration = (
        f"आज की राजनीतिक खबर है: {title}। "
        f"उपलब्ध रिपोर्ट के अनुसार, {detail[:360]}। "
        "यह जानकारी अभी उपलब्ध समाचार सामग्री पर आधारित है। "
        "पूरी तस्वीर समझने के लिए मूल रिपोर्ट और संबंधित आधिकारिक बयान पढ़ना जरूरी है। "
        "इस मुद्दे पर सरकार और संबंधित पक्षों से पारदर्शी जानकारी मिलनी चाहिए। "
        "आप इस खबर को कैसे देखते हैं? अपनी राय कमेंट में बताइए।"
    )
    return {
        "headline": title[:70],
        "hook": "इस राजनीतिक खबर में जानिए क्या सामने आया।",
        "narration": narration,
        "visual_points": ["रिपोर्ट में क्या कहा गया?", "उपलब्ध जानकारी", "किस बात की पुष्टि जरूरी है?", "जवाबदेही का सवाल"],
        "cta": "आपकी राय क्या है? कमेंट करें।",
        "sources_used": [1],
        "generation_note": "Deterministic fallback: Ollama output unavailable or failed validation."
    }

def validate_script(data, items):
    required = ("headline", "hook", "narration", "visual_points", "cta")
    if not isinstance(data, dict) or any(k not in data for k in required):
        raise ValueError("The model response is missing required JSON fields.")
    for key in ("headline", "hook", "narration", "cta"):
        if not isinstance(data[key], str) or not data[key].strip():
            raise ValueError(f"Invalid or empty field: {key}")
    if not isinstance(data["visual_points"], list) or len(data["visual_points"]) < 3:
        raise ValueError("At least three visual_points are required.")
    if len(data["narration"]) < 160:
        raise ValueError("Narration is too short.")
    # Reject numeric claims not found in the supplied RSS material.
    source_blob = source_text(items[:8]).lower()
    numerals = set(re.findall(r"\d[\d,\.%]*", data["narration"]))
    unsupported = [n for n in numerals if n.lower() not in source_blob]
    if unsupported:
        raise ValueError("Narration contains numeric claims absent from source snippets: " + ", ".join(unsupported))
    used = data.get("sources_used", [1])
    if not isinstance(used, list) or not used:
        raise ValueError("sources_used must be a non-empty list.")
    if any(not isinstance(i, int) or i < 1 or i > min(8, len(items)) for i in used):
        raise ValueError("sources_used contains an invalid source number.")
    data["sources_used"] = sorted(set(used))
    data["visual_points"] = [str(x)[:90] for x in data["visual_points"][:4]]
    return data

def make_cloudflare_script(items):
    if not CLOUDFLARE_ACCOUNT_ID or not CLOUDFLARE_API_TOKEN:
        raise RuntimeError("Cloudflare text credentials are not configured.")

    prompt = """You write Hindi political news explainers for Political Scorpio.
Use ONLY facts explicitly present in the supplied source titles and summaries.
Never fill gaps from memory. Do not invent names, allegations, dates, figures, quotes, motives, reactions, or outcomes.
Write natural spoken Hindi in Devanagari for a 35-45 second Short.
Return ONLY valid JSON with: headline, hook, narration, visual_points, cta, sources_used.
headline must contain 5-7 short evidence-based Hindi words.
visual_points must contain exactly 4 short Hindi strings.
sources_used must contain source numbers already present in SOURCE MATERIAL.
"""
    endpoint = (
        f"https://api.cloudflare.com/client/v4/accounts/{CLOUDFLARE_ACCOUNT_ID}"
        f"/ai/run/{CLOUDFLARE_TEXT_MODEL}"
    )
    prompt += """narration must be 80-105 Hindi words and must not contain any digits unless they appear in the sources.
Output format (double quotes, no markdown, no extra text):
{"headline": "...", "hook": "...", "narration": "...", "visual_points": ["...", "...", "...", "..."], "cta": "...", "sources_used": [1]}
"""
    last_error = None
    for attempt in range(1, 4):
        try:
            response = requests.post(
                endpoint,
                headers={
                    "Authorization": f"Bearer {CLOUDFLARE_API_TOKEN}",
                    "Content-Type": "application/json",
                },
                json={
                    "messages": [
                        {"role": "system", "content": prompt},
                        {"role": "user", "content": "SOURCE MATERIAL:\n" + source_text(items[:8])},
                    ],
                    "max_tokens": 2048,
                    "temperature": 0.2,
                    "stream": False,
                },
                timeout=180,
            )
            if not response.ok:
                try:
                    detail = response.json()
                except Exception:
                    detail = response.text[:1500]
                raise RuntimeError(f"Cloudflare text HTTP {response.status_code}: {detail}")

            payload = response.json()
            if payload.get("success") is False:
                raise RuntimeError(str(payload.get("errors") or payload))
            data = validate_script(_parse_model_json(payload.get("result", {}).get("response", "")), items)
            data["generation_note"] = "Cloudflare text draft based on RSS titles/snippets. Claims require human verification."
            return data
        except Exception as exc:
            last_error = exc
            log(f"Cloudflare script attempt {attempt}/3 failed: {exc}")
    raise RuntimeError(f"Cloudflare script failed after 3 attempts: {last_error}")


def _parse_model_json(raw):
    """Extract a JSON object from a model reply that may include markdown or extra text."""
    if isinstance(raw, dict):
        return raw
    text = str(raw or "").strip()
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text, flags=re.IGNORECASE)
    start, end = text.find("{"), text.rfind("}")
    if start == -1 or end <= start:
        raise ValueError("No JSON object in model reply: " + text[:300])
    candidate = text[start:end + 1]
    try:
        return json.loads(candidate)
    except json.JSONDecodeError:
        # Common model slips: smart quotes and trailing commas.
        fixed = candidate.replace("“", '"').replace("”", '"')
        fixed = re.sub(r",\s*([}\]])", r"\1", fixed)
        try:
            return json.loads(fixed)
        except json.JSONDecodeError as exc:
            raise ValueError(f"Invalid JSON from model ({exc}): " + candidate[:300])


def make_script(items):
    if os.getenv("GITHUB_ACTIONS") or os.getenv("CLOUDFLARE_TEXT_MODE") == "1":
        try:
            return make_cloudflare_script(items)
        except Exception as exc:
            log(f"Cloudflare script generation warning: {exc}")
        if os.getenv("GITHUB_ACTIONS"):
            log("Ollama is not available on GitHub Actions; using the cautious source-based fallback.")
            return safe_fallback(items)

    prompt = """You write Hindi political news explainers for Political Scorpio.
Use ONLY facts explicitly present in the supplied source titles and summaries.
The supplied RSS snippets may be incomplete. Never fill gaps from memory.
Do NOT invent names, allegations, dates, figures, quotes, motives, reactions, or outcomes.
Do not imply an allegation is proven. Attribute claims to the report/source.
If the snippets do not contain enough information, say that details are limited and use a cautious explainer.
No partisan persuasion, no inflammatory labels, no invented controversy, and no prediction of election results.
Use a bold, evidence-based Hindi broadcast tone like premium news thumbnails, but never exaggerate the source.
Write natural spoken Hindi in Devanagari for a 35-45 second Short.
Return ONLY valid JSON with:
headline (5-7 short, evidence-based Hindi words),
hook,
narration (about 80-105 Hindi words),
visual_points (exactly 4 punchy Hindi strings, each 4-8 words),
cta,
sources_used (list of source numbers such as [1,2]).
Use source numbers from [S1]... in the supplied material. Do not include facts from unused sources.
"""
    payload = {
        "model": MODEL,
        "prompt": prompt + "\n\nSOURCE MATERIAL:\n" + source_text(items[:8]),
        "stream": False,
        "format": "json",
        "options": {"temperature": 0.15, "top_p": 0.8}
    }
    try:
        response = requests.post(OLLAMA_URL, json=payload, timeout=240)
        response.raise_for_status()
        raw = response.json().get("response", "{}")
        data = validate_script(json.loads(raw), items)
        data["generation_note"] = "AI draft based on RSS titles/snippets. Claims still require human verification against original articles."
        return data
    except Exception as exc:
        log(f"Script generation/validation warning: {exc}")
        log("Using a cautious source-based fallback instead of an unvalidated AI script.")
        return safe_fallback(items)



# Edge-based Hindi text renderer. Pillow remains responsible for graphics.
EDGE_TEXT_ITEMS = []
def _find_browser():
    """Find a Chromium-based browser for Hindi text shaping (Edge on Windows, Chrome on Linux)."""
    import shutil
    candidates = [
        os.getenv("BROWSER_EXE", ""),
        r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
        r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
    ]
    for name in ("google-chrome", "google-chrome-stable", "chromium", "chromium-browser", "microsoft-edge"):
        candidates.append(shutil.which(name) or "")
    for candidate in candidates:
        if candidate and Path(candidate).exists():
            return Path(candidate)
    return Path(r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe")

EDGE_EXE = _find_browser()
BROWSER_FONTS = "'Nirmala UI','Noto Sans Devanagari','Noto Sans',Arial,sans-serif"

def load_font(size, bold=False):
    """Load font metadata; actual Hindi shaping is handled by Microsoft Edge."""
    candidates = [
        "/usr/share/fonts/truetype/noto/NotoSansDevanagari-Bold.ttf" if bold else "/usr/share/fonts/truetype/noto/NotoSansDevanagari-Regular.ttf",
        "/usr/share/fonts/opentype/noto/NotoSansDevanagari-Bold.ttf" if bold else "/usr/share/fonts/opentype/noto/NotoSansDevanagari-Regular.ttf",
        r"C:\Windows\Fonts\NirmalaB.ttf" if bold else r"C:\Windows\Fonts\Nirmala.ttf",
        r"C:\Windows\Fonts\NirmalaUI-Bold.ttf" if bold else r"C:\Windows\Fonts\NirmalaUI.ttf",
        r"C:\Windows\Fonts\Nirmala.ttc",
        r"C:\Windows\Fonts\mangal.ttf",
        r"C:\Windows\Fonts\arialbd.ttf" if bold else r"C:\Windows\Fonts\arial.ttf",
    ]
    for candidate in candidates:
        if Path(candidate).exists():
            try:
                font = ImageFont.truetype(candidate, size)
                font.requested_bold = bold
                return font
            except Exception:
                pass
    raise RuntimeError("No usable Windows font found.")

def _css_color(color):
    if isinstance(color, str):
        return color
    return "rgb({},{},{})".format(*color[:3])

def draw_hi(draw, xy, text, font, fill, anchor=None,
            stroke_width=0, stroke_fill=None):
    """Queue text for correctly shaped Hindi rendering by Edge."""
    EDGE_TEXT_ITEMS.append({
        "kind": "single",
        "x": xy[0],
        "y": xy[1],
        "text": str(text),
        "size": font.size,
        "color": _css_color(fill),
        "anchor": anchor,
        "stroke": stroke_width,
        "stroke_color": _css_color(stroke_fill or (0, 0, 0)),
        "bold": getattr(font, "requested_bold", "bold" in font.getname()[1].lower()),
    })

def wrap_text(draw, text, font, max_width):
    """Compatibility helper; final line wrapping is performed by Edge."""
    words = str(text).split()
    lines, current = [], ""
    for word in words:
        trial = (current + " " + word).strip()
        try:
            width = font.getlength(trial)
        except Exception:
            width = len(trial) * font.size * 0.65
        if width <= max_width or not current:
            current = trial
        else:
            lines.append(current)
            current = word
    if current:
        lines.append(current)
    return lines or [""]

def draw_wrapped(draw, text, xy, font, fill, max_width,
                 max_lines=4, line_gap=18, align="left"):
    """Queue a fixed-width Hindi text box for Edge."""
    EDGE_TEXT_ITEMS.append({
        "kind": "wrapped",
        "x": xy[0],
        "y": xy[1],
        "width": max_width,
        "text": str(text),
        "size": font.size,
        "color": _css_color(fill),
        "max_lines": max_lines,
        "line_height": font.size + line_gap,
        "align": align,
        "bold": getattr(font, "requested_bold", "bold" in font.getname()[1].lower()),
    })
    return xy[1] + max_lines * (font.size + line_gap)

_BROWSER_WARNED = []

def render_edge_text(base):
    """Render queued scene text with a browser when available, otherwise use Pillow."""
    if not EDGE_TEXT_ITEMS:
        return base
    if EDGE_EXE.exists():
        try:
            return _render_browser_text(base)
        except Exception as exc:
            if not _BROWSER_WARNED:
                log(f"Browser text rendering unavailable, using Pillow: {exc}")
                _BROWSER_WARNED.append(True)
    return _render_pillow_text(base)

def _render_pillow_text(base):
    combined = base.convert("RGBA")
    draw = ImageDraw.Draw(combined)
    for item in EDGE_TEXT_ITEMS:
        font = load_font(item["size"], item["bold"])
        color = item["color"]
        if color.startswith("rgb"):
            numbers = re.findall(r"\d+", color)
            fill = tuple(int(number) for number in numbers[:3])
        else:
            fill = color

        if item["kind"] == "wrapped":
            lines = wrap_text(draw, item["text"], font, item["width"])
            for line_index, line in enumerate(lines[:item["max_lines"]]):
                y = item["y"] + line_index * item["line_height"]
                x = item["x"]
                if item.get("align") == "center":
                    x += max(0, (item["width"] - font.getlength(line)) / 2)
                draw.text((x, y), line, font=font, fill=fill,
                          stroke_width=item.get("stroke", 0), stroke_fill=(0, 0, 0, 255))
        else:
            draw.text((item["x"], item["y"]), item["text"], font=font, fill=fill,
                      anchor=item["anchor"] or "la",
                      stroke_width=item.get("stroke", 0), stroke_fill=(0, 0, 0, 255))
    return combined.convert("RGB")

def _render_browser_text(base):
    OUT.mkdir(parents=True, exist_ok=True)
    html_path = OUT / "edge_scene.html"
    png_path = OUT / "edge_scene.png"

    elements = []

    for item in EDGE_TEXT_ITEMS:
        weight = 700 if item["bold"] else 400
        style = (
            f"position:absolute;left:{item['x']}px;top:{item['y']}px;"
            f"font-family:{BROWSER_FONTS};"
            f"font-size:{item['size']}px;font-weight:{weight};"
            f"color:{item['color']};"
        )

        if item["kind"] == "wrapped":
            style += (
                f"width:{item['width']}px;text-align:{item.get('align', 'left')};"
                f"line-height:{item['line_height']}px;"
                f"display:-webkit-box;-webkit-box-orient:vertical;"
                f"-webkit-line-clamp:{item['max_lines']};"
                "overflow:hidden;overflow-wrap:break-word;"
            )
        else:
            anchor = item["anchor"]
            if anchor in ("mm", "ma", "mt"):
                style += "transform:translate(-50%,-50%);"
            elif anchor in ("rm", "rs", "ra", "rt"):
                style += "transform:translateX(-100%);"
                if anchor == "rs":
                    style += "transform:translate(-100%,-100%);"
                elif anchor == "rm":
                    style += "transform:translate(-100%,-50%);"

            if item.get("stroke"):
                n = max(1, item["stroke"])
                c = item["stroke_color"]
                style += (
                    f"text-shadow:{n}px 0 {c},-{n}px 0 {c},"
                    f"0 {n}px {c},0 -{n}px {c};"
                )

        elements.append(
            f'<div style="{style}">{__import__("html").escape(item["text"])}</div>'
        )

    document = (
        '<!doctype html><html><head><meta charset="utf-8">'
        '<style>*{box-sizing:border-box}html,body{margin:0;padding:0;'
        'width:1080px;height:1920px;overflow:hidden;background:transparent}'
        '</style></head><body>'
        + "".join(elements)
        + "</body></html>"
    )

    html_path.write_text(document, encoding="utf-8")

    command = [
        str(EDGE_EXE),
        "--headless=new",
        "--disable-gpu",
        "--no-first-run",
        "--no-default-browser-check",
        "--hide-scrollbars",
        "--force-device-scale-factor=1",
        "--default-background-color=00000000",
        "--window-size=1080,1920",
        "--virtual-time-budget=1000",
        f"--screenshot={png_path.resolve()}",
        html_path.resolve().as_uri(),
    ]
    if os.name != "nt":
        command[1:1] = ["--no-sandbox", f"--user-data-dir={(OUT / 'browser_profile').resolve()}"]
    if png_path.exists():
        png_path.unlink()

    result = subprocess.run(
        command, capture_output=True, text=True, timeout=45
    )

    if result.returncode != 0 or not png_path.exists():
        raise RuntimeError(
            "Edge scene rendering failed: " + result.stderr[-1500:]
        )

    overlay = Image.open(png_path).convert("RGBA")
    if overlay.size != (WIDTH, HEIGHT):
        raise RuntimeError(f"Unexpected Edge image dimensions: {overlay.size}")
    if overlay.getchannel("A").getextrema()[0] == 255:
        raise RuntimeError("Browser screenshot has no transparent background.")

    combined = Image.alpha_composite(base.convert("RGBA"), overlay)
    return combined.convert("RGB")

def rounded_gradient(size, top=(9, 17, 32), bottom=(23, 34, 55)):
    w, h = size
    arr = np.zeros((h, w, 3), dtype=np.uint8)
    for y in range(h):
        t = y / max(1, h-1)
        c = tuple(int(top[i]*(1-t) + bottom[i]*t) for i in range(3))
        arr[y, :, :] = c
    return Image.fromarray(arr, "RGB")

def draw_news_art(base, topic, image_path=None):
    """Use a real feed-provided image when available; otherwise draw a topic-specific editorial illustration."""
    d = ImageDraw.Draw(base)
    x0, y0, x1, y1 = 62, 270, WIDTH-62, 1030
    d.rounded_rectangle((x0, y0, x1, y1), radius=42, fill=(18, 31, 51), outline=(62, 84, 112), width=3)
    if image_path and Path(image_path).exists():
        try:
            im = Image.open(image_path).convert("RGB")
            # Center crop into a wide editorial image panel.
            target_w, target_h = x1-x0-18, y1-y0-18
            ratio = max(target_w/im.width, target_h/im.height)
            im = im.resize((int(im.width*ratio), int(im.height*ratio)), Image.Resampling.LANCZOS)
            left = (im.width-target_w)//2
            top = (im.height-target_h)//2
            im = im.crop((left, top, left+target_w, top+target_h))
            mask = Image.new("L", im.size, 0)
            ImageDraw.Draw(mask).rounded_rectangle((0,0,im.width,im.height), radius=32, fill=255)
            base.paste(im, (x0+9,y0+9), mask)
            # Dark translucent lower gradient for editorial label.
            overlay = Image.new("RGBA", base.size, (0,0,0,0))
            od = ImageDraw.Draw(overlay)
            od.rounded_rectangle((x0+10,y1-175,x1-10,y1-10), radius=28, fill=(4,10,20,185))
            base.paste(overlay, (0,0), overlay)
            d = ImageDraw.Draw(base)
            draw_hi(d, (x0+48,y1-125), "आज की खबर", load_font(34, True), (255,190,85))
            return
        except Exception as exc:
            log(f"News image skipped: {exc}")

    # Vector-style editorial art, generated locally and not presented as documentary photography.
    cx, cy = (x0+x1)//2, (y0+y1)//2
    topic_l = str(topic).lower()
    accent = (246, 153, 42)
    # faint rings and light beams
    for r in (130, 230, 330):
        d.ellipse((cx-r, cy-r, cx+r, cy+r), outline=(43, 64, 91), width=4)
    if any(k in topic_l for k in ["चुनाव","वोट","election","मतदान","लोकसभा","विधानसभा"]):
        # ballot box and ballot
        d.rounded_rectangle((cx-220,cy-75,cx+220,cy+230), radius=32, fill=(34,55,78), outline=accent, width=10)
        d.rectangle((cx-140,cy-95,cx+140,cy-65), fill=(235,240,245))
        d.polygon([(cx-85,cy-320),(cx+95,cy-320),(cx+65,cy-120),(cx-55,cy-120)], fill=(245,248,250), outline=accent)
        d.line((cx-15,cy-240,cx+30,cy-195,cx+105,cy-285), fill=(24,145,110), width=18)
        draw_hi(d,(cx,cy+120),"जनमत",load_font(62,True),(255,255,255),anchor="mm")
    elif any(k in topic_l for k in ["न्याय","court","अदालत","कानून","संविधान"]):
        # courthouse
        d.polygon([(cx-300,cy-185),(cx,cy-340),(cx+300,cy-185)], fill=accent)
        d.rectangle((cx-300,cy-170,cx+300,cy-130), fill=(232,238,245))
        for xx in [cx-230,cx-80,cx+80,cx+230]:
            d.rounded_rectangle((xx-35,cy-120,xx+35,cy+220), radius=12, fill=(220,228,238))
        d.rectangle((cx-340,cy+220,cx+340,cy+280), fill=accent)
        d.rectangle((cx-380,cy+280,cx+380,cy+325), fill=(232,238,245))
    elif any(k in topic_l for k in ["अर्थ","बजट","रुपये","महंगाई","econom","price","tax"]):
        # bar chart and rupee coin
        for j, ht in enumerate([190,310,430,550]):
            xx = cx-310+j*155
            d.rounded_rectangle((xx,cy+240-ht,xx+95,cy+240), radius=18, fill=[(77,142,196),(86,170,148),(240,170,67),(217,104,87)][j])
        d.ellipse((cx+100,cy-330,cx+360,cy-70), fill=accent, outline=(255,220,150), width=8)
        draw_hi(d,(cx+230,cy-200),"₹",load_font(112,True),(18,28,42),anchor="mm")
    elif any(k in topic_l for k in ["प्रधानमंत्री","मोदी","संसद","सरकार","मंत्री","parliament","government","pm"]):
        # parliament-inspired building silhouette
        d.rectangle((cx-360,cy+90,cx+360,cy+270), fill=(55,78,103))
        d.polygon([(cx-360,cy+90),(cx,cy-200),(cx+360,cy+90)], fill=accent)
        for xx in range(cx-280,cx+300,140):
            d.rounded_rectangle((xx,cy+110,xx+65,cy+270), radius=12, fill=(220,229,237))
        d.rectangle((cx-405,cy+270,cx+405,cy+325), fill=(232,238,245))
    else:
        # microphone + news broadcast rings
        d.rounded_rectangle((cx-70,cy-260,cx+70,cy+60), radius=65, fill=accent)
        d.arc((cx-180,cy-130,cx+180,cy+220), 0, 180, fill=(238,244,250), width=18)
        d.line((cx,cy+220,cx,cy+330), fill=(238,244,250), width=18)
        d.line((cx-130,cy+330,cx+130,cy+330), fill=(238,244,250), width=18)
    d.rounded_rectangle((x0+35,y1-105,x1-35,y1-35), radius=24, fill=(9,17,29), outline=(246,153,42), width=2)
    draw_hi(d,(x0+65,y1-91),"POLITICAL SCORPIO  •  NEWS EXPLAINER",load_font(27,True),(245,190,112))

\

def collect_visual_assets(data, items):
    """Download only images explicitly supplied by selected RSS stories; also include user-provided local images."""
    paths, seen = [], set()
    selected = data.get("sources_used", [1])
    ordered = []
    for idx in selected:
        if isinstance(idx, int) and 1 <= idx <= len(items):
            ordered.append(items[idx - 1])
    # Do not pull images from unrelated stories: only use images attached to sources cited by this script.
    for item in ordered[:8]:
        url = item.get("image_url", "")
        if not url or url in seen:
            continue
        seen.add(url)
        try:
            response = requests.get(url, timeout=15, headers={"User-Agent": "Mozilla/5.0"})
            response.raise_for_status()
            ext = ".jpg"
            ctype = response.headers.get("content-type", "").lower()
            if "png" in ctype: ext = ".png"
            elif "webp" in ctype: ext = ".webp"
            path = OUT / f"visual_{len(paths)+1}{ext}"
            path.write_bytes(response.content)
            with Image.open(path) as check:
                check.verify()
            paths.append(path)
            log(f"Visual asset collected from RSS: {item.get('source','news feed')}")
        except Exception as exc:
            log(f"Skipping unavailable RSS image: {exc}")
    local_dir = ASSETS / "images"
    if local_dir.exists():
        for path in sorted(local_dir.glob('*')):
            if path.suffix.lower() in ('.jpg', '.jpeg', '.png', '.webp'):
                try:
                    with Image.open(path) as check: check.verify()
                    paths.append(path)
                except Exception:
                    pass
    return paths


def _photo_crop(path, size, focus=0.5):
    """Return a center-cropped RGB photo; vary vertical crop slightly between scenes."""
    target_w, target_h = size
    im = Image.open(path).convert('RGB')
    scale = max(target_w / im.width, target_h / im.height)
    im = im.resize((int(im.width * scale), int(im.height * scale)), Image.Resampling.LANCZOS)
    left = max(0, (im.width - target_w) // 2)
    max_top = max(0, im.height - target_h)
    top = int(max_top * max(0.0, min(1.0, focus)))
    return im.crop((left, top, left + target_w, top + target_h))


def _photo_card(base, path, rect, focus=0.5, border=(245, 30, 45), radius=24):
    x0, y0, x1, y1 = rect
    photo = _photo_crop(path, (x1-x0, y1-y0), focus)
    mask = Image.new('L', photo.size, 0)
    ImageDraw.Draw(mask).rounded_rectangle((0, 0, photo.width-1, photo.height-1), radius=radius, fill=255)
    base.paste(photo, (x0, y0), mask)
    ImageDraw.Draw(base).rounded_rectangle(rect, radius=radius, outline=border, width=5)


def _fallback_news_graphic(base, title, scene_no):
    """Clearly editorial graphic when no documentary photo is available."""
    d = ImageDraw.Draw(base)
    x0, y0, x1, y1 = 64, 300, 1016, 1120
    d.rounded_rectangle((x0,y0,x1,y1), radius=30, fill=(13,24,43), outline=(220,35,48), width=5)
    # Abstract broadcast geometry, not fake documentary imagery.
    for r in (150, 260, 370):
        d.ellipse((540-r,700-r,540+r,700+r), outline=(44,69,101), width=5)
    d.polygon([(140,880),(350,570),(520,760),(730,430),(940,880)], fill=(31,57,88))
    d.rectangle((120,920,960,930), fill=(220,35,48))
    draw_hi(d, (540, 655), 'POLITICAL UPDATE', load_font(58, True), (255,255,255), anchor='mm')
    draw_hi(d, (540, 770), 'संपादकीय ग्राफिक', load_font(38, True), (255,190,75), anchor='mm')


def make_scene(title, subtitle, scene_no, total, image_path=None, section="ANALYSIS", visual_paths=None, visual_points=None):
    """Clean news layout: title once at the top, one large image, and a single subtitle line block."""
    EDGE_TEXT_ITEMS.clear()
    paths = [Path(p) for p in (visual_paths or []) if p and Path(p).exists()]
    if not paths and image_path and Path(image_path).exists():
        paths = [Path(image_path)]
    base = rounded_gradient((WIDTH, HEIGHT), (8, 12, 24), (28, 34, 52))
    d = ImageDraw.Draw(base)
    # Header: channel name and the scene title (shown only here).
    d.rectangle((0, 0, WIDTH, 16), fill=(220, 25, 42))
    d.rectangle((0, 16, WIDTH, 232), fill=(8, 10, 17))
    draw_hi(d, (58, 40), CHANNEL, load_font(32, True), (255, 255, 255))
    d.rounded_rectangle((55, 100, WIDTH-55, 218), radius=12, fill=(205, 20, 38))
    draw_wrapped(d, title, (80, 112), load_font(42, True), (255, 255, 255), WIDTH-160, 2, 10, align="center")
    d.rectangle((0, 232, WIDTH, 238), fill=(255, 207, 63))
    # Main visual for what is being said in this part of the narration.
    if paths:
        _photo_card(base, paths[(scene_no-1) % len(paths)], (40, 262, WIDTH-40, 1300), 0.4)
    else:
        _fallback_news_graphic(base, title, scene_no)
    d = ImageDraw.Draw(base)
    # Subtitle: the phrase currently being spoken.
    if subtitle:
        d.rounded_rectangle((40, 1324, WIDTH-40, 1544), radius=18, fill=(5, 7, 12), outline=(255, 207, 63), width=3)
        draw_wrapped(d, subtitle, (76, 1352), load_font(50, True), (255, 255, 255), WIDTH-152, 2, 22, align="center")
    # Brand footer with scene progress.
    d.rectangle((0, 1800, WIDTH, 1920), fill=(8, 9, 14))
    d.rectangle((0, 1800, WIDTH, 1806), fill=(245, 180, 40))
    draw_hi(d, (55, 1832), CHANNEL, load_font(30, True), (255, 255, 255))
    draw_hi(d, (WIDTH-55, 1840), 'खबर • संदर्भ • विश्लेषण', load_font(24, True), (255, 200, 95), anchor='ra')
    d.rectangle((55, 1884, WIDTH-55, 1889), fill=(45, 48, 58))
    d.rectangle((55, 1884, 55 + int((WIDTH-110)*scene_no/max(1, total)), 1889), fill=(220, 25, 42))
    return np.asarray(render_edge_text(base))




# SCORPIO_STORY_VISUAL_PACK_V1

def _visual_slug(value):
    value = re.sub(r"[^a-zA-Z0-9]+", "-", str(value or "").lower()).strip("-")
    return (value[:48] or "political-story")


def english_scene_briefs(segments, data, items):
    """Ask the Cloudflare text model for one English visual description per narration segment."""
    if not CLOUDFLARE_ACCOUNT_ID or not CLOUDFLARE_API_TOKEN:
        return None
    numbered = "\n".join(f"{i + 1}. {seg}" for i, seg in enumerate(segments))
    instructions = (
        "You plan images for a Hindi political news video. For each numbered narration segment, write ONE short "
        "English description (12-25 words) of a single image that matches what that segment says. Describe places, "
        "objects, institutions or symbolic scenes. Do not describe real politicians' faces, text, signs or logos. "
        "Do not add facts that are not in the segment. "
        f'Return ONLY JSON: {{"scenes": [exactly {len(segments)} strings in order]}}'
    )
    try:
        response = requests.post(
            f"https://api.cloudflare.com/client/v4/accounts/{CLOUDFLARE_ACCOUNT_ID}/ai/run/{CLOUDFLARE_TEXT_MODEL}",
            headers={"Authorization": f"Bearer {CLOUDFLARE_API_TOKEN}", "Content-Type": "application/json"},
            json={"messages": [{"role": "system", "content": instructions},
                               {"role": "user", "content": f"Headline: {data.get('headline', '')}\n\nSegments:\n{numbered}"}],
                  "max_tokens": 1200, "temperature": 0.2},
            timeout=120,
        )
        response.raise_for_status()
        scenes = _parse_model_json(response.json().get("result", {}).get("response", "")).get("scenes")
        if not isinstance(scenes, list) or len(scenes) != len(segments) or not all(isinstance(x, str) and x.strip() for x in scenes):
            raise ValueError("wrong number of scene descriptions")
        log("Scene image briefs matched to narration segments.")
        return [x.strip()[:300] for x in scenes]
    except Exception as exc:
        log(f"Scene brief generation unavailable, using narration text in image prompts: {exc}")
        return None


def create_visual_pack(data, items):
    # Create a manual ChatGPT image-generation pack, one image brief per video scene.
    pack_dir = OUT / "visual_pack"
    pack_dir.mkdir(parents=True, exist_ok=True)
    titles = [
        data.get("hook", "आज की राजनीतिक खबर"),
        data.get("headline", "राजनीतिक खबर"),
        *data.get("visual_points", [])[:4],
        data.get("cta", "अपनी राय कमेंट करें।"),
    ]
    source_indexes = data.get("sources_used", [1])
    source_lines = []
    for idx in source_indexes:
        if isinstance(idx, int) and 1 <= idx <= len(items):
            item = items[idx - 1]
            source_lines.append(
                f"- {item.get('title','')} | {item.get('source','')} | {item.get('link','')}"
            )
    source_context = "\n".join(source_lines) or "No source details supplied."
    scene_descriptions = [
        "Opening hook: dramatic establishing visual that introduces the central political issue",
        "Main headline: strongest relevant editorial visual for the reported development",
        "Explainer visual: a clear visual metaphor or relevant institutional setting",
        "Key detail: a different camera angle and visual composition that supports this detail",
        "Public impact: a grounded, non-sensational visual showing the civic or policy context",
        "Accountability: a visual about transparency, documents, public institutions or oversight",
        "Closing visual: strong editorial background for the audience question",
    ]
    manifest = {
        "created_at": datetime.now().astimezone().isoformat(),
        "provider": "manual-or-cloudflare-flux",
        "model": CLOUDFLARE_FLUX_MODEL,
        "headline": data.get("headline", ""),
        "narration": data.get("narration", ""),
        "sources": source_lines,
        "image_requirements": {
            "format": "PNG or JPG",
            "preferred_size": "1080x1920",
            "filenames": "scene_01.png through scene_07.png",
            "no_text": True,
            "no_watermarks": True
        },
        "scenes": []
    }
    prompt_lines = [
        "# POLITICAL SCORPIO — STORY VISUAL PROMPT PACK", "",
        "Generate each scene as a SEPARATE image in ChatGPT. Save each image in this folder",
        "using the exact filename shown below. Do not combine scenes into a collage.", "",
        "## Story context",
        f"Headline: {data.get('headline','')}",
        f"Narration: {data.get('narration','')}", "",
        "Sources used by the script:", source_context, "",
        "## Visual direction",
        "Premium Indian television-news thumbnail artwork: dramatic, high-contrast, Hindi-news broadcast style;",
        "deep charcoal and black shadows, vivid red and saffron accents, warm amber highlights, realistic",
        "cinematic lighting, strong foreground subject, dense layered composition, crisp broadcast detail.",
        "Vertical 9:16 full-bleed news scene, 1080x1920, composed for large bold Hindi text overlays.",
        "No readable text, no captions, no letters, no logos, no watermarks, no decorative flags.",
        "Do not invent documentary events, crowds, protests, police action, evidence or public reactions.",
        "Do not create photorealistic fake depictions of real politicians or identifiable people.",
        "For named public figures, use authentic source photographs separately rather than AI-generated faces.",
        "When a specific event is not established by the supplied sources, use a clearly editorial symbolic scene.",
        "", "## Individual image prompts", ""
    ]
    segments = scene_segments(data.get("narration", ""), len(titles))
    briefs = english_scene_briefs(segments, data, items) or [""] * len(titles)
    for i, title in enumerate(titles, 1):
        role = scene_descriptions[min(i - 1, len(scene_descriptions) - 1)]
        segment = segments[i - 1]
        if briefs[i - 1]:
            subject = f"The image must show: {briefs[i - 1]}. "
        else:
            subject = (f"The image must illustrate what the narrator says during this scene "
                       f"(Hindi, depict its meaning, do not write it): {segment}. ")
        prompt = (
            f"Create one premium cinematic editorial news image for an Indian political explainer. "
            f"{subject}Scene purpose: {role}. "
            f"Story headline: {data.get('headline','')}. "
            "Use a visually specific setting and meaningful foreground/background layers; "
            "Leave clear negative space near the top and bottom for heavy Devanagari headlines and red-yellow labels; "
            "vary the composition and camera angle from the other scenes. "
            "Use realistic editorial illustration or cinematic environment photography, "
            "but do not depict an unverified event as documentary fact. "
            "Do not generate real politician faces, readable text, signs, captions, logos or watermarks. "
            "Vertical 9:16 image, 1080x1920, premium Indian broadcast-news art direction, high detail."
        )
        filename = f"scene_{i:02d}.png"
        manifest["scenes"].append({
            "scene": i, "title": title, "purpose": role, "narration": segment, "brief": briefs[i - 1],
            "filename": filename, "prompt": prompt
        })
        prompt_lines.extend([f"### {filename} — Scene {i}: {title}", "", prompt, ""])
    (pack_dir / "prompts.md").write_text("\n".join(prompt_lines), encoding="utf-8")
    (pack_dir / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (pack_dir / "story.json").write_text(
        json.dumps({"data": data, "items": items}, ensure_ascii=False, indent=2),
        encoding="utf-8"
    )
    log(f"Story visual pack created: {pack_dir}")
    log(f"Image prompts: {pack_dir / 'prompts.md'}")
    log("Generate the seven images separately and save them as scene_01.png ... scene_07.png.")
    return pack_dir


def _decode_flux_image(response, content_type):
    """Decode a Cloudflare image response as bytes for local PNG conversion."""
    if content_type.startswith("image/"):
        return response

    try:
        payload = json.loads(response.decode("utf-8"))
    except Exception as exc:
        raise RuntimeError("Cloudflare returned an invalid response instead of image data.") from exc

    if payload.get("success") is False:
        raise RuntimeError(str(payload.get("errors") or payload.get("error") or payload))

    result = payload.get("result", payload)
    image_value = result.get("image") if isinstance(result, dict) else None
    if not image_value:
        image_value = payload.get("image")
    if not image_value:
        raise RuntimeError("Cloudflare returned JSON without a generated image field.")

    if not isinstance(image_value, str):
        raise RuntimeError("Cloudflare returned an unsupported image value.")
    image_value = re.sub(r"^data:image/[^;]+;base64,", "", image_value)
    try:
        return base64.b64decode(image_value, validate=True)
    except Exception as exc:
        raise RuntimeError("Cloudflare returned an invalid base64 image.") from exc


def generate_cloudflare_scene_images(data, items):
    """Generate scene_01.png through scene_07.png with Cloudflare FLUX schnell."""
    if not CLOUDFLARE_ACCOUNT_ID or not CLOUDFLARE_API_TOKEN:
        raise RuntimeError(
            "Set CLOUDFLARE_ACCOUNT_ID and CLOUDFLARE_API_TOKEN in the local .env file."
        )

    pack_dir = create_visual_pack(data, items)
    manifest = json.loads((pack_dir / "manifest.json").read_text(encoding="utf-8"))
    endpoint = (
        f"https://api.cloudflare.com/client/v4/accounts/{CLOUDFLARE_ACCOUNT_ID}"
        f"/ai/run/{CLOUDFLARE_FLUX_MODEL}"
    )
    headers = {
        "Authorization": f"Bearer {CLOUDFLARE_API_TOKEN}",
        "Content-Type": "application/json",
    }
    scene_images = {}

    for scene in manifest["scenes"]:
        filename = scene["filename"]
        output_path = pack_dir / filename
        log(f"Generating Cloudflare FLUX scene {scene['scene']}/7: {filename}")
        response = requests.post(
            endpoint,
            headers=headers,
            json={"prompt": scene["prompt"], "steps": 4},
            timeout=180,
        )
        if not response.ok:
            try:
                detail = response.json()
            except Exception:
                detail = response.text[:1500]
            raise RuntimeError(
                f"Cloudflare FLUX HTTP {response.status_code}: {detail}"
            )
        content_type = response.headers.get("content-type", "").lower()
        image_bytes = _decode_flux_image(response.content, content_type)

        downloaded = pack_dir / f".{filename}.download"
        downloaded.write_bytes(image_bytes)
        with Image.open(downloaded) as image:
            image.convert("RGB").resize((1080, 1920), Image.Resampling.LANCZOS).save(output_path, "PNG")
        downloaded.unlink(missing_ok=True)

        scene_images[int(scene["scene"])] = output_path
        log(f"Saved {output_path}")

    return scene_images


def load_visual_pack():
    # Load prepared story and map exact scene filenames; missing images stay missing.
    pack_dir = OUT / "visual_pack"
    story_file = pack_dir / "story.json"
    if not story_file.exists():
        raise FileNotFoundError(
            "No prepared visual pack found. First run: python political_scorpio.py --prepare-visuals"
        )
    saved = json.loads(story_file.read_text(encoding="utf-8"))
    data, items = saved["data"], saved["items"]
    manifest_file = pack_dir / "manifest.json"
    manifest = json.loads(manifest_file.read_text(encoding="utf-8"))
    scene_images = {}
    for scene in manifest.get("scenes", []):
        path = pack_dir / scene["filename"]
        if path.exists():
            try:
                with Image.open(path) as im:
                    im.verify()
                scene_images[int(scene["scene"])] = path
            except Exception as exc:
                log(f"Invalid scene image {path.name}: {exc}")
        else:
            log(f"Missing {path.name}; this scene will use the built-in editorial fallback.")
    log(f"Loaded prepared story. Custom scene images found: {len(scene_images)}/{len(manifest.get('scenes', []))}")
    return data, items, scene_images


_PUNCT_RE = re.compile(r"[\s\u0964\u0965,.!?;:\"'()\[\]\-\u2013\u2014\u201c\u201d\u2018\u2019]")


def _content_len(text):
    """Length of spoken characters, ignoring spaces and punctuation."""
    return len(_PUNCT_RE.sub("", str(text or "")))


def scene_segments(text, count):
    """Split narration into `count` consecutive parts, snapping to sentence ends where possible."""
    words = str(text or "").split()
    count = max(1, count)
    if len(words) <= count:
        return [words[i] if i < len(words) else "" for i in range(count)]
    sentence_ends = {i + 1 for i, w in enumerate(words) if re.search(r"[\u0964\u0965!?.]$", w)}
    phrase_ends = {i + 1 for i, w in enumerate(words) if re.search(r"[,;:]$", w)}
    cuts, previous = [], 0
    for k in range(1, count):
        ideal = k * len(words) / count
        near = [e for e in sentence_ends if abs(e - ideal) <= 4 and e > previous]
        if not near:
            near = [e for e in phrase_ends if abs(e - ideal) <= 3 and e > previous]
        cut = min(near, key=lambda e: abs(e - ideal)) if near else int(round(ideal))
        cut = max(previous + 1, min(cut, len(words) - (count - k)))
        cuts.append(cut)
        previous = cut
    bounds = [0] + cuts + [len(words)]
    return [" ".join(words[bounds[i]:bounds[i + 1]]) for i in range(count)]


def split_narration(text, count):
    return scene_segments(text, count)


def caption_phrases(text, max_words=7):
    """Short subtitle phrases: break at punctuation, then at most `max_words` words."""
    phrases = []
    for part in re.split(r"(?<=[\u0964\u0965,!?;])\s+", str(text or "").strip()):
        words = part.split()
        if not words:
            continue
        n_chunks = max(1, -(-len(words) // max_words))
        size = -(-len(words) // n_chunks)
        for i in range(0, len(words), size):
            phrases.append(" ".join(words[i:i + size]))
    # Merge very short phrases (1-2 words) with a neighbour so subtitles don't flash.
    merged = []
    for phrase in phrases:
        if merged and (len(phrase.split()) < 3 or len(merged[-1].split()) < 3) \
                and len(merged[-1].split()) + len(phrase.split()) <= max_words + 2:
            merged[-1] += " " + phrase
        else:
            merged.append(phrase)
    return merged


def load_voice_timing(audio_path):
    timing_file = OUT / "voice_timing.json"
    try:
        if timing_file.exists() and timing_file.stat().st_mtime >= Path(audio_path).stat().st_mtime - 5:
            words = json.loads(timing_file.read_text(encoding="utf-8"))
            if words and all("start" in w and "text" in w for w in words):
                return words
    except Exception as exc:
        log(f"Voice timing unavailable, estimating subtitle timing: {exc}")
    return []


def make_time_map(words, duration):
    """Map a fraction of the narration's spoken characters to a time in the audio."""
    total = sum(_content_len(w["text"]) for w in words)
    if not words or total == 0:
        return lambda fraction: max(0.0, min(1.0, fraction)) * duration
    fractions, times, acc = [0.0], [0.0], 0
    for w in words:
        fractions.append(acc / total); times.append(float(w["start"]))
        acc += _content_len(w["text"])
        fractions.append(acc / total); times.append(float(w.get("end", w["start"])))
    order = np.argsort(fractions, kind="stable")
    fractions = np.array(fractions)[order]
    times = np.maximum.accumulate(np.array(times)[order])
    return lambda fraction: float(np.interp(fraction, fractions, times))

def get_media_duration(path):
    cmd = ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "default=noprint_wrappers=1:nokey=1", str(path)]
    result = subprocess.run(cmd, capture_output=True, text=True, check=True)
    return max(1.0, float(result.stdout.strip()))

def animate_scene_frame(frame, progress, scene_no):
    """Camera motion is disabled: scenes stay still so the image and subtitles are easy to follow."""
    return frame

# SCORPIO_VISUAL_UPGRADE_V1

def render_hindi_ticker(headline):
    """Render a wide, correctly shaped Devanagari ticker strip with Edge."""
    text_value = str(headline or "आज की प्रमुख राजनीतिक खबरें").strip()
    if not EDGE_EXE.exists():
        raise RuntimeError("Microsoft Edge executable not found: " + str(EDGE_EXE))

    OUT.mkdir(parents=True, exist_ok=True)
    html_path = OUT / "edge_ticker.html"
    png_path = OUT / "edge_ticker.png"
    profile = OUT / "edge_ticker_profile"
    safe_text = html.escape(text_value)
    document = (
        '<!doctype html><html><head><meta charset="utf-8"><style>'
        '*{box-sizing:border-box}html,body{margin:0;padding:0;width:2400px;height:90px;'
        'overflow:hidden;background:transparent}'
        '#ticker{position:absolute;left:18px;top:12px;white-space:nowrap;'
        'font-family:"Nirmala UI","Nirmala UI Semilight",Arial,sans-serif;'
        'font-size:30px;font-weight:700;line-height:54px;color:#fff;'
        'text-shadow:0 2px 3px rgba(0,0,0,.85);}'
        '</style></head><body><div id="ticker">' + safe_text + '</div></body></html>'
    )
    html_path.write_text(document, encoding="utf-8")
    command = [
        str(EDGE_EXE), "--headless=new", "--disable-gpu", "--no-first-run",
        "--no-default-browser-check", "--hide-scrollbars",
        "--force-device-scale-factor=1", "--default-background-color=00000000",
        "--window-size=2400,100", "--virtual-time-budget=1000",
        f"--user-data-dir={profile}", f"--screenshot={png_path.resolve()}",
        html_path.resolve().as_uri(),
    ]
    result = subprocess.run(command, capture_output=True, text=True, timeout=45)
    if result.returncode != 0 or not png_path.exists():
        raise RuntimeError("Edge ticker rendering failed: " + result.stderr[-1200:])

    strip = Image.open(png_path).convert("RGBA")
    if strip.width < 100 or strip.height < 30:
        raise RuntimeError(f"Unexpected ticker image dimensions: {strip.size}")
    alpha = strip.getchannel("A")
    bbox = alpha.getbbox()
    if bbox:
        strip = strip.crop((max(0, bbox[0]-4), max(0, bbox[1]-3),
                            min(strip.width, bbox[2]+4), min(strip.height, bbox[3]+3)))
    # Keep the text at a crisp, consistent height; retain Edge antialiasing.
    target_h = 32
    target_w = max(1, int(strip.width * target_h / strip.height))
    return strip.resize((target_w, target_h), Image.Resampling.LANCZOS)


def make_ticker_frame(frame, ticker_layer, progress):
    """Broadcast ticker with a real Hindi headline, smoothly scrolling as pixels."""
    h, w = frame.shape[:2]
    bar_y, bar_h, label_w = 1724, 48, 184
    cv2.rectangle(frame, (0, bar_y), (w, bar_y + bar_h), (8, 15, 27), -1)
    cv2.rectangle(frame, (0, bar_y), (label_w, bar_y + bar_h), (31, 148, 246), -1)
    cv2.rectangle(frame, (label_w, bar_y), (label_w + 3, bar_y + bar_h), (245, 245, 245), -1)
    cv2.putText(frame, "NEWS UPDATE", (12, bar_y + 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.48, (15, 22, 32), 1, cv2.LINE_AA)

    if ticker_layer is not None:
        layer = np.asarray(ticker_layer.convert("RGBA"))
        th, tw = layer.shape[:2]
        travel = w - label_w - 18 + tw
        x = int(w - (progress % 1.0) * travel)
        y = bar_y + (bar_h - th) // 2
        x0, x1 = max(label_w + 12, x), min(w - 8, x + tw)
        if x1 > x0:
            sx0, sx1 = x0 - x, x1 - x
            alpha = layer[:, sx0:sx1, 3:4].astype(np.float32) / 255.0
            src = layer[:, sx0:sx1, :3].astype(np.float32)
            dst = frame[y:y+th, x0:x1].astype(np.float32)
            frame[y:y+th, x0:x1] = np.clip(src * alpha + dst * (1-alpha), 0, 255).astype(np.uint8)

    # Broadcast progress rail, deliberately separated from the footer.
    rail_y = bar_y + bar_h - 3
    cv2.rectangle(frame, (0, rail_y), (w, rail_y + 2), (45, 58, 76), -1)
    progress_x = max(1, min(w, int(w * max(0.0, min(1.0, progress)))))
    cv2.rectangle(frame, (0, rail_y), (progress_x, rail_y + 2), (246, 153, 42), -1)
    return frame

\
def render_video(data, audio_path, items=None, scene_images=None):
    points = data.get("visual_points", [])[:4]
    titles = [data.get("hook", "आज की राजनीतिक खबर"), data.get("headline", "राजनीतिक खबर")] + points + [data.get("cta", "अपनी राय कमेंट करें।")]
    segments = scene_segments(data["narration"], len(titles))
    duration = get_media_duration(audio_path)
    words = load_voice_timing(audio_path)
    log("Syncing scenes and subtitles to " + ("voice word timings." if words else "estimated narration timing."))
    to_time = make_time_map(words, duration)

    # Each scene gets its narration segment; each segment is shown as short subtitle phrases.
    total_len = max(1, sum(_content_len(seg) for seg in segments))
    plan, acc = [], 0
    for i, segment in enumerate(segments):
        cues = []
        for phrase in caption_phrases(segment):
            cues.append({"text": phrase, "start": to_time(acc / total_len)})
            acc += _content_len(phrase)
        plan.append({"index": i, "title": titles[i], "cues": cues,
                     "start": cues[0]["start"] if cues else to_time(acc / total_len)})
    plan[0]["start"] = 0.0
    if plan[0]["cues"]:
        plan[0]["cues"][0]["start"] = 0.0
    for i, scene in enumerate(plan):
        scene["end"] = plan[i + 1]["start"] if i + 1 < len(plan) else duration
    plan = [scene for scene in plan if scene["end"] - scene["start"] > 0.05]

    temp_video = OUT / "silent_visual.mp4"
    writer = cv2.VideoWriter(str(temp_video), cv2.VideoWriter_fourcc(*"mp4v"), FPS, (WIDTH, HEIGHT))
    if not writer.isOpened():
        raise RuntimeError("OpenCV could not create the temporary video. Check codec installation.")
    sections = ["BREAKING UPDATE", "MAIN HEADLINE", "WHAT HAPPENED", "KEY DETAILS", "POLITICAL REACTION", "WHAT TO WATCH", "YOUR TAKE"]
    total_frames = max(1, int(round(duration * FPS)))
    transition_frames = max(1, int(0.3 * FPS))
    previous_frame = None
    for n, scene in enumerate(plan):
        i = scene["index"]
        custom_image = (scene_images or {}).get(i + 1)
        rendered = {}
        first = int(round(scene["start"] * FPS))
        last = total_frames if n == len(plan) - 1 else int(round(scene["end"] * FPS))
        cues = scene["cues"] or [{"text": "", "start": scene["start"]}]
        for f in range(first, last):
            t = f / FPS
            cue_index = max([k for k, cue in enumerate(cues) if cue["start"] <= t + 1e-6] or [0])
            if cue_index not in rendered:
                rendered[cue_index] = make_scene(
                    scene["title"], cues[cue_index]["text"], i + 1, len(titles),
                    section=sections[min(i, len(sections) - 1)],
                    visual_paths=[custom_image] if custom_image else [], visual_points=points)
            frame = rendered[cue_index]
            if previous_frame is not None and f - first < transition_frames:
                alpha = (f - first + 1) / transition_frames
                frame = cv2.addWeighted(previous_frame, 1 - alpha, frame, alpha, 0)
            writer.write(cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))
            last_written = frame
        if last > first:
            previous_frame = last_written
    writer.release()
    final = OUT / "latest.mp4"
    cmd = ["ffmpeg", "-y", "-i", str(temp_video), "-i", str(audio_path),
           "-map", "0:v:0", "-map", "1:a:0", "-vf", f"fps={FPS},scale={WIDTH}:{HEIGHT},format=yuv420p",
           "-c:v", "libx264", "-preset", "slow", "-crf", "18", "-c:a", "aac", "-b:a", "192k",
           "-shortest", "-movflags", "+faststart", str(final)]
    subprocess.run(cmd, check=True)
    return final

async def create_edge_voice(text, path):
    """Save the narration audio and the time each word is spoken (for subtitle sync)."""
    import edge_tts
    try:
        communicator = edge_tts.Communicate(text, VOICE, rate="+2%", volume="+0%", boundary="WordBoundary")
    except TypeError:
        communicator = edge_tts.Communicate(text, VOICE, rate="+2%", volume="+0%")
    words = []
    with open(path, "wb") as audio_file:
        async for chunk in communicator.stream():
            if chunk["type"] == "audio":
                audio_file.write(chunk["data"])
            elif chunk["type"] in ("WordBoundary", "SentenceBoundary"):
                start = chunk["offset"] / 10_000_000
                words.append({"start": start, "end": start + chunk["duration"] / 10_000_000, "text": chunk["text"]})
    (OUT / "voice_timing.json").write_text(json.dumps(words, ensure_ascii=False, indent=1), encoding="utf-8")
    return words

def write_approval_pack(data, items):
    lines = [
        "# Political Scorpio — Video Approval Pack",
        "",
        f"Generated: {datetime.now().astimezone().strftime('%d %b %Y, %I:%M %p %Z')}",
        "",
        "## Headline",
        data["headline"],
        "",
        "## Hindi narration",
        data["narration"],
        "",
        "## AI generation note",
        data.get("generation_note", "Draft; verify every claim."),
        "",
        "## Sources used by the script"
    ]
    used = data.get("sources_used", list(range(1, min(8, len(items))+1)))
    for index in used:
        item = items[index-1]
        lines.append(f"- [S{index}] {item['title']}")
        lines.append(f"  - Publisher: {item.get('source','')}")
        lines.append(f"  - Published: {item.get('published') or 'Date not supplied by feed'}")
        lines.append(f"  - URL: {item['link']}")
        if item.get("summary"):
            lines.append(f"  - RSS summary: {item['summary']}")
    lines += [
        "",
        "## Editorial review checklist",
        "- [ ] Open every linked original article.",
        "- [ ] Verify names, dates, figures, quotes and allegations independently.",
        "- [ ] Check that the narration does not overstate what the source says.",
        "- [ ] Review pronunciation, subtitles and video visuals.",
        "- [ ] Approve manually before publishing.",
        "",
        "This is an AI-assisted draft, not independently verified journalism. The RSS snippets may be incomplete."
    ]
    (OUT / "latest_package.md").write_text("\n".join(lines), encoding="utf-8")

def main():
    parser = argparse.ArgumentParser(description="Political Scorpio Hindi political news video agent")
    parser.add_argument("--voice", choices=["edge"], default="edge", help="Use Edge Hindi male voice.")
    parser.add_argument("--demo", action="store_true", help="Use a local demo script instead of fetching RSS news.")
    parser.add_argument("--prepare-visuals", action="store_true", help="Prepare story and image prompts, then stop.")
    parser.add_argument("--render-visuals", action="store_true", help="Render the prepared story using scene images.")
    parser.add_argument("--images", choices=["auto", "cloudflare", "manual"], default="auto", help="Scene image source: auto Cloudflare, forced Cloudflare, or manual fallback.")
    args = parser.parse_args()

    scene_images = None
    if args.render_visuals:
        data, items, scene_images = load_visual_pack()
    elif args.demo:
        items = [{
            "title": "डेमो: सार्वजनिक नीति पर नागरिक जवाबदेही",
            "link": "https://pib.gov.in/",
            "summary": "यह केवल वीडियो लेआउट और आवाज जांचने के लिए बनाया गया सामान्य डेमो है। यह किसी ताजा घटना की खबर नहीं है।",
            "source": "Local demo",
            "published": ""
        }]
        data = {
            "headline": "नीति और जवाबदेही",
            "hook": "सरकारी फैसलों का असर कैसे मापें?",
            "narration": "सरकारी नीति का मूल्यांकन केवल घोषणा से नहीं, उसके नतीजों से होना चाहिए। किसी भी योजना को समझते समय उसके उद्देश्य, बजट, लागू होने की स्थिति और आम लोगों पर असर को देखना जरूरी है। आधिकारिक आंकड़ों के साथ स्वतंत्र रिपोर्टिंग भी पढ़नी चाहिए। सवाल यह है कि तय लक्ष्य पूरे हुए या नहीं, और इसकी जानकारी जनता तक कितनी साफ तरीके से पहुंची। आपकी राय क्या है? कमेंट में बताइए।",
            "visual_points": ["नीति का उद्देश्य", "बजट और अमल", "नागरिकों पर असर", "जवाबदेही कैसे तय हो?"],
            "cta": "अपनी राय कमेंट में बताइए।",
            "sources_used": [1],
            "generation_note": "Demo content only. Not a report about a current event."
        }
    else:
        log("Collecting political news from configured RSS feeds...")
        items = fetch_news()
        if not items:
            log("No matching political RSS stories found. Check internet access and feeds.json.")
            return
        log(f"Collected {len(items)} matching stories. Asking Ollama to draft a cautious Hindi script...")
        data = make_script(items)

    write_approval_pack(data, items)
    if args.prepare_visuals:
        create_visual_pack(data, items)
        log('NEXT: Generate images from output/visual_pack/prompts.md and save the exact scene filenames there.')
        log('THEN: Run python political_scorpio.py --render-visuals')
        return
    if not args.render_visuals:
        if args.images in ("auto", "cloudflare"):
            try:
                scene_images = generate_cloudflare_scene_images(data, items)
                log("Cloudflare FLUX scene images are ready.")
            except Exception as exc:
                log(f"Cloudflare FLUX generation unavailable: {exc}")
                if args.images == "cloudflare":
                    log("Cloudflare was explicitly selected; continuing with manual or built-in visual fallback.")
                create_visual_pack(data, items)
        else:
            create_visual_pack(data, items)
            log("Manual image mode selected. Replace scene_01.png through scene_07.png in output/visual_pack, then rerun --render-visuals.")
    voice_path = OUT / "voice.mp3"
    log(f"Generating Hindi narration with {VOICE}...")
    asyncio.run(create_edge_voice(data["narration"], voice_path))
    log("Rendering vertical video...")
    video_path = render_video(data, voice_path, items, scene_images=scene_images)
    log("\nVIDEO DRAFT READY — review before publishing.")
    log(f"Video: {video_path}")
    log(f"Approval pack: {OUT / 'latest_package.md'}")
    log(f"Voice: {voice_path}")

if __name__ == "__main__":
    try:
        main()
    except FileNotFoundError as exc:
        log(f"Missing file/program: {exc}")
        log("Check that feeds.json exists and ffmpeg.exe + ffprobe.exe are available on PATH.")
        raise
    except Exception as exc:
        log(f"Agent failed: {exc}")
        raise
