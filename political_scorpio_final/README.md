# Political Scorpio – Windows AI Video Agent

A local Windows starter agent for Hindi political-news Shorts. It gathers headlines from RSS, asks a local Ollama model for a short script, creates a vertical presenter/infographic video, generates narration, and saves an approval package. It does **not** auto-publish.

## What it does
- RSS headline collection from The Hindu, Indian Express, PIB and Google News India politics.
- Local script drafting with Ollama + Llama 3.2 3B. If Ollama is unavailable, it uses a conservative fallback script.
- Vertical 720x1280 animated-card video with slow motion, Political Scorpio branding and your own presenter still if prepared.
- Default Hindi male voice `hi-IN-MadhurNeural` using Edge TTS (internet required; not your cloned voice).
- Optional local voice-cloning route using Chatterbox Multilingual, which accepts a reference WAV. Performance depends on PC/GPU; model downloads are large.
- Outputs: `output/latest.mp4`, `output/latest_package.md`, `output/voice.*`, and `output/scenes/`.

## Install (Windows 10/11)
1. Install Python 3.11 64-bit: https://www.python.org/downloads/windows/ (tick **Add Python to PATH**).
2. Install FFmpeg and add its `bin` directory to PATH: https://ffmpeg.org/download.html
3. Install Ollama for Windows: https://ollama.com/download/windows
4. Double-click `install_windows.bat`. It creates a virtual environment and installs Python packages. It also pulls `llama3.2:3b` if Ollama is available.

Ollama's Windows app runs locally and exposes its API at localhost:11434. Llama 3.2 3B is about 2 GB on disk; 1B is a smaller fallback for low-memory PCs.

## Prepare your face and voice reference
1. Double-click `prepare_identity.bat`.
2. Paste the full path to your own video, e.g. `C:\Users\YourName\Videos\my_video.mp4`.
3. The script extracts one presenter frame and a mono 24 kHz voice reference into `assets/`.
4. The original video stays on your PC; this script does not upload it.

The presenter image is used as a still visual identity with zoom animation. It is not a photorealistic talking-head/lip-sync avatar.

## Generate a video
- Double-click `run_agent.bat` for a Hindi male synthetic voice (Edge TTS).
- To try your own cloned voice, run `install_voice_clone.bat` once, then `run_clone_voice.bat`.
- Review `output/latest.mp4` and `output/latest_package.md` before publishing. Check every factual claim and source link.

## Cloudflare FLUX scene images
Create a local `.env` file from `.env.example` and set:

```env
CLOUDFLARE_ACCOUNT_ID=your_cloudflare_account_id
CLOUDFLARE_API_TOKEN=your_cloudflare_api_token
```

The default `python political_scorpio.py --voice edge` mode tries Cloudflare FLUX automatically. If credentials are missing or a generation fails, the agent continues with its existing RSS/manual/built-in visual fallback.

```powershell
python political_scorpio.py --images cloudflare
python political_scorpio.py --images manual
python political_scorpio.py --prepare-visuals
python political_scorpio.py --render-visuals
```

`--images cloudflare` requires Cloudflare credentials. `--images manual` creates the prompt pack and continues with existing visual fallbacks. `--prepare-visuals` creates `output/visual_pack/prompts.md` and stops. After placing `scene_01.png` through `scene_07.png` in `output/visual_pack`, `--render-visuals` uses those exact scene files.

## Voice cloning and licensing
The optional Chatterbox multilingual voice-cloning code is an archived research release; the upstream repository says it is no longer maintained. Check the current model/code terms and compatibility before use. The project supports Hindi and voice-reference conditioning; actual output quality and speed depend on hardware. It is not guaranteed to match your voice perfectly.

Do **not** use Coqui XTTS-v2 as a commercial substitute without checking its license: its model license explicitly restricts model and output use to non-commercial purposes. This package does not install XTTS.

## GitHub Actions and YouTube
GitHub Actions can generate and upload the video without keeping the PC online.

1. Push this project to a GitHub repository.
2. Add these repository **Actions secrets**:
   - `CLOUDFLARE_ACCOUNT_ID`
   - `CLOUDFLARE_API_TOKEN`
   - `YOUTUBE_CLIENT_ID`
   - `YOUTUBE_CLIENT_SECRET`
   - `YOUTUBE_REFRESH_TOKEN`
3. Optionally add repository variables:
   - `CLOUDFLARE_TEXT_MODEL`, default `@cf/meta/llama-3.1-8b-instruct`
   - `EDGE_VOICE`, default `hi-IN-MadhurNeural`
   - `CHANNEL_NAME`, default `POLITICAL SCORPIO`
   - `YOUTUBE_VISIBILITY`, default `private`
   - `YOUTUBE_TITLE`
   - `YOUTUBE_DESCRIPTION`
4. The workflow runs twice daily at 08:00 and 19:00 India time and supports manual `workflow_dispatch` runs.
5. Generated MP4, approval pack, and scene images are retained as workflow artifacts.

YouTube uploads require Google OAuth credentials and a refresh token with `youtube.upload` scope. Start with `private` or `unlisted`; change `YOUTUBE_VISIBILITY` to `public` only after reviewing the draft and legal/editorial requirements.

Because the Cloudflare API token was previously included in a file, revoke that token in the Cloudflare dashboard and create a replacement. Never commit `.env` or API credentials to Git.

## PC guidance
- 8 GB RAM: try Llama 3.2 1B (`ollama pull llama3.2:1b`) and use Edge voice.
- 16 GB RAM: Llama 3.2 3B is a practical starting point.
- 32 GB RAM + supported NVIDIA GPU: more room for local voice cloning; still test first.
- Voice cloning is optional and may be slow or fail on CPU-only machines.

## Scheduling
Use Windows Task Scheduler to run `run_agent.bat` at 8:00 AM and 7:00 PM. The PC must be powered on, logged in, connected to the internet, and Ollama running. Scheduled output is still a draft for your review, not an automatic upload.

## Important limitations
- RSS snippets are not a fact-checking system. Always open and verify the linked sources.
- The visual template is an animated presenter/infographic layout; it does not fetch copyrighted TV footage or generate photorealistic avatar lip-sync.
- Edge TTS is online and uses a stock male Hindi voice, not a clone of you.
- The clone-voice option is experimental and requires separate dependency/model downloads.
- No video has been rendered on your PC yet; this ZIP is the installable project. Your face and voice reference files are created only when you run `prepare_identity.bat` locally.
- Cloudflare generation is optional and requires a valid account ID and API token in the local `.env` file. Generated images are drafts and still require editorial review.
- Scene design uses 1080x1920 vertical compositions, Nirmala/Nirmala UI Hindi fonts, red breaking-news bands, saffron accents, dark broadcast panels, and bold yellow CTA/caption panels.
