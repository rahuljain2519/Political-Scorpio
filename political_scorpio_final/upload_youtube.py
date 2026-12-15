from pathlib import Path
import os
import sys


def main():
    try:
        from google.auth.transport.requests import Request
        from google.oauth2.credentials import Credentials
        from googleapiclient.discovery import build
        from googleapiclient.http import MediaFileUpload
    except ImportError:
        print("Missing YouTube dependencies. Run: pip install google-auth google-auth-oauthlib google-api-python-client")
        return 1

    def clean(name):
        # Tolerate copy/paste slips: surrounding whitespace, quotes, or "NAME=value".
        value = os.getenv(name, "").strip().strip('"').strip("'").strip()
        if value.upper().startswith(name + "="):
            value = value[len(name) + 1:].strip().strip('"').strip("'")
        return value

    client_id = clean("YOUTUBE_CLIENT_ID")
    client_secret = clean("YOUTUBE_CLIENT_SECRET")
    refresh_token = clean("YOUTUBE_REFRESH_TOKEN")
    if not all((client_id, client_secret, refresh_token)):
        print("Missing YOUTUBE_CLIENT_ID, YOUTUBE_CLIENT_SECRET, or YOUTUBE_REFRESH_TOKEN.")
        return 2
    print(f"Using OAuth client ID {client_id[:6]}...{client_id[-30:]} (length {len(client_id)})")
    if not client_id.endswith(".apps.googleusercontent.com"):
        print("WARNING: YOUTUBE_CLIENT_ID should end with .apps.googleusercontent.com - check the GitHub secret.")

    video_path = Path("output/latest.mp4")
    pack_path = Path("output/latest_package.md")
    if not video_path.exists():
        print("No output/latest.mp4 found.")
        return 3

    title = os.getenv("YOUTUBE_TITLE", "Political Scorpio - Political News Update").strip()
    description = os.getenv("YOUTUBE_DESCRIPTION", "").strip()
    if not description and pack_path.exists():
        description = pack_path.read_text(encoding="utf-8")[:4500]

    visibility = os.getenv("YOUTUBE_VISIBILITY", "private").strip().lower()
    if visibility not in ("private", "unlisted", "public"):
        print("YOUTUBE_VISIBILITY must be private, unlisted, or public.")
        return 4

    credentials = Credentials(
        token=None,
        refresh_token=refresh_token,
        token_uri="https://oauth2.googleapis.com/token",
        client_id=client_id,
        client_secret=client_secret,
        scopes=["https://www.googleapis.com/auth/youtube.upload"],
    )
    credentials.refresh(Request())

    youtube = build("youtube", "v3", credentials=credentials, cache_discovery=False)
    media = MediaFileUpload(str(video_path), mimetype="video/mp4", resumable=True, chunksize=10 * 1024 * 1024)
    request = youtube.videos().insert(
        part="snippet,status",
        body={
            "snippet": {
                "title": title[:100],
                "description": description,
                "categoryId": "25",
            },
            "status": {
                "privacyStatus": visibility,
                "selfDeclaredMadeForKids": False,
            },
        },
        media_body=media,
    )

    response = None
    while response is None:
        status, response = request.next_chunk()
        if status:
            print(f"Upload progress: {int(status.progress() * 100)}%")

    video_id = response["id"]
    print(f"YouTube upload complete: https://youtu.be/{video_id}")
    print(f"Visibility: {visibility}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
