import re
from youtube_transcript_api import YouTubeTranscriptApi
from youtube_transcript_api._errors import TranscriptsDisabled, NoTranscriptFound
from urllib.parse import urlparse, parse_qs


def extract_video_id(url: str) -> str | None:
    """Extract YouTube video ID from various URL formats."""
    try:
        parsed = urlparse(url)
        if parsed.hostname in ("youtu.be",):
            return parsed.path[1:]
        if parsed.hostname in ("www.youtube.com", "youtube.com"):
            if parsed.path == "/watch":
                return parse_qs(parsed.query).get("v", [None])[0]
            if parsed.path.startswith("/shorts/"):
                return parsed.path.split("/shorts/")[1]
    except Exception:
        return None
    return None


def format_timestamp(seconds: float) -> str:
    """Convert seconds to MM:SS format."""
    minutes = int(seconds // 60)
    secs = int(seconds % 60)
    return f"{minutes:02d}:{secs:02d}"


def get_transcript(url: str) -> dict:
    video_id = extract_video_id(url)
    if not video_id:
        return {
            "success": False,
            "error": "Invalid YouTube URL. Please enter a valid youtube.com or youtu.be link."
        }

    try:
        ytt_api = YouTubeTranscriptApi()
        fetched = ytt_api.fetch(video_id)
        raw_transcript = list(fetched.snippets)

        segments = []
        full_text_parts = []

        for entry in raw_transcript:
            text = entry.text.strip()
            start = entry.start

            text = re.sub(r"\[.*?\]", "", text)
            text = re.sub(r"\s+", " ", text).strip()

            if not text:
                continue

            timestamp = format_timestamp(start)
            segments.append({"text": text, "timestamp": timestamp})
            full_text_parts.append(f"[{timestamp}] {text}")

        if not segments:
            return {
                "success": False,
                "error": "Transcript was empty or contained no readable text."
            }

        return {
            "success": True,
            "segments": segments,
            "full_text": " ".join(full_text_parts)
        }

    except TranscriptsDisabled:
        return {
            "success": False,
            "error": "Transcripts are disabled for this video. Try another video."
        }
    except NoTranscriptFound:
        return {
            "success": False,
            "error": "No transcript found. The video may not have subtitles available."
        }
    except Exception as e:
        import traceback
        traceback.print_exc()
        return {
            "success": False,
            "error": f"Something went wrong while fetching the transcript: {str(e)}"
        }