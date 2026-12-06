"""Video Urdu AI v3.3 - mobile-first dubbing pipeline starter.

This service keeps the uploaded video, extracts audio, transcribes with timestamps
using local Faster-Whisper (no API key, no billing), translates each segment
with Gemini, synthesizes Urdu/Pashto voice segments with Gemini
text-to-speech, then muxes the new voice and optional soft subtitles into an MP4.
"""
from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import uuid
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

APP_VERSION = "3.3.1"
ROOT = Path(__file__).resolve().parent
WORK = Path(os.getenv("WORK_DIR", str(ROOT / "work"))).resolve()
WORK.mkdir(parents=True, exist_ok=True)
MAX_VIDEO_BYTES = 300 * 1024 * 1024
MAX_AUDIO_BYTES = 25 * 1024 * 1024
MAX_TEXT_CHARS = 20_000
MAX_SEGMENTS = 200
ALLOWED_EXTENSIONS = {".mp4", ".mov", ".mkv", ".webm", ".avi"}

# Gemini text-to-speech voices. Both languages use the same two voices; the
# model speaks the language of the text it is given. Leda (female) is verified
# working with Urdu and Pashto text; Charon is a deep male voice.
VOICE_MAP = {
    "ur": {
        "male": "Charon",
        "female": "Leda",
        "subtitle_language": "urd",
    },
    "ps": {
        "male": "Charon",
        "female": "Leda",
        "subtitle_language": "pus",
    },
}

GEMINI_TTS_MODEL = "gemini-2.5-flash-preview-tts"
GEMINI_TTS_URL = f"https://generativelanguage.googleapis.com/v1beta/models/{GEMINI_TTS_MODEL}:generateContent"

# Gemini text generation (translation). Same REST style as the TTS helper:
# generateContent with the x-goog-api-key header, stdlib urllib only.
# NOTE 2026-12-06: gemini-2.5-flash FAILED live (502 on every call) while
# gemini-3.8-flash is PROVEN with this same key for text generation
# (Malgaray AI chat, 2026-12-04 — perfect Pashto). Use 3.8-flash here.
GEMINI_TEXT_MODEL = "gemini-3.8-flash"
GEMINI_TEXT_URL = f"https://generativelanguage.googleapis.com/v1beta/models/{GEMINI_TEXT_MODEL}:generateContent"

# Local transcription (Faster-Whisper). Runs on this server: no API key, no
# billing. Override with WHISPER_MODEL=tiny if the container is short on RAM.
WHISPER_MODEL_NAME = os.getenv("WHISPER_MODEL", "base")
WHISPER_COMPUTE_TYPE = os.getenv("WHISPER_COMPUTE_TYPE", "int8")

app = FastAPI(title="Video Urdu AI", version=APP_VERSION)


class Segment(BaseModel):
    id: str | int
    start: float = Field(ge=0)
    end: float = Field(gt=0)
    text: str = Field(min_length=1, max_length=4000)
    source_text: str | None = None


class TranslateSegmentsRequest(BaseModel):
    segments: list[Segment] = Field(min_length=1, max_length=MAX_SEGMENTS)
    target_language: Literal["ur", "ps"] = "ur"


class TranslateRequest(BaseModel):
    text: str = Field(min_length=1, max_length=MAX_TEXT_CHARS)
    target_language: Literal["ur", "ps", "en"] = "ur"


class SynthesizeRequest(BaseModel):
    segments: list[Segment] = Field(min_length=1, max_length=MAX_SEGMENTS)
    target_language: Literal["ur", "ps"] = "ur"
    voice_gender: Literal["male", "female"] = "male"


class ExportRequest(BaseModel):
    segments: list[Segment] = Field(min_length=1, max_length=MAX_SEGMENTS)
    target_language: Literal["ur", "ps"] = "ur"
    include_subtitles: bool = True
    original_audio_volume: float = Field(default=0.0, ge=0.0, le=1.0)


def safe_job_id(job_id: str) -> str:
    if not re.fullmatch(r"[0-9a-f]{32}", job_id or ""):
        raise HTTPException(400, "Invalid job id")
    return job_id


def job_file(job_id: str, suffix: str) -> Path:
    ident = safe_job_id(job_id)
    return WORK / f"{ident}{suffix}"


def require_file(path: Path, label: str) -> Path:
    if not path.is_file():
        raise HTTPException(404, f"{label} not found")
    return path


def run_command(args: list[str], timeout: int = 900) -> subprocess.CompletedProcess:
    try:
        proc = subprocess.run(args, capture_output=True, text=True, timeout=timeout)
    except subprocess.TimeoutExpired as exc:
        raise HTTPException(504, "Media processing timed out") from exc
    if proc.returncode != 0:
        # Do not expose raw command output or uploaded filenames to the client.
        raise HTTPException(422, "Media processing failed; check that the uploaded video is valid")
    return proc


def probe_duration(path: Path) -> float:
    proc = run_command([
        "ffprobe", "-v", "error", "-show_entries", "format=duration",
        "-of", "default=noprint_wrappers=1:nokey=1", str(path)
    ], timeout=60)
    try:
        duration = float(proc.stdout.strip())
    except ValueError as exc:
        raise HTTPException(422, "Could not read video duration") from exc
    if duration <= 0:
        raise HTTPException(422, "Video duration is invalid")
    return duration


def normalize_segments(segments: list[Segment]) -> list[dict]:
    normalized: list[dict] = []
    for item in segments:
        if item.end <= item.start:
            raise HTTPException(400, "Every subtitle segment must end after it starts")
        text = item.text.strip()
        if not text:
            continue
        normalized.append({
            "id": str(item.id),
            "start": float(item.start),
            "end": float(item.end),
            "text": text,
        })
    if not normalized:
        raise HTTPException(400, "No non-empty speech segments were supplied")
    return normalized


def srt_timestamp(seconds: float) -> str:
    millis = max(0, int(round(seconds * 1000)))
    hours, rem = divmod(millis, 3_600_000)
    minutes, rem = divmod(rem, 60_000)
    secs, ms = divmod(rem, 1000)
    return f"{hours:02d}:{minutes:02d}:{secs:02d},{ms:03d}"


def build_srt(segments: list[dict]) -> str:
    blocks = []
    for index, seg in enumerate(segments, start=1):
        start = max(0.0, float(seg["start"]))
        end = max(start + 0.05, float(seg["end"]))
        blocks.append(
            f"{index}\n{srt_timestamp(start)} --> {srt_timestamp(end)}\n{seg['text'].strip()}"
        )
    return "\n\n".join(blocks) + "\n"


def get_gemini_key() -> str:
    """Gemini API key from the environment only; never stored anywhere by
    this service. The same key already powers TTS on this server."""
    key = os.getenv("GEMINI_API_KEY")
    if not key:
        raise HTTPException(503, "Translation is not configured on the server; add GEMINI_API_KEY")
    return key


def _extract_gemini_text(body: dict) -> str | None:
    """Return the text from a Gemini generateContent response, or None."""
    for candidate in body.get("candidates", []) or []:
        for part in (candidate.get("content", {}) or {}).get("parts", []) or []:
            text = part.get("text")
            if text:
                return text
    return None


def _gemini_text_generate(prompt: str, api_key: str, *, json_mode: bool) -> str:
    """One Gemini text request (generateContent REST, same style as the TTS
    helper: stdlib urllib, x-goog-api-key header). Retries ONCE on 429 —
    the free tier rate-limits, and the provider's Retry-After header is
    honoured when present (capped at 60s)."""
    import time
    import urllib.error
    import urllib.request

    generation_config: dict = {"temperature": 0.2}
    if json_mode:
        generation_config["responseMimeType"] = "application/json"
    payload = json.dumps({
        "contents": [{"parts": [{"text": prompt}]}],
        "generationConfig": generation_config,
    }).encode("utf-8")
    last_error: Exception | None = None
    for attempt in range(2):
        request = urllib.request.Request(
            GEMINI_TEXT_URL,
            data=payload,
            headers={"Content-Type": "application/json", "x-goog-api-key": api_key},
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=120) as response:
                body = json.loads(response.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            last_error = exc
            try:
                err_body = exc.read().decode("utf-8", "replace")[:300]
            except Exception:
                err_body = "<unreadable>"
            print(f"[gemini-text] HTTP {exc.code}: {err_body}", flush=True)
            if exc.code == 429 and attempt == 0:
                delay = 10.0
                try:
                    delay = max(delay, float(exc.headers.get("Retry-After", "0") or 0))
                except (ValueError, TypeError):
                    pass
                time.sleep(min(delay, 60))
                continue
            raise HTTPException(502, "Translation provider request failed") from exc
        except Exception as exc:
            raise HTTPException(502, "Translation provider request failed") from exc
        text = _extract_gemini_text(body)
        if text:
            return text
        last_error = RuntimeError("empty Gemini reply")
        if attempt == 0:
            time.sleep(10)
            continue
        raise HTTPException(502, "Translation provider returned an empty reply") from last_error
    raise HTTPException(502, "Translation provider request failed") from last_error


def translate_text_with_gemini(text: str, target: str) -> str:
    api_key = get_gemini_key()
    language_names = {"ur": "Urdu", "ps": "Pashto", "en": "English"}
    prompt = (
        f"Translate into natural spoken {language_names[target]}. "
        "Keep meaning and tone. Return only the translation.\n\n" + text
    )
    return _gemini_text_generate(prompt, api_key, json_mode=False).strip()


def has_video_stream(path: Path) -> bool:
    proc = subprocess.run([
        "ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=codec_type",
        "-of", "csv=p=0", str(path)
    ], capture_output=True, text=True)
    return proc.returncode == 0 and bool(proc.stdout.strip())


def translate_segments_with_gemini(segments: list[dict], target: str) -> list[dict]:
    api_key = get_gemini_key()
    language_name = "Urdu" if target == "ur" else "Pashto"
    payload = [{"id": s["id"], "text": s["text"]} for s in segments]
    prompt = (
        f"Translate every item into natural spoken {language_name}. "
        "Keep meaning, names, and tone. Make each line concise for dubbing and subtitles. "
        "Return only valid JSON in this exact shape: "
        '{"translations":[{"id":"same id","text":"translated line"}]}. '
        "Do not omit, merge, reorder, or invent items.\n\n"
        + json.dumps(payload, ensure_ascii=False)
    )
    try:
        raw = _gemini_text_generate(prompt, api_key, json_mode=True)
        parsed = json.loads(raw)
        translations = parsed.get("translations", [])
        translated_by_id = {str(item["id"]): str(item["text"]).strip() for item in translations}
        output = []
        for seg in segments:
            translated = translated_by_id.get(seg["id"])
            if not translated:
                raise ValueError("Missing translated segment")
            output.append({
                "id": seg["id"],
                "start": seg["start"],
                "end": seg["end"],
                "source_text": seg["text"],
                "text": translated,
            })
        return output
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(502, "Translation provider failed or returned incomplete segment data") from exc


def _retry_delay_seconds(exc, attempt: int) -> float:
    """Backoff for a failed TTS request: honour the provider's Retry-After
    header or retryDelay, else 20s / 40s / 60s (capped at 120s)."""
    import urllib.error

    delay = 0.0
    try:
        delay = float(exc.headers.get("Retry-After", "0") or 0)
    except (ValueError, TypeError):
        delay = 0.0
    if not delay and isinstance(exc, urllib.error.HTTPError):
        try:
            payload = json.loads(exc.read().decode("utf-8", errors="replace"))
        except Exception:
            payload = {}
        for detail in (payload.get("error", {}) or {}).get("details", []) or []:
            retry_delay = str(detail.get("retryDelay", "")).strip()
            if retry_delay.endswith("s"):
                try:
                    delay = max(delay, float(retry_delay[:-1]))
                except ValueError:
                    pass
    return min(max(delay, 20 * (attempt + 1)), 120)


def _is_text_reply_error(exc) -> bool:
    """True when a 400 means the TTS model tried to answer with text instead
    of reading the segment aloud. Flaky (the same sentence can fail once
    and return audio on the next try), so it is worth retrying."""
    if exc.code != 400:
        return False
    try:
        body = exc.read().decode("utf-8", errors="replace")
    except Exception:
        return False
    return "generate text" in body or "only be used for TTS" in body


def _extract_tts_audio(body: dict) -> str | None:
    """Return the base64 PCM audio from a Gemini TTS response, or None if the
    model replied with text instead of audio."""
    for candidate in body.get("candidates", []) or []:
        for part in (candidate.get("content", {}) or {}).get("parts", []) or []:
            data = (part.get("inlineData") or {}).get("data")
            if data:
                return data
    return None


def synthesize_gemini_segment(text: str, voice_name: str, api_key: str) -> bytes:
    """Synthesize one segment with Gemini TTS and return MP3 bytes (24 kHz mono).

    Gemini returns base64 PCM16 24 kHz mono audio; convert it to MP3 with
    ffmpeg so the rest of the pipeline (dub mixing, export) is unchanged.
    The API key comes from the GEMINI_API_KEY environment variable only and
    is never stored anywhere by this service.

    Two behaviours of the TTS model are handled here:
    - The model sometimes answers a question or greeting with text instead
      of reading it aloud (HTTP 400 "tried to generate text", or a text
      reply with no audio). Those failures are retried (up to 4 attempts)
      because the behaviour is flaky: the same sentence can fail once and
      return audio on the next try. Note: sending "Say: <text>" was tried
      and REJECTED — the model speaks the word "Say" aloud (verified by
      transcription 2026-12-05), so segment text is always sent exactly
      as written, with no added prefix.
    - The free tier is rate-limited, so HTTP 429 / 5xx responses are
      retried with backoff (up to 4 attempts) instead of failing at once.
      A reply with no audio at all is retried the same way.
    """
    import base64
    import time
    import urllib.error
    import urllib.request

    payload = json.dumps({
        "contents": [{"parts": [{"text": text}]}],
        "generationConfig": {
            "responseModalities": ["AUDIO"],
            "speechConfig": {"voiceConfig": {"prebuiltVoiceConfig": {"voiceName": voice_name}}},
        },
    }).encode("utf-8")
    last_error: Exception | None = None
    body: dict = {}
    for attempt in range(4):
        request = urllib.request.Request(
            GEMINI_TTS_URL,
            data=payload,
            headers={"Content-Type": "application/json", "x-goog-api-key": api_key},
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=120) as response:
                body = json.loads(response.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            last_error = exc
            if _is_text_reply_error(exc) and attempt < 3:
                time.sleep(20 * (attempt + 1))
                continue
            if exc.code in (429, 500, 502, 503, 504) and attempt < 3:
                delay = _retry_delay_seconds(exc, attempt)
                time.sleep(delay)
                continue
            raise HTTPException(502, "Voice generation provider request failed") from exc
        except Exception as exc:
            last_error = exc
            if attempt < 3:
                time.sleep(20 * (attempt + 1))
                continue
            raise HTTPException(502, "Voice generation provider request failed") from exc
        pcm_b64 = _extract_tts_audio(body)
        if pcm_b64:
            break
        # The model sometimes answers with text instead of audio even with
        # the "Say:" directive; retry the request rather than failing at once.
        last_error = RuntimeError("no audio in TTS response")
        if attempt < 3:
            time.sleep(20 * (attempt + 1))
            continue
        raise HTTPException(502, "Voice provider could not synthesize one of the subtitle lines") from last_error
    else:  # pragma: no cover - loop only exits via break or raise
        raise HTTPException(502, "Voice generation provider request failed") from last_error
    pcm_b64 = _extract_tts_audio(body)
    if not pcm_b64:
        raise HTTPException(502, "Voice provider could not synthesize one of the subtitle lines")
    try:
        pcm = base64.b64decode(pcm_b64)
    except Exception as exc:
        raise HTTPException(502, "Voice provider returned audio that could not be read") from exc
    if not pcm:
        raise HTTPException(502, "Voice provider could not synthesize one of the subtitle lines")
    proc = subprocess.run(
        ["ffmpeg", "-y", "-f", "s16le", "-ar", "24000", "-ac", "1", "-i", "pipe:0",
         "-c:a", "libmp3lame", "-b:a", "128k", "-f", "mp3", "pipe:1"],
        input=pcm, capture_output=True, timeout=120,
    )
    if proc.returncode != 0 or not proc.stdout:
        raise HTTPException(502, "Voice audio conversion failed")
    return proc.stdout


def make_dub_track(job_id: str, segments: list[dict], video_duration: float) -> tuple[Path, list[str]]:
    segment_paths: list[Path] = [
        job_file(job_id, f"_voice_{index:03d}.mp3") for index in range(len(segments))
    ]
    warnings: list[str] = []
    for path in segment_paths:
        require_file(path, "Generated voice segment")

    inputs: list[str] = []
    filters: list[str] = []
    labels: list[str] = []
    for index, (seg, path) in enumerate(zip(segments, segment_paths)):
        inputs.extend(["-i", str(path)])
        clip_duration = probe_duration(path)
        target_duration = max(0.25, min(float(seg["end"] - seg["start"]), video_duration - float(seg["start"])))
        if clip_duration > target_duration * 1.15:
            warnings.append(f"Segment {seg['id']} may overlap the next line because its generated speech is longer than the original timing")
        delay_ms = max(0, int(float(seg["start"]) * 1000))
        label = f"v{index}"
        filters.append(
            f"[{index}:a]aresample=24000,asetpts=PTS-STARTPTS,adelay={delay_ms}|{delay_ms}[{label}]"
        )
        labels.append(f"[{label}]")

    # `apad` deliberately extends silence to the full source-video duration.
    # The output `-t` limit is used instead of an `atrim` after `apad` because
    # some FFmpeg builds keep that filter graph alive indefinitely.
    mixed = "".join(labels) + f"amix=inputs={len(labels)}:duration=longest:normalize=0,apad[outa]"
    filters.append(mixed)
    output = job_file(job_id, "_dub.mp3")
    run_command([
        "ffmpeg", "-y", *inputs, "-filter_complex", ";".join(filters),
        "-map", "[outa]", "-c:a", "libmp3lame", "-b:a", "128k", "-t", f"{video_duration:.3f}", str(output)
    ], timeout=900)
    for path in segment_paths:
        path.unlink(missing_ok=True)
    return output, warnings


@app.get("/health")
def health():
    return {
        "status": "ok",
        "version": APP_VERSION,
        "ffmpeg": shutil.which("ffmpeg") is not None,
        "ffprobe": shutil.which("ffprobe") is not None,
        "openai_configured": bool(os.getenv("OPENAI_API_KEY")),
        "gemini_tts_configured": bool(os.getenv("GEMINI_API_KEY")),
        "transcription": "faster-whisper-local",
        "translation": "gemini",
    }


@app.post("/extract-audio")
def extract_audio(video: UploadFile = File(...)):
    if not shutil.which("ffmpeg") or not shutil.which("ffprobe"):
        raise HTTPException(500, "FFmpeg and FFprobe must be installed on the server")
    suffix = Path(video.filename or "video.mp4").suffix.lower()
    if suffix not in ALLOWED_EXTENSIONS:
        # Some phones/downloads give video files odd names (e.g. "video.mp4.36130").
        # Save with a .mp4 suffix and let ffprobe decide from the content.
        suffix = ".mp4"

    job_id = uuid.uuid4().hex
    source_path = job_file(job_id, suffix)
    audio_path = job_file(job_id, ".mp3")
    size = 0
    try:
        with source_path.open("wb") as destination:
            while True:
                chunk = video.file.read(1024 * 1024)
                if not chunk:
                    break
                size += len(chunk)
                if size > MAX_VIDEO_BYTES:
                    raise HTTPException(413, "Video exceeds the 300 MB upload limit")
                destination.write(chunk)
        if size == 0:
            raise HTTPException(400, "The uploaded file is empty")
        if not has_video_stream(source_path):
            raise HTTPException(422, "The uploaded file does not contain a video stream")
        run_command([
            "ffmpeg", "-y", "-i", str(source_path), "-vn", "-ac", "1", "-ar", "16000",
            "-b:a", "64k", str(audio_path)
        ], timeout=900)
        duration = probe_duration(source_path)
    except Exception:
        source_path.unlink(missing_ok=True)
        audio_path.unlink(missing_ok=True)
        raise
    finally:
        video.file.close()

    return {
        "job_id": job_id,
        "duration_seconds": round(duration, 3),
        "audio_file": f"/audio/{job_id}",
        "transcription": f"/transcribe/{job_id}",
        "video_preserved_for_export": True,
    }


@app.get("/audio/{job_id}")
def get_audio(job_id: str):
    path = require_file(job_file(job_id, ".mp3"), "Extracted audio")
    return FileResponse(path, media_type="audio/mpeg", filename="source-audio.mp3")


TRANSCRIPTION_CHUNK_SECONDS = int(os.getenv("TRANSCRIPTION_CHUNK_SECONDS", "480"))


def _load_whisper_model():
    """Load the local Faster-Whisper model (downloaded once, then cached on
    disk). No API key, no billing — transcription runs on this server."""
    from faster_whisper import WhisperModel
    return WhisperModel(WHISPER_MODEL_NAME, device="cpu", compute_type=WHISPER_COMPUTE_TYPE)


def transcribe_one_file(model, audio_path: Path, language: str | None) -> dict:
    """Transcribe one audio file with local Faster-Whisper. Returns the same
    shape the old provider helper returned: text, detected language, and
    segments with start/end/text."""
    kwargs: dict = {}
    if language:
        kwargs["language"] = language
    segments_iter, info = model.transcribe(str(audio_path), **kwargs)
    segments = []
    texts = []
    for segment in segments_iter:
        line = (segment.text or "").strip()
        if line:
            texts.append(line)
            segments.append({
                "start": float(segment.start),
                "end": float(segment.end),
                "text": line,
            })
    return {
        "text": " ".join(texts),
        "language": getattr(info, "language", None) or language,
        "segments": segments,
    }


def transcribe_audio_in_chunks(audio: Path, language: str | None, model=None) -> dict:
    """Transcribe small files directly; split large files and restore global timestamps.

    `model` is injectable for tests; when omitted the local Faster-Whisper
    model is loaded once for the whole file.
    """
    if model is None:
        model = _load_whisper_model()
    if audio.stat().st_size <= MAX_AUDIO_BYTES:
        results = [(0.0, transcribe_one_file(model, audio, language))]
        chunk_count = 1
    else:
        if not shutil.which("ffmpeg"):
            raise HTTPException(500, "FFmpeg is required to split long audio for transcription")
        temp_dir = audio.parent / f"{audio.stem}_transcription_chunks"
        temp_dir.mkdir(parents=True, exist_ok=True)
        try:
            pattern = temp_dir / "chunk_%04d.mp3"
            run_command(["ffmpeg", "-y", "-i", str(audio), "-vn", "-ac", "1", "-ar", "16000", "-b:a", "48k", "-f", "segment", "-segment_time", str(TRANSCRIPTION_CHUNK_SECONDS), "-reset_timestamps", "1", str(pattern)], timeout=900)
            chunks = sorted(temp_dir.glob("chunk_*.mp3"))
            if not chunks:
                raise HTTPException(422, "Could not split long audio for transcription")
            results = []
            for i, chunk in enumerate(chunks):
                if chunk.stat().st_size > MAX_AUDIO_BYTES:
                    raise HTTPException(413, "One audio chunk still exceeds the transcription provider limit")
                results.append((i * TRANSCRIPTION_CHUNK_SECONDS, transcribe_one_file(model, chunk, language)))
            chunk_count = len(chunks)
        finally:
            import shutil as _shutil
            _shutil.rmtree(temp_dir, ignore_errors=True)

    segments, texts, detected_language = [], [], language
    for offset, result in results:
        detected_language = result.get("language") or detected_language
        text_value = (result.get("text") or "").strip()
        if text_value:
            texts.append(text_value)
        for segment in result.get("segments", []) or []:
            line = str(segment.get("text", "")).strip()
            if line:
                start = max(0.0, float(segment.get("start", 0)) + offset)
                end = max(start, float(segment.get("end", 0)) + offset)
                segments.append({"id": str(len(segments)), "start": start, "end": end, "text": line})
    return {"text": " ".join(texts), "language": detected_language, "segments": segments, "chunk_count": chunk_count}


@app.post("/transcribe/{job_id}")
def transcribe(job_id: str, language: str | None = "en"):
    audio = require_file(job_file(job_id, ".mp3"), "Extracted audio")
    try:
        result = transcribe_audio_in_chunks(audio, language)
        return {"job_id": job_id, **result, "segment_count": len(result["segments"]), "status": "transcribed"}
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(502, "Transcription provider request failed") from exc


@app.post("/translate")
def translate_text(payload: TranslateRequest):
    try:
        translation = translate_text_with_gemini(payload.text, payload.target_language)
        return {
            "translation": translation,
            "target_language": payload.target_language,
            "status": "translated",
        }
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(502, "Translation provider request failed") from exc


@app.post("/translate-segments")
def translate_segments(payload: TranslateSegmentsRequest):
    segments = normalize_segments(payload.segments)
    translated = translate_segments_with_gemini(segments, payload.target_language)
    return {"target_language": payload.target_language, "segments": translated, "status": "translated"}


@app.post("/synthesize/{job_id}")
def synthesize(job_id: str, payload: SynthesizeRequest):
    ident = safe_job_id(job_id)
    source_video = next((p for p in WORK.glob(f"{ident}.*") if p.suffix.lower() in ALLOWED_EXTENSIONS), None)
    if source_video is None:
        raise HTTPException(404, "Original video not found")
    key = os.getenv("GEMINI_API_KEY")
    if not key:
        raise HTTPException(503, "Gemini voice is not configured; add GEMINI_API_KEY on the server")
    segments = normalize_segments(payload.segments)
    if sum(len(s["text"]) for s in segments) > MAX_TEXT_CHARS:
        raise HTTPException(413, "Total translated text exceeds the 20,000 character limit")
    voice = VOICE_MAP[payload.target_language][payload.voice_gender]
    video_duration = probe_duration(source_video)
    usable_segments = [s for s in segments if s["start"] < video_duration]
    if not usable_segments:
        raise HTTPException(400, "No speech segments fall inside the video duration")
    # Clear old outputs before starting a fresh synthesis attempt.
    job_file(ident, "_dub.mp3").unlink(missing_ok=True)
    for old in WORK.glob(f"{ident}_voice_*.mp3"):
        old.unlink(missing_ok=True)
    try:
        for index, seg in enumerate(usable_segments):
            if len(seg["text"]) > 3000:
                raise HTTPException(413, "One subtitle line is too long; split it into shorter lines before voice generation")
            audio_bytes = synthesize_gemini_segment(seg["text"], voice, key)
            job_file(ident, f"_voice_{index:03d}.mp3").write_bytes(audio_bytes)
        dub, warnings = make_dub_track(ident, usable_segments, video_duration)
    except Exception:
        for partial in WORK.glob(f"{ident}_voice_*.mp3"):
            partial.unlink(missing_ok=True)
        job_file(ident, "_dub.mp3").unlink(missing_ok=True)
        raise
    return {
        "job_id": job_id,
        "audio_file": f"/dub/{job_id}",
        "voice": voice,
        "voice_gender": payload.voice_gender,
        "target_language": payload.target_language,
        "warnings": warnings,
        "status": "voice_generated",
    }


@app.get("/dub/{job_id}")
def get_dub(job_id: str):
    path = require_file(job_file(job_id, "_dub.mp3"), "Dubbed audio")
    return FileResponse(path, media_type="audio/mpeg", filename="dubbed-voice.mp3")


@app.post("/export/{job_id}")
def export_video(job_id: str, payload: ExportRequest):
    ident = safe_job_id(job_id)
    source_video = next((p for p in WORK.glob(f"{ident}.*") if p.suffix.lower() in ALLOWED_EXTENSIONS), None)
    if source_video is None:
        raise HTTPException(404, "Original video not found")
    dub_path = require_file(job_file(ident, "_dub.mp3"), "Dubbed audio")
    segments = normalize_segments(payload.segments)
    duration = probe_duration(source_video)
    subtitle_path = job_file(ident, ".srt")
    output_path = job_file(ident, "_urdu_dubbed.mp4")
    output_path.unlink(missing_ok=True)
    # Retain a standalone SRT even when subtitles are not embedded in the MP4.
    subtitle_path.write_text(build_srt(segments), encoding="utf-8")
    args = ["ffmpeg", "-y", "-i", str(source_video), "-i", str(dub_path)]
    if payload.include_subtitles:
        args.extend(["-i", str(subtitle_path)])

    original_audio_probe = subprocess.run([
        "ffprobe", "-v", "error", "-select_streams", "a:0", "-show_entries", "stream=codec_type",
        "-of", "csv=p=0", str(source_video)
    ], capture_output=True, text=True)
    has_original_audio = bool(original_audio_probe.stdout.strip())
    if payload.original_audio_volume > 0 and has_original_audio:
        volume = payload.original_audio_volume
        args.extend([
            "-filter_complex",
            f"[0:a:0]volume={volume:.3f}[orig];[1:a:0]volume=1.0[dub];"
            f"[orig][dub]amix=inputs=2:duration=longest:normalize=0,apad,atrim=duration={duration:.3f},asetpts=PTS-STARTPTS[aout]",
            "-map", "0:v:0", "-map", "[aout]",
        ])
    else:
        args.extend(["-map", "0:v:0", "-map", "1:a:0"])

    if payload.include_subtitles:
        args.extend(["-map", "2:0", "-c:s", "mov_text", "-metadata:s:s:0", f"language={VOICE_MAP[payload.target_language]['subtitle_language']}"])
    args.extend([
        "-c:v", "copy", "-c:a", "aac", "-b:a", "192k", "-t", f"{duration:.3f}",
        "-movflags", "+faststart", str(output_path)
    ])
    run_command(args, timeout=1200)
    return {
        "job_id": ident,
        "video_file": f"/export/{ident}/download",
        "duration_seconds": round(duration, 3),
        "subtitles_embedded": payload.include_subtitles,
        "original_audio_volume": payload.original_audio_volume,
        "status": "exported",
        "note": "Video frames are preserved; this export does not alter mouth movement or perform AI lip-sync.",
    }


@app.get("/export/{job_id}/download")
def download_export(job_id: str):
    path = require_file(job_file(job_id, "_urdu_dubbed.mp4"), "Exported video")
    return FileResponse(path, media_type="video/mp4", filename="video-urdu-ai-dubbed.mp4")


@app.get("/export/{job_id}/subtitles")
def download_subtitles(job_id: str):
    """Download exported subtitles as a UTF-8 SRT file."""
    path = require_file(job_file(job_id, ".srt"), "Subtitle file")
    return FileResponse(path, media_type="application/x-subrip; charset=utf-8",
                        filename="video-urdu-ai-subtitles.srt")
