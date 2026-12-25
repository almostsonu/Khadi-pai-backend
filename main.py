import os
import re
import json
import time
import asyncio
import subprocess
import tempfile
import shutil
from typing import Optional
from fastapi import FastAPI, WebSocket, WebSocketDisconnect, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse, FileResponse
from pydantic import BaseModel
import httpx
import imageio_ffmpeg

app = FastAPI(title="Khadi-Pai Backend")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

SARVAM_API_KEY = os.getenv("SARVAM_API_KEY", "").strip()
ELEVENLABS_API_KEY = os.getenv("ELEVENLABS_API_KEY", "").strip()
DEEPGRAM_API_KEY = os.getenv("DEEPGRAM_API_KEY", "").strip()

FFMPEG_EXE = imageio_ffmpeg.get_ffmpeg_exe()
TEMP_AUDIO_DIR = tempfile.mkdtemp(prefix="khadipai_")

DEFAULT_GALTI = {
    "सरफेसी": "सरफ़ेसी",
    "लोक सभा": "लोकसभा",
    "जन संपर्क": "जनसम्पर्क",
    "जनसंपर्क": "जनसम्पर्क",
    "प्रधान मंत्री": "प्रधानमंत्री",
    "मुख्य मंत्री": "मुख्यमंत्री",
}

def clean_hindi_text(text: str, custom_terms: Optional[list] = None) -> str:
    if not text:
        return ""
    res = text.strip()
    for wrong, right in DEFAULT_GALTI.items():
        res = re.sub(re.escape(wrong), right, res, flags=re.IGNORECASE)
    if custom_terms:
        for item in custom_terms:
            w = item.get("wrong", "").strip()
            r = item.get("right", "").strip()
            if w and r:
                res = re.sub(re.escape(w), r, res, flags=re.IGNORECASE)
    res = re.sub(r"\s+([,।?!])", r"\1", res)
    res = re.sub(r"\.(\s|$)", r"।\1", res)
    return res

def extract_video_id(url: str) -> Optional[str]:
    patterns = [
        r"(?:v=|\/)([0-9A-Za-z_-]{11}).*",
        r"(?:youtu\.be\/)([0-9A-Za-z_-]{11})",
        r"(?:embed\/)([0-9A-Za-z_-]{11})",
        r"(?:live\/)([0-9A-Za-z_-]{11})",
        r"(?:shorts\/)([0-9A-Za-z_-]{11})",
    ]
    for p in patterns:
        m = re.search(p, url)
        if m:
            return m.group(1)
    return None

async def resolve_youtube_stream(url: str):
    video_id = extract_video_id(url)
    title = "YouTube Live Stream"

    # 1. Try public Piped / Invidious API mirrors first to bypass Render IP 429 block
    if video_id:
        mirrors = [
            f"https://pipedapi.kavin.rocks/streams/{video_id}",
            f"https://pipedapi.adminforge.de/streams/{video_id}",
            f"https://api.piped.projectsegfau.lt/streams/{video_id}",
            f"https://inv.nadeko.net/api/v1/videos/{video_id}",
            f"https://invidious.nerdvpn.de/api/v1/videos/{video_id}",
        ]
        async with httpx.AsyncClient(timeout=12.0, follow_redirects=True) as client:
            for m_url in mirrors:
                try:
                    r = await client.get(m_url)
                    if r.status_code == 200:
                        data = r.json()
                        if "audioStreams" in data and data["audioStreams"]:
                            title = data.get("title", title)
                            streams = sorted(data["audioStreams"], key=lambda x: x.get("bitrate", 0), reverse=True)
                            stream_url = streams[0].get("url")
                            if stream_url:
                                return title, stream_url, None
                        elif "hls" in data and data["hls"]:
                            title = data.get("title", title)
                            return title, data["hls"], None
                        elif "adaptiveFormats" in data:
                            title = data.get("title", title)
                            aud = [f for f in data["adaptiveFormats"] if "audio" in f.get("type", "")]
                            if aud and aud[0].get("url"):
                                return title, aud[0]["url"], None
                        elif data.get("hlsUrl"):
                            title = data.get("title", title)
                            return title, data["hlsUrl"], None
                except Exception:
                    continue

    # 2. Fallback to yt-dlp with tv_embedded & ios clients (avoids webpage 429)
    client_modes = [
        "youtube:player_client=tv_embedded,mediaconnect",
        "youtube:player_client=ios,android_vr",
    ]
    last_err = ""
    for c_arg in client_modes:
        cmd_info = [
            "yt-dlp",
            "--no-playlist",
            "--no-check-certificates",
            "--extractor-args", c_arg,
            "-f", "bestaudio/best",
            "--get-title",
            "--get-url",
            url
        ]
        proc = await asyncio.create_subprocess_exec(
            *cmd_info,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE
        )
        stdout, stderr = await proc.communicate()
        lines = [l.strip() for l in stdout.decode("utf-8", errors="ignore").splitlines() if l.strip()]
        if len(lines) >= 2:
            return lines[0], lines[1], None
        last_err = stderr.decode("utf-8", errors="ignore")[:250]

    return None, None, last_err

async def transcribe_chunk_sarvam(wav_path: str) -> str:
    if not SARVAM_API_KEY:
        return "[Error: SARVAM_API_KEY missing in Render]"
    url = "https://api.sarvam.ai/speech-to-text"
    headers = {"api-subscription-key": SARVAM_API_KEY}
    async with httpx.AsyncClient(timeout=30.0) as client:
        with open(wav_path, "rb") as f:
            files = {"file": ("chunk.wav", f, "audio/wav")}
            data = {"model": "saarika:v2", "language_code": "hi-IN"}
            resp = await client.post(url, headers=headers, files=files, data=data)
            if resp.status_code == 200:
                return resp.json().get("transcript", "")
            return f"[Sarvam Error {resp.status_code}: {resp.text[:100]}]"

async def transcribe_chunk_elevenlabs(wav_path: str) -> str:
    if not ELEVENLABS_API_KEY:
        return "[Error: ELEVENLABS_API_KEY missing in Render]"
    url = "https://api.elevenlabs.io/v1/speech-to-text"
    headers = {"xi-api-key": ELEVENLABS_API_KEY}
    async with httpx.AsyncClient(timeout=30.0) as client:
        with open(wav_path, "rb") as f:
            files = {"file": ("chunk.wav", f, "audio/wav")}
            data = {"model_id": "scribe_v1", "language_code": "hin"}
            resp = await client.post(url, headers=headers, files=files, data=data)
            if resp.status_code == 200:
                return resp.json().get("text", "")
            return f"[ElevenLabs Error {resp.status_code}: {resp.text[:100]}]"

async def transcribe_chunk_deepgram(wav_path: str) -> str:
    if not DEEPGRAM_API_KEY:
        return "[Error: DEEPGRAM_API_KEY missing in Render]"
    url = "https://api.deepgram.com/v1/listen?model=nova-2&language=hi&smart_format=true"
    headers = {
        "Authorization": f"Token {DEEPGRAM_API_KEY}",
        "Content-Type": "audio/wav"
    }
    async with httpx.AsyncClient(timeout=30.0) as client:
        with open(wav_path, "rb") as f:
            audio_bytes = f.read()
        resp = await client.post(url, headers=headers, content=audio_bytes)
        if resp.status_code == 200:
            data = resp.json()
            try:
                return data["results"]["channels"][0]["alternatives"][0]["transcript"]
            except Exception:
                return ""
        return f"[Deepgram Error {resp.status_code}: {resp.text[:100]}]"

async def transcribe_audio_file(wav_path: str, engine: str) -> str:
    eng = (engine or "sarvam").lower()
    if eng == "elevenlabs":
        return await transcribe_chunk_elevenlabs(wav_path)
    elif eng == "deepgram":
        return await transcribe_chunk_deepgram(wav_path)
    return await transcribe_chunk_sarvam(wav_path)

@app.get("/")
def root():
    return {"status": "ok", "service": "Khadi-Pai Realtime Engine v2"}

@app.get("/api/audio/{filename}")
def get_audio(filename: str):
    file_path = os.path.join(TEMP_AUDIO_DIR, os.path.basename(filename))
    if not os.path.exists(file_path):
        raise HTTPException(status_code=404, detail="Audio not found")
    return FileResponse(file_path, media_type="audio/wav")

class YoutubeStreamRequest(BaseModel):
    url: str
    engine: str = "sarvam"
    terms: Optional[list] = []

@app.post("/api/youtube-stream")
async def youtube_stream(req: YoutubeStreamRequest):
    async def event_generator():
        session_id = str(int(time.time() * 1000))
        session_dir = os.path.join(TEMP_AUDIO_DIR, session_id)
        os.makedirs(session_dir, exist_ok=True)

        video_title, stream_url, err_msg = await resolve_youtube_stream(req.url)
        if not stream_url:
            yield f"data: {json.dumps({'error': f'YouTube ने Render सर्वर IP पर सीधा लिंक ब्लॉक किया है (429)। कृपया ऊपर "टैब ऑडियो (लाइव)" बटन दबाकर YouTube टैब चुनें, या थोड़ी देर बाद प्रयास करें। ({err_msg})'})}\n\n"
            return

        yield f"data: {json.dumps({'title': video_title, 'status': 'Streaming live audio...'})}\n\n"

        segment_pattern = os.path.join(session_dir, "chunk_%04d.wav")
        ffmpeg_cmd = [
            FFMPEG_EXE,
            "-reconnect", "1",
            "-reconnect_streamed", "1",
            "-reconnect_delay_max", "5",
            "-i", stream_url,
            "-vn",
            "-acodec", "pcm_s16le",
            "-ar", "16000",
            "-ac", "1",
            "-f", "segment",
            "-segment_time", "4",
            "-reset_timestamps", "1",
            segment_pattern
        ]

        ffmpeg_proc = await asyncio.create_subprocess_exec(
            *ffmpeg_cmd,
            stdout=asyncio.subprocess.DEVNULL,
            stderr=asyncio.subprocess.DEVNULL
        )

        chunk_idx = 0
        try:
            while True:
                current_chunk = os.path.join(session_dir, f"chunk_{chunk_idx:04d}.wav")
                next_chunk = os.path.join(session_dir, f"chunk_{chunk_idx + 1:04d}.wav")

                if os.path.exists(next_chunk) or (ffmpeg_proc.returncode is not None and os.path.exists(current_chunk)):
                    pub_name = f"{session_id}_{chunk_idx:04d}.wav"
                    pub_path = os.path.join(TEMP_AUDIO_DIR, pub_name)
                    shutil.copy2(current_chunk, pub_path)

                    raw_text = await transcribe_audio_file(current_chunk, req.engine)
                    cleaned = clean_hindi_text(raw_text, req.terms)

                    mins = (chunk_idx * 4) // 60
                    secs = (chunk_idx * 4) % 60
                    time_str = f"{mins:02d}:{secs:02d}"

                    payload = {
                        "chunk_index": chunk_idx,
                        "time": time_str,
                        "text": cleaned,
                        "audio_chunk_url": f"/api/audio/{pub_name}"
                    }
                    yield f"data: {json.dumps(payload)}\n\n"
                    chunk_idx += 1
                else:
                    if ffmpeg_proc.returncode is not None:
                        break
                    await asyncio.sleep(0.5)
        finally:
            if ffmpeg_proc.returncode is None:
                ffmpeg_proc.terminate()
            yield f"data: {json.dumps({'done': True})}\n\n"

    return StreamingResponse(event_generator(), media_type="text/event-stream")

@app.websocket("/ws/transcribe")
async def websocket_transcribe(websocket: WebSocket, engine: str = "sarvam"):
    await websocket.accept()
    chunk_counter = 0
    try:
        while True:
            audio_bytes = await websocket.receive_bytes()
            if not audio_bytes:
                continue
            webm_path = os.path.join(TEMP_AUDIO_DIR, f"ws_{id(websocket)}_{chunk_counter}.webm")
            wav_path = os.path.join(TEMP_AUDIO_DIR, f"ws_{id(websocket)}_{chunk_counter}.wav")
            with open(webm_path, "wb") as f:
                f.write(audio_bytes)

            subprocess.run(
                [FFMPEG_EXE, "-y", "-i", webm_path, "-ar", "16000", "-ac", "1", wav_path],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL
            )
            if os.path.exists(wav_path):
                text = await transcribe_audio_file(wav_path, engine)
                cleaned = clean_hindi_text(text)
                if cleaned:
                    await websocket.send_text(json.dumps({"transcript": cleaned, "is_final": True}))
            chunk_counter += 1
    except WebSocketDisconnect:
        pass
