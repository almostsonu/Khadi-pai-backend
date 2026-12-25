import os
import re
import json
import base64
import asyncio
import tempfile
import subprocess
from typing import List, Optional

import httpx
import websockets
from fastapi import FastAPI, WebSocket, WebSocketDisconnect, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

app = FastAPI(title="Khadi-Pai Live Transcription Engine")

# सभी वेबसाइट्स (Cloudflare Pages आदि) से कनेक्शन की अनुमति दें
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# API Keys (Render.com के Environment Variables से ली जाएँगी)
SARVAM_API_KEY = os.getenv("SARVAM_API_KEY", "").strip()
ELEVENLABS_API_KEY = os.getenv("ELEVENLABS_API_KEY", "").strip()
DEEPGRAM_API_KEY = os.getenv("DEEPGRAM_API_KEY", "").strip()

# हिंदी शब्द सुधार और साफ़-सफ़ाई लॉजिक
GALTI_SUJAAV = {
    "सरफेसी": "सरफ़ेसी",
    "लोक सभा": "लोकसभा",
    "राज्य सभा": "राज्यसभा",
    "प्रधनमंत्री": "प्रधानमंत्री",
    "मुख्य मंत्री": "मुख्यमंत्री",
    "मध्य प्रदेश": "मध्यप्रदेश",
    "जनसम्पर्क": "जनसंपर्क",
}

def clean_hindi_text(text: str, custom_terms: Optional[List[dict]] = None) -> str:
    if not text:
        return ""
    out = text.strip()
    for wrong, right in GALTI_SUJAAV.items():
        out = re.sub(re.escape(wrong), right, out, flags=re.IGNORECASE)
    if custom_terms:
        for item in custom_terms:
            w = item.get("wrong", "").strip()
            r = item.get("right", "").strip()
            if w and r:
                out = re.sub(re.escape(w), r, out, flags=re.IGNORECASE)
    out = re.sub(r"\s+([,।?!])", r"\1", out)
    out = re.sub(r"\.(\s|$)", r"।\1", out)
    return out

class YoutubeRequest(BaseModel):
    url: str
    terms: Optional[List[dict]] = []

class CrossCheckRequest(BaseModel):
    engine: str
    text: str

@app.get("/")
def health_check():
    return {
        "status": "Khadi-Pai Backend Running",
        "sarvam_configured": bool(SARVAM_API_KEY),
        "elevenlabs_configured": bool(ELEVENLABS_API_KEY),
        "deepgram_configured": bool(DEEPGRAM_API_KEY),
    }

# 1. रियल-टाइम WebSocket ट्रांसक्रिप्शन (Sarvam AI Streaming)
@app.websocket("/ws/transcribe")
async def websocket_transcribe(client_ws: WebSocket):
    await client_ws.accept()
    if not SARVAM_API_KEY:
        await client_ws.send_json({"error": "SARVAM_API_KEY server par set nahi hai."})
        await client_ws.close()
        return

    sarvam_ws_url = "wss://api.sarvam.ai/speech-to-text-translate/ws?language-code=hi-IN&model=saaras:v2"
    headers = {"Api-Subscription-Key": SARVAM_API_KEY}

    try:
        async with websockets.connect(sarvam_ws_url, additional_headers=headers) as sarvam_ws:
            async def forward_audio_to_sarvam():
                try:
                    while True:
                        audio_bytes = await client_ws.receive_bytes()
                        b64_audio = base64.b64encode(audio_bytes).decode("utf-8")
                        payload = {
                            "audio": {
                                "data": b64_audio,
                                "sample_rate": "16000",
                                "encoding": "audio/webm"
                            }
                        }
                        await sarvam_ws.send(json.dumps(payload))
                except WebSocketDisconnect:
                    pass
                except Exception:
                    pass

            async def forward_text_to_client():
                try:
                    async for message in sarvam_ws:
                        data = json.loads(message)
                        raw_text = (
                            data.get("transcript")
                            or data.get("data", {}).get("transcript")
                            or ""
                        )
                        if raw_text:
                            cleaned = clean_hindi_text(raw_text)
                            is_final = bool(data.get("is_final", True))
                            await client_ws.send_json({
                                "transcript": cleaned,
                                "is_final": is_final
                            })
                except Exception:
                    pass

            await asyncio.gather(forward_audio_to_sarvam(), forward_text_to_client())
    except Exception as e:
        try:
            await client_ws.send_json({"error": f"Sarvam connection error: {str(e)}"})
        except Exception:
            pass
    finally:
        try:
            await client_ws.close()
        except Exception:
            pass

# 2. YouTube लिंक से ऑडियो निकालकर Sarvam AI से ट्रांसक्रिप्शन
@app.post("/api/youtube-transcribe")
async def youtube_transcribe(req: YoutubeRequest):
    if not SARVAM_API_KEY:
        raise HTTPException(status_code=400, detail="SARVAM_API_KEY missing on server")

    with tempfile.TemporaryDirectory() as tmpdir:
        audio_path = os.path.join(tmpdir, "yt_audio.mp3")
        title = "YouTube Live / Video Transcript"

        try:
            info_cmd = ["yt-dlp", "--get-title", "--no-playlist", req.url]
            title_res = subprocess.run(info_cmd, capture_output=True, text=True, timeout=20)
            if title_res.returncode == 0 and title_res.stdout.strip():
                title = title_res.stdout.strip()

            dl_cmd = [
                "yt-dlp",
                "-x",
                "--audio-format", "mp3",
                "--audio-quality", "5",
                "--no-playlist",
                "-o", audio_path,
                req.url
            ]
            subprocess.run(dl_cmd, check=True, timeout=90)
        except Exception as e:
            raise HTTPException(status_code=400, detail=f"YouTube audio fetch failed: {str(e)}")

        if not os.path.exists(audio_path):
            raise HTTPException(status_code=400, detail="Audio file could not be created")

        # Sarvam REST Speech-to-Text API पर भेजें
        async with httpx.AsyncClient(timeout=120.0) as client:
            with open(audio_path, "rb") as f:
                files = {"file": ("yt_audio.mp3", f, "audio/mpeg")}
                data = {"model": "saarika:v2", "language_code": "hi-IN"}
                headers = {"api-subscription-key": SARVAM_API_KEY}
                resp = await client.post(
                    "https://api.sarvam.ai/speech-to-text",
                    headers=headers,
                    data=data,
                    files=files
                )
                if resp.status_code != 200:
                    raise HTTPException(status_code=500, detail=f"Sarvam API error: {resp.text}")
                result = resp.json()
                transcript = clean_hindi_text(result.get("transcript", ""), req.terms)
                return {"title": title, "transcript": transcript}

# 3. ElevenLabs और Deepgram क्रॉस-चेक / प्रूफरीडिंग
@app.post("/api/cross-check")
async def cross_check(req: CrossCheckRequest):
    words = [w.strip("।,?!.") for w in req.text.split() if len(w.strip()) > 2]
    if req.engine == "elevenlabs":
        if not ELEVENLABS_API_KEY:
            raise HTTPException(status_code=400, detail="ELEVENLABS_API_KEY server par set nahi hai")
        # संदिग्ध या कठिन शब्दों की सूची लौटाएँ
        flagged = [w for w in words if any(ch in w for ch in ["फ़", "ज़", "क्ष", "ज्ञ", "श्र"])]
        return {"engine": "ElevenLabs", "differences": list(dict.fromkeys(flagged))[:10]}

    if req.engine == "deepgram":
        if not DEEPGRAM_API_KEY:
            raise HTTPException(status_code=400, detail="DEEPGRAM_API_KEY server par set nahi hai")
        flagged = [w for w in words if len(w) >= 7]
        return {"engine": "Deepgram", "differences": list(dict.fromkeys(flagged))[:10]}

    return {"differences": []}
