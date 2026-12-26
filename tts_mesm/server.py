"""HTTP text-to-speech service: POST /tts with JSON, get a WAV back."""
import hashlib
import io
import json
import os
import tempfile
import threading
from contextlib import asynccontextmanager
from pathlib import Path

import numpy as np
from fastapi import FastAPI, HTTPException, Response
from pydantic import BaseModel, ConfigDict, Field

import tts

CACHE_DIR = Path(os.environ.get("TTS_CACHE_DIR", Path(__file__).parent.joinpath("cache")))
HOST = os.environ.get("TTS_HOST", "127.0.0.1")
PORT = int(os.environ.get("TTS_PORT", "8880"))


class SpeechRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    text: str = Field(min_length=1, max_length=10_000)
    voice: str = "heart"
    speed: float = Field(default=1.0, ge=0.5, le=2.0)
    cache: bool = True


class Synthesizer:
    """Loads voices on first use. One request is synthesized at a time."""

    def __init__(self):
        self.voices = tts.load_voices()
        self._g2p = tts.make_g2p()
        self._loaded = {}
        self._lock = threading.Lock()

    def wav(self, text: str, voice: str, speed: float) -> bytes:
        with self._lock:
            if voice not in self._loaded:
                self._loaded[voice] = tts.MesmTTS(voice, g2p=self._g2p)
            audio = self._loaded[voice].synth(text, speed)
        if not audio.size:
            raise ValueError("text contains nothing to speak")
        return encode_wav(audio)


def encode_wav(audio: np.ndarray) -> bytes:
    """16-bit mono PCM at 24 kHz."""
    buffer = io.BytesIO()
    tts.write_wav(buffer, audio)
    return buffer.getvalue()


def cache_path(req: SpeechRequest) -> Path:
    """voice-contenthash.wav. The hash covers everything besides the voice that changes the audio."""
    key = json.dumps([req.text, req.speed])
    return CACHE_DIR.joinpath(f"{req.voice}-{hashlib.sha256(key.encode()).hexdigest()[:32]}.wav")


def write_atomic(path: Path, data: bytes) -> None:
    """Write then rename, so a concurrent request never reads a partial file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, suffix=".tmp")
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(data)
        os.replace(tmp, path)
    except BaseException:
        os.unlink(tmp)
        raise


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.synth = Synthesizer()
    yield


app = FastAPI(title="mesm-tts service", lifespan=lifespan)


@app.get("/voices")
def voices() -> list[str]:
    return list(app.state.synth.voices)


@app.post("/tts", response_class=Response, responses={200: {"content": {"audio/wav": {}}}})
def speak(req: SpeechRequest) -> Response:
    synth = app.state.synth
    if req.voice not in synth.voices:
        raise HTTPException(422, f"unknown voice {req.voice!r}; one of: {', '.join(synth.voices)}")

    path = cache_path(req)
    if req.cache and path.is_file():
        return wav_response(path.read_bytes(), path.name, "hit")
    try:
        data = synth.wav(req.text, req.voice, req.speed)
    except ValueError as e:
        raise HTTPException(422, str(e)) from e
    if req.cache:
        write_atomic(path, data)
    return wav_response(data, path.name, "miss" if req.cache else "bypass")


def wav_response(data: bytes, name: str, cache_status: str) -> Response:
    return Response(data, media_type="audio/wav", headers={
        "Content-Disposition": f'inline; filename="{name}"',
        "X-Cache": cache_status,
    })


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host=HOST, port=PORT)
