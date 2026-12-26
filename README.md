# Roadwarden mesm-tts Mod

Fast offline CPU text-to-speech mod for **Roadwarden** (Ren'Py 7.5.2) using [mesm-tts](https://github.com/yene/mesm-tts-example) over a local HTTP server.

- Speaks the main story/dialogue caption inside `menu:` (`nvl_menu`) blocks.
- Speaks the choice clicked by the player, followed by a **0.4s silence pause** (`tts_mesm/_silence.wav`), then queues the narrator's response seamlessly.
- Keeps the voice model warm in RAM on `http://127.0.0.1:8880` for **~0.5s** CPU responses — starts and stops automatically with Roadwarden.
- **Caching is off by default** (`_TTS_CACHE_ENABLED = False`): temporary `.wav` files are stored in `tts_mesm/_tmp/` and deleted automatically on quit.
- No original Roadwarden game files are modified.

[Example mp4](example.mp4)

## Requirements
- Windows
- **Roadwarden** (Steam installation)
- [`uv`](https://docs.astral.sh/uv/) (manages the isolated Python 3.11 environment)

## Installation

1. Copy these files into your Roadwarden directory (next to `Roadwarden.exe`):
   - `game/tts_mod.rpy`
   - `tts_mesm/` (contains `server.py`, `tts.py`, `pyproject.toml`, `.python-version`, `uv.lock`, `_silence.wav`)

2. Make sure no other TTS mod files (e.g., `tts_mod_elevenlabs.rpy` / `.rpyc`) are inside `game/`.

3. Open a terminal inside `tts_mesm\` and install dependencies with `uv`:
   ```powershell
   uv sync
   ```

4. *(Optional)* To recreate or adjust the **0.4s** silence pause (`tts_mesm/_silence.wav`):
   ```powershell
   uv run python -c "import tts, numpy as np; f=open('_silence.wav','wb'); tts.write_wav(f, np.zeros(int(24000*0.4), dtype=np.float32)); f.close()"
   ```

5. Launch Roadwarden. The local `mesm-tts` server starts and stops automatically in the background (or run it manually anytime with `uv run server.py`). Selected voices download automatically from Hugging Face on first use (3–7 MB).

## Controls
- **`F9`** — Toggle TTS on/off (stops active speech immediately)
- **`F10`** — Stop current speech

## Configuration
Edit [game/tts_mod.rpy](game/tts_mod.rpy) and restart Roadwarden:
```python
_TTS_VOICE = "hugh"               # Narrator voice
_TTS_VOICE_CHOICES = True         # Speak the choice clicked by the player
_TTS_PLAYER_VOICE = "hugh"        # Player choice voice
_TTS_CHOICE_SILENCE = True        # 0.4s pause (tts_mesm/_silence.wav) after player choice
_TTS_SPEED = 1.00                 # 0.5 to 2.0 (1.0 = normal speed)
_TTS_CACHE_ENABLED = False        # False = no cache (temp WAVs cleared on quit); True = cache in game/tts_cache/
```

All 10 available voices:
- **Male UK:** `hugh` *(current)*, `edwin`
- **Male US:** `miles`, `trevor`
- **Female UK:** `bryony`, `maeve`
- **Female US:** `heart` *(upstream repo default)*, `wren`, `everly`, `hadley`

## Caching
- **Disabled by default** (`_TTS_CACHE_ENABLED = False`): sends `"cache": false` to `server.py`, writes temporary `.wav` files into `tts_mesm/_tmp/`, and removes them automatically when Roadwarden closes.
- Set `_TTS_CACHE_ENABLED = True` to cache `<voice>-<md5_of_text>.wav` files inside `game/tts_cache/`.

## Uninstall
Delete:
- `tts_mesm/`
- `game/tts_mod.rpy` (and `game/tts_mod.rpyc` if generated)
- `game/tts_cache/` (if present)
