# Roadwarden Menu-Only mesm-tts Mod (Local HTTP Server)
# Speaks:
#   - Main dialogue/caption text displayed inside `menu:` (nvl_menu) blocks
#   - The choice clicked by the player (optional, queued with 0.4s silence pause)
#
# Uses local mesm-tts HTTP server (tts_mesm/server.py) on port 8880, keeping the
# model warm in memory for fast (~0.5s) CPU synthesis. Starts and stops automatically.
#
# Controls:
#   F9  - Toggle TTS on/off (immediately stops speech when turned off)
#   F10 - Stop current speech

default persistent.tts_enabled = True
define config.has_voice = True

init 999 python:
    import hashlib
    import json
    import os
    import re
    import subprocess
    import threading
    import time
    import urllib2

    # --- Configuration ---
    _TTS_VOICE = "heart"               # UK male gentle narrator (also try: edwin, miles, trevor, heart, wren, ...)
    _TTS_VOICE_CHOICES = True         # Speak the choice clicked by the player
    _TTS_PLAYER_VOICE = "hugh"        # Player choice voice
    _TTS_CHOICE_SILENCE = True        # Add a 0.4s pause (tts_mesm/_silence.wav) after the player's response
    _TTS_SPEED = 1.00                 # 0.5 to 2.0 (1.0 = normal speed)
    _TTS_CACHE_ENABLED = False        # False = no cache (temp WAVs cleared on quit); True = cache in game/tts_cache/

    _TTS_PORT = 8880
    _TTS_SERVER_URL = "http://127.0.0.1:%d/tts" % _TTS_PORT
    _TTS_HEALTH_URL = "http://127.0.0.1:%d/voices" % _TTS_PORT

    _TTS_GAME_DIR = config.gamedir
    _TTS_BASE_DIR = os.path.dirname(_TTS_GAME_DIR)
    _TTS_MESM_DIR = os.path.join(_TTS_BASE_DIR, "tts_mesm")
    _TTS_PYTHON_EXE = os.path.join(_TTS_MESM_DIR, ".venv", "Scripts", "python.exe")
    _TTS_SERVER_SCRIPT = os.path.join(_TTS_MESM_DIR, "server.py")
    _TTS_CACHE_DIR = os.path.join(_TTS_GAME_DIR, "tts_cache")
    _TTS_TMP_DIR = os.path.join(_TTS_MESM_DIR, "_tmp")
    _TTS_SILENCE_FILE = os.path.join(_TTS_MESM_DIR, "_silence.wav")

    if _TTS_CACHE_ENABLED and not os.path.exists(_TTS_CACHE_DIR):
        try:
            os.makedirs(_TTS_CACHE_DIR)
        except Exception:
            pass
    if not _TTS_CACHE_ENABLED and not os.path.exists(_TTS_TMP_DIR):
        try:
            os.makedirs(_TTS_TMP_DIR)
        except Exception:
            pass

    # --- State ---
    _tts_server_proc = None
    _tts_last_start_attempt = 0.0
    _tts_gen = 0
    _tts_seq = 0
    _tts_pending = []                 # list of (gen, audio_key, queue_flag) consumed on main thread
    _tts_choice_just_played = False
    _tts_audio_files = {}             # virtual key -> absolute path inside tts_mesm/_tmp/

    def _tts_server_healthy():
        try:
            resp = urllib2.urlopen(_TTS_HEALTH_URL, timeout=0.4)
            resp.read()
            resp.close()
            return True
        except Exception:
            return False

    def _tts_ensure_server():
        global _tts_server_proc, _tts_last_start_attempt
        if _tts_server_healthy():
            return
        if _tts_server_proc is not None and _tts_server_proc.poll() is None:
            return
        now = time.time()
        if now - _tts_last_start_attempt < 10.0:
            return
        _tts_last_start_attempt = now
        if not os.path.exists(_TTS_PYTHON_EXE) or not os.path.exists(_TTS_SERVER_SCRIPT):
            return
        try:
            startupinfo = None
            creationflags = 0
            if os.name == "nt":
                startupinfo = subprocess.STARTUPINFO()
                startupinfo.dwFlags |= subprocess.STARTF_USESHOWWINDOW
                startupinfo.wShowWindow = 0  # SW_HIDE
                creationflags = 0x08000000  # CREATE_NO_WINDOW
            _tts_server_proc = subprocess.Popen(
                [_TTS_PYTHON_EXE, _TTS_SERVER_SCRIPT],
                cwd=_TTS_MESM_DIR,
                startupinfo=startupinfo,
                creationflags=creationflags,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
            )
        except Exception:
            _tts_server_proc = None

    def _tts_shutdown_server():
        global _tts_server_proc
        _tts_stop()
        if _tts_server_proc is not None:
            try:
                if _tts_server_proc.poll() is None:
                    _tts_server_proc.terminate()
            except Exception:
                pass
            _tts_server_proc = None

    # Dedicated TTS channel so Ren'Py's built-in voice_interact() never stops playback
    _TTS_CHANNEL = "tts_mod"
    renpy.music.register_channel(_TTS_CHANNEL, mixer="voice", loop=False, stop_on_mute=True, tight=False)

    _TTS_SILENCE_KEY = "_tts_silence.wav"

    def _tts_file_open_callback(name):
        if name == _TTS_SILENCE_KEY and os.path.exists(_TTS_SILENCE_FILE):
            try:
                return open(_TTS_SILENCE_FILE, "rb")
            except Exception:
                return None
        path = _tts_audio_files.get(name)
        if path and os.path.exists(path):
            try:
                return open(path, "rb")
            except Exception:
                return None
        return None

    if _tts_file_open_callback not in renpy.loader.file_open_callbacks:
        renpy.loader.file_open_callbacks.append(_tts_file_open_callback)

    def _tts_cleanup_tmp(keep_count=6):
        if not os.path.exists(_TTS_TMP_DIR):
            return
        try:
            files = [
                os.path.join(_TTS_TMP_DIR, f)
                for f in os.listdir(_TTS_TMP_DIR)
                if f.endswith(".wav")
            ]
            if len(files) <= keep_count:
                return
            files.sort(key=lambda p: os.path.getmtime(p))
            for old in files[:-keep_count]:
                try:
                    os.remove(old)
                except Exception:
                    pass
        except Exception:
            pass

    def _tts_stop():
        global _tts_gen, _tts_pending, _tts_choice_just_played
        _tts_gen += 1
        _tts_pending = []
        _tts_choice_just_played = False
        try:
            renpy.music.stop(channel=_TTS_CHANNEL, fadeout=0.05)
        except Exception:
            pass

    def _tts_clean_text(text):
        if not text:
            return u""
        try:
            if isinstance(text, str):
                text = text.decode("utf-8", "ignore")
        except Exception:
            pass
        # Substitute Ren'Py variables like [pcname], [horsename]
        try:
            text = renpy.substitute(text)
        except Exception:
            pass
        # Strip Ren'Py text tags like {i}, {/i}, {b}, {color=#fff}, {w}, {p}
        try:
            text = renpy.filter_text_tags(text, allow=set())
        except Exception:
            text = re.sub(r"\{[^}]*\}", u"", text)
        # Normalize paragraph breaks & whitespace for natural pacing
        text = text.replace(u"\\n", u"\n")
        text = re.sub(r"\n{2,}", u". ", text)
        text = re.sub(r"\s+", u" ", text).strip()
        text = re.sub(r"([.!?])\s*\.", r"\1", text)
        return text

    def _tts_play_key(audio_key, queue_after=False):
        try:
            if queue_after and renpy.music.is_playing(channel=_TTS_CHANNEL):
                if _TTS_CHOICE_SILENCE and os.path.exists(_TTS_SILENCE_FILE):
                    renpy.music.queue(_TTS_SILENCE_KEY, channel=_TTS_CHANNEL, loop=False)
                renpy.music.queue(audio_key, channel=_TTS_CHANNEL, loop=False)
            else:
                renpy.music.play(audio_key, channel=_TTS_CHANNEL, loop=False)
        except Exception:
            pass

    def _tts_periodic():
        global _tts_pending
        if not _tts_pending:
            return
        items = _tts_pending
        _tts_pending = []
        for gen, audio_key, queue_after in items:
            if gen == _tts_gen and persistent.tts_enabled:
                _tts_play_key(audio_key, queue_after=queue_after)

    def _tts_worker(gen, text, abs_path, audio_key, voice, queue_after):
        _tts_ensure_server()
        try:
            payload = json.dumps({
                "text": text,
                "voice": voice,
                "speed": _TTS_SPEED,
                "cache": False,
            }).encode("utf-8")
            req = urllib2.Request(
                _TTS_SERVER_URL,
                data=payload,
                headers={"Content-Type": "application/json"},
            )
            resp = urllib2.urlopen(req, timeout=20)
            wav_data = resp.read()
            resp.close()

            if not wav_data or len(wav_data) <= 44:
                return

            tmp_path = abs_path + ".tmp.wav"
            with open(tmp_path, "wb") as f:
                f.write(wav_data)
            if os.path.exists(abs_path):
                os.remove(abs_path)
            os.rename(tmp_path, abs_path)

            if gen == _tts_gen:
                if not _TTS_CACHE_ENABLED:
                    _tts_audio_files[audio_key] = abs_path
                _tts_pending.append((gen, audio_key, queue_after))
            if not _TTS_CACHE_ENABLED:
                _tts_cleanup_tmp()
        except Exception:
            pass

    def _tts_speak(text, voice=None, queue_after=False):
        global _tts_seq
        if not queue_after:
            _tts_stop()
        if not persistent.tts_enabled:
            return
        cleaned = _tts_clean_text(text)
        if not cleaned:
            return

        v_name = voice or _TTS_VOICE
        if _TTS_CACHE_ENABLED:
            digest = hashlib.md5(cleaned.encode("utf-8")).hexdigest()
            filename = "%s-%s.wav" % (v_name, digest)
            abs_path = os.path.join(_TTS_CACHE_DIR, filename)
            audio_key = "tts_cache/" + filename

            # Instant playback if cached
            if os.path.exists(abs_path) and os.path.getsize(abs_path) > 44:
                _tts_play_key(audio_key, queue_after=queue_after)
                return
        else:
            _tts_seq += 1
            filename = "line_%d_%d.wav" % (_tts_gen, _tts_seq)
            abs_path = os.path.join(_TTS_TMP_DIR, filename)
            audio_key = "_tts_tmp_%d_%d.wav" % (_tts_gen, _tts_seq)

        my_gen = _tts_gen
        t = threading.Thread(target=_tts_worker, args=(my_gen, cleaned, abs_path, audio_key, v_name, queue_after))
        t.daemon = True
        t.start()

    def _tts_get_menu_text():
        nvl = getattr(store, "nvl_list", None)
        if not nvl:
            return u""
        entry = nvl[-1]
        if not entry:
            return u""
        try:
            what = entry[1]
        except Exception:
            return u""
        return what or u""

    # Wrap Ren'Py's menu function (nvl_menu in Roadwarden)
    _tts_orig_menu = store.menu

    def _tts_menu_wrapper(items):
        global _tts_choice_just_played
        menu_text = _tts_get_menu_text()
        should_queue = _tts_choice_just_played
        _tts_choice_just_played = False

        if menu_text:
            _tts_speak(menu_text, queue_after=should_queue)

        # Keep mapping of (caption, value) so we can voice the clicked choice
        choice_pairs = []
        if _TTS_VOICE_CHOICES and items:
            for item in items:
                try:
                    caption, val = item[0], item[1]
                    if caption and val is not None:
                        choice_pairs.append((caption, val))
                except Exception:
                    pass

        rv = _tts_orig_menu(items)

        if _TTS_VOICE_CHOICES and rv is not None:
            chosen_text = None
            for caption, val in choice_pairs:
                # In Ren'Py with config.menu_actions=True, val is a ChoiceReturn object
                raw_val = getattr(val, "value", val)
                if raw_val == rv:
                    chosen_text = caption
                    break
            if chosen_text:
                _tts_speak(chosen_text, voice=_TTS_PLAYER_VOICE, queue_after=False)
                _tts_choice_just_played = True
            else:
                _tts_stop()
        else:
            _tts_stop()

        return rv

    store.menu = _tts_menu_wrapper

    def _tts_toggle():
        persistent.tts_enabled = not persistent.tts_enabled
        if not persistent.tts_enabled:
            _tts_stop()
            renpy.notify("TTS: Off")
        else:
            renpy.notify("TTS: On")

    def _tts_on_quit():
        _tts_shutdown_server()
        if os.path.exists(_TTS_TMP_DIR):
            try:
                for f in os.listdir(_TTS_TMP_DIR):
                    if f.endswith(".wav"):
                        try:
                            os.remove(os.path.join(_TTS_TMP_DIR, f))
                        except Exception:
                            pass
            except Exception:
                pass

    # Warm up the local mesm-tts server when the game starts
    _tts_ensure_server()

    if _tts_periodic not in config.periodic_callbacks:
        config.periodic_callbacks.append(_tts_periodic)
    if _tts_on_quit not in config.quit_callbacks:
        config.quit_callbacks.append(_tts_on_quit)

    # Register F9 toggle and F10 stop hotkeys
    config.keymap["tts_toggle"] = ["K_F9"]
    config.keymap["tts_stop"] = ["K_F10"]
    config.underlay.append(renpy.Keymap(tts_toggle=_tts_toggle, tts_stop=_tts_stop))
