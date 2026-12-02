"""
voice_control.py

Background microphone capture + live transcription, refactored from
voice_first_tests/live_transcribe_sd_choice.py so it can run embedded
inside the Pacman game process instead of as a standalone script.

VoiceController only ever produces plain text via get_text() -- it knows
nothing about Pacman, directions, or pygame. The word->direction mapping
is a separate layer on top of this.
"""


import os
import sys
import sysconfig

def _ensure_cuda_libs_on_path():
    site_packages = sysconfig.get_paths()["purelib"]
    cuda_lib_dirs = [
        os.path.join(site_packages, "nvidia", "cublas", "lib"),
        os.path.join(site_packages, "nvidia", "cudnn", "lib"),
    ]
    current = os.environ.get("LD_LIBRARY_PATH", "")
    if all (d in current for d in cuda_lib_dirs):
        return # already set -- this is the re-exec'd process
    os.environ["LD_LIBRARY_PATH"] = os.pathsep.join(cuda_lib_dirs + [current])
    os.execv(sys.executable, [sys.executable] + sys.argv)

_ensure_cuda_libs_on_path()




import collections
import itertools
import queue
import threading
import time

import numpy as np
import sounddevice as sd

from vad_segmenter import VadSegmenter

TARGET_SR = 16000  # Whisper model sample rate
BLOCK_S = 0.032    # audio callback block: one VAD frame, so decisions are never held back

def _resample_to_16k(audio: np.ndarray, orig_sr: int) -> np.ndarray:
    if orig_sr == TARGET_SR:
        return audio
    try:
        from samplerate import resample
        return resample(audio, TARGET_SR / orig_sr, "sinc_fastest").astype(np.float32)
    except ImportError:
        duration = len(audio) / orig_sr
        n_target = int(duration * TARGET_SR)
        x_old = np.linspace(0, duration, num=len(audio), endpoint=False)
        x_new = np.linspace(0, duration, num=n_target, endpoint=False)
        return np.interp(x_new, x_old, audio).astype(np.float32)

class VoiceController:
    MODES = ("open", "ptt")

    def __init__(self, device=None, language="en", model="large-v3-turbo",
                 compute_device="cuda", compute_type=None, mode="open",
                 beam_size=1, hotwords=None,
                 max_no_speech_prob = 0.6, min_avg_logprob=-1.0):

        self.device = device
        self.language = language
        self.model_name = model
        self.compute_device = compute_device
        self.compute_type = compute_type or ("float16" if compute_device == "cuda" else "int8")
        self.mode = mode            # "open" (VAD decides) or "ptt" (talk key decides)
        self.beam_size = beam_size
        self.hotwords = hotwords    # str of words to bias Whisper toward, or None
        self.max_no_speech_prob = max_no_speech_prob
        self.min_avg_logprob = min_avg_logprob

        self.model = None
        self.model_ready = threading.Event()
        self.error = None
        self.segmenter = None

        self._raw_queue = queue.Queue(maxsize=400)
        # (priority, seq, utterance, deliver): deliverable utterances (0) are
        # transcribed before shadow-only ones (1), so logging chatter never
        # delays a command.
        self._utt_queue = queue.PriorityQueue(maxsize=16)
        self._seq = itertools.count()
        self._stop_event = threading.Event()

        self._latest = None  # (text, meta) or None
        self._latest_lock = threading.Lock()
        # Every utterance the segmenter produced, delivered or not, for logging.
        self._shadow = collections.deque(maxlen=200)

        self._stream = None
        self._threads = []
        self._samplerate = None
        self._channels = None

    # --- lifecycle --------------------------------------------------------------------------------------

    def start(self):
        threading.Thread(target=self._startup, daemon=True).start()

    def stop(self):
        self._stop_event.set()
        if self._stream is not None:
            self._stream.stop()
            self._stream.close()
        for t in self._threads:
            t.join(timeout=2)

    def is_ready(self):
        return self.model_ready.is_set()

    def set_ptt(self, pressed):
        """Call from the game loop on talk-key down/up."""
        if self.segmenter is not None:
            self.segmenter.set_ptt(pressed, time.perf_counter())

    def get_utterance(self):
        """Non-blocking. Returns (text, meta) for the most recent phrase, or
        None, and clears it. meta holds perf_counter() timestamps:
        speech_end, closed, transcribed (plus source/ptt_held/...)."""
        with self._latest_lock:
            item, self._latest = self._latest, None
        return item

    def get_text(self):
        item = self.get_utterance()
        return item[0] if item else None

    def get_shadow_events(self):
        """Non-blocking. Returns and clears the list of every utterance
        segmented since the last call (dicts), for the game to log."""
        events = []
        while self._shadow:
            events.append(self._shadow.popleft())
        return events

    # --- internals --------------------------------------------------------------------------------------

    def _startup(self):
        try:
            print(f"[voice] loading '{self.model_name}' on {self.compute_device} ({self.compute_type})...")
            from faster_whisper import WhisperModel
            self.model = WhisperModel(self.model_name, device=self.compute_device,
                                    compute_type=self.compute_type)
            self.segmenter = VadSegmenter()
            # Warm-up: the first CUDA transcription is slow. Do it now on
            # silence so the player's first command isn't the slow one.
            segments, _ = self.model.transcribe(np.zeros(TARGET_SR, dtype=np.float32),
                                                language=self.language, beam_size=1)
            list(segments)   # transcribe() is lazy; consuming it runs the decoder
            self.model_ready.set()
            print("[voice] model ready.")
        except Exception as e:
            self.error = f"Failed to load speech model: {e}"
            return

        if self._stop_event.is_set():
            return # stop() was called while we were still loading the model

        try:
            devinfo = sd.query_devices(self.device, "input")
            self._channels = min(devinfo["max_input_channels"], 2) or 1
            # Ask for 16 kHz directly (PipeWire/Pulse resample properly);
            # fall back to the device's native rate if it refuses.
            try:
                sd.check_input_settings(device=self.device, samplerate=TARGET_SR,
                                        channels=self._channels)
                self._samplerate = TARGET_SR
            except Exception:
                self._samplerate = int(devinfo["default_samplerate"])

            self._stream = sd.InputStream(
                device=self.device,
                samplerate=self._samplerate,
                channels=self._channels,
                callback=self._audio_callback,
                blocksize=int(self._samplerate * BLOCK_S),
                latency="low",
            )
            self._stream.start()
            print(f"[voice] listening on device {devinfo['name']!r} ({self._samplerate}Hz, {self._channels}ch), mode={self.mode}")
        except Exception as e:
            self.error = f"Failed to open audio input device {self.device!r}: {e}"
            return

        segmenter = threading.Thread(target=self._segmenter_loop, daemon=True)
        transcriber = threading.Thread(target=self._transcriber_loop, daemon=True)
        segmenter.start()
        transcriber.start()
        self._threads = [segmenter, transcriber]

    def _audio_callback(self, indata, frames, time_info, status):
        try:
            self._raw_queue.put_nowait((time.perf_counter(), indata.copy()))
        except queue.Full:
            pass # fell behind; drop rather than block the audio driver

    def _segmenter_loop(self):
        while not self._stop_event.is_set():
            try:
                arrived, block = self._raw_queue.get(timeout=0.5)
            except queue.Empty:
                continue
            block = block.reshape(-1, self._channels).mean(axis=1).astype(np.float32)
            block = _resample_to_16k(block, self._samplerate)
            for utt in self.segmenter.feed(block, arrived):
                self._route(utt)

    def _route(self, utt):
        """Decide, per utterance, whether it goes to the game (deliver) and
        whether it is worth transcribing at all."""
        if self.mode == "ptt":
            deliver = utt.source == "ptt"
            # A VAD segment spoken while the key was held is the same speech
            # as the PTT utterance: log its boundaries only. VAD segments with
            # the key up are chatter -> transcribe them as labeled negatives.
            transcribe = deliver or (utt.source == "vad" and not utt.ptt_held)
        else:
            deliver = utt.source == "vad"
            transcribe = deliver
        if not transcribe:
            self._record(utt, deliver=False, text=None)
            return
        item = (0 if deliver else 1, next(self._seq), utt, deliver)
        try:
            self._utt_queue.put_nowait(item)
        except queue.Full:
            self._record(utt, deliver=False, text=None, dropped=True)

    def _transcriber_loop(self):
        self.model_ready.wait()
        while not self._stop_event.is_set():
            if self.error:
                return
            try:
                _, _, utt, deliver = self._utt_queue.get(timeout=0.5)
            except queue.Empty:
                continue

            segments, info = self.model.transcribe(
                utt.audio,
                language=self.language,
                beam_size=self.beam_size,
                vad_filter=False,          # already segmented
                without_timestamps=True,
                condition_on_previous_text=False,
                hotwords=self.hotwords or None,
            )

            texts, rejected = [], []
            for segment in segments:
                text = segment.text.strip()
                if not text:
                    continue
                looks_hallucinated = (
                    segment.no_speech_prob > self.max_no_speech_prob or
                    segment.avg_logprob < self.min_avg_logprob
                )
                if looks_hallucinated:
                    rejected.append(text)
                    continue
                texts.append(text)
            text = " ".join(texts) or None

            meta = self._record(utt, deliver=deliver and text is not None,
                                text=text, rejected=rejected or None)
            if deliver and text:
                with self._latest_lock:
                    self._latest = (text, meta)

    def _record(self, utt, deliver, text, **extra):
        meta = {
            "source": utt.source,
            "t_start": utt.t_start,
            "speech_end": utt.speech_end,
            "closed": utt.t_closed,
            "transcribed": time.perf_counter() if text is not None else None,
            "duration": round(len(utt.audio) / TARGET_SR, 3),
            "ptt_held": utt.ptt_held,
            "truncated": utt.truncated,
            "mode": self.mode,
            **extra,
        }
        self._shadow.append({**meta, "delivered": deliver, "text": text})
        return meta

if __name__ == "__main__":
    # Standalone check: speak and watch what is segmented, delivered and how
    # fast. Open-mic mode only (no key to press outside the game).
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--device", type=int, default=None)
    parser.add_argument("--language", type=str, default="en")
    parser.add_argument("--model", type=str, default="large-v3-turbo")
    parser.add_argument("--compute-device", type=str, default="cuda", choices=["cuda", "cpu"])
    parser.add_argument("--hotwords", type=str, default=None)
    args = parser.parse_args()

    vc = VoiceController(device=args.device, language=args.language,
                         model=args.model, compute_device=args.compute_device,
                         mode="open", hotwords=args.hotwords)

    vc.start()
    print("Loading model...")
    try:
        while True:
            if vc.error:
                print(vc.error)
                break
            for e in vc.get_shadow_events():
                lat = (f"{e['transcribed'] - e['speech_end']:.2f}s"
                       if e["transcribed"] is not None else "-")
                print(f"[{e['source']}] {e['duration']:.2f}s audio, speech_end->text {lat}, "
                      f"delivered={e['delivered']}: {e['text']!r}"
                      f"  rejected={e.get('rejected')!r}")
            vc.get_utterance()   # keep the delivery slot drained
            time.sleep(0.05)
    except KeyboardInterrupt:
        pass
    finally:
        vc.stop()
