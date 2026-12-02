"""
vad_segmenter.py

Turns a continuous 16 kHz mono stream into utterances, one 32 ms frame at
a time. Pure logic: no threads, no sounddevice, no Whisper -- so it can be
tested offline on a recording (see __main__).

Two kinds of utterance come out of feed():

  source="vad"  boundaries from Silero VAD: speech onset (minus pre-roll)
                until speech stops for `hangover_s`.
  source="ptt"  boundaries from the push-to-talk key: press minus pre-roll
                until release plus post-roll.

VAD always runs, whatever the input mode ("shadow mode"). Each VAD
utterance records whether the talk key was down at any point during it.
That is what labels PTT sessions for later: held -> intended command,
not held -> chatter. Which utterances actually reach the game is decided
one level up, in VoiceController -- this class only cuts audio.

Timing: every frame gets a time.perf_counter() timestamp derived from the
arrival time of the audio block it came from, so all times here are on the
same clock as event_log.py and the game loop.
"""

import collections
from dataclasses import dataclass

import numpy as np

SR = 16000
FRAME = 512            # Silero v6 frame size at 16 kHz
FRAME_S = FRAME / SR   # 32 ms


@dataclass
class Utterance:
    source: str          # "vad" or "ptt"
    audio: np.ndarray    # float32 mono, 16 kHz
    t_start: float       # time of the first sample (includes pre-roll)
    speech_end: float    # vad: end of the last speech frame; ptt: key release
    t_closed: float      # time of the frame that closed the utterance
    ptt_held: bool       # was the talk key down at any point during it
    truncated: bool = False   # cut at max duration rather than ended naturally


class VadSegmenter:
    def __init__(self, vad_model=None,
                 onset=0.5, offset=0.35,
                 min_speech_s=0.1, hangover_s=0.25,
                 preroll_s=0.3, postroll_s=0.2,
                 max_vad_s=6.0, max_ptt_s=10.0,
                 context_frames=16):
        if vad_model is None:
            from faster_whisper.vad import get_vad_model
            vad_model = get_vad_model()
        self.vad = vad_model

        # Hysteresis: a frame must reach `onset` to start speech, but only
        # needs to stay above `offset` to continue it. Avoids flickering.
        self.onset = onset
        self.offset = offset
        self.min_speech_frames = max(1, round(min_speech_s / FRAME_S))
        self.hangover_frames = max(1, round(hangover_s / FRAME_S))
        self.preroll_frames = max(1, round(preroll_s / FRAME_S))
        self.postroll_s = postroll_s
        self.max_vad_frames = round(max_vad_s / FRAME_S)
        self.max_ptt_frames = round(max_ptt_s / FRAME_S)

        # Silero v6 carries state across the frames of one call, so each
        # decision is made on the last ~0.5 s of audio, not a lone frame.
        self._context = collections.deque(maxlen=context_frames)
        # Recent (t_end, frame) pairs for pre-roll.
        self._history = collections.deque(maxlen=self.preroll_frames)

        # Samples not yet cut into whole frames, and the time of the first one.
        self._pending = np.zeros(0, dtype=np.float32)
        self._pending_t0 = None

        # Key events from the game thread: (t, pressed). deque append/popleft
        # are atomic in CPython, so set_ptt() is safe to call from any thread.
        self._key_events = collections.deque()
        self._key_down = False

        self._reset_vad()
        self._reset_ptt()

        self.last_prob = 0.0   # handy for a debug meter

    # --- public -------------------------------------------------------------

    def set_ptt(self, pressed, t):
        """Record a talk-key press/release at perf_counter time t."""
        self._key_events.append((t, bool(pressed)))

    def feed(self, samples, t_last):
        """Add 16 kHz mono samples whose last sample arrived at t_last.
        Returns a list of Utterances that closed during these samples."""
        samples = np.asarray(samples, dtype=np.float32).reshape(-1)
        if len(samples) == 0:
            return []
        if len(self._pending) == 0:
            self._pending_t0 = t_last - len(samples) / SR
        self._pending = np.concatenate([self._pending, samples])

        out = []
        n_frames = len(self._pending) // FRAME
        for k in range(n_frames):
            frame = self._pending[k * FRAME:(k + 1) * FRAME]
            t_end = self._pending_t0 + (k + 1) * FRAME_S
            out.extend(self._process_frame(frame, t_end))
        consumed = n_frames * FRAME
        self._pending = self._pending[consumed:]
        self._pending_t0 += consumed / SR
        return out

    # --- per-frame logic ---------------------------------------------------

    def _process_frame(self, frame, t_end):
        out = []

        # 1. Apply key events that happened up to the end of this frame.
        while self._key_events and self._key_events[0][0] <= t_end:
            t, pressed = self._key_events.popleft()
            self._on_key(pressed, t)

        # 2. Speech probability for this frame.
        self._context.append(frame)
        prob = float(np.asarray(self.vad(np.concatenate(self._context))).reshape(-1)[-1])
        self.last_prob = prob

        # 3. VAD utterances (always on).
        out.extend(self._step_vad(frame, t_end, prob))

        # 4. PTT utterances.
        out.extend(self._step_ptt(frame, t_end))

        self._history.append((t_end, frame))
        return out

    def _step_vad(self, frame, t_end, prob):
        if not self._vad_active:
            self._speech_run = self._speech_run + 1 if prob >= self.onset else 0
            if self._speech_run < self.min_speech_frames:
                return []
            # Onset confirmed. The speech frames so far are already in the
            # history, which also supplies the pre-roll.
            self._vad_active = True
            self._vad_frames = [f for _, f in self._history] + [frame]
            first_t = self._history[0][0] if self._history else t_end
            self._vad_t_start = first_t - FRAME_S
            self._vad_held = self._key_down
            self._last_speech_t = t_end
            self._silence_run = 0
            return []

        self._vad_frames.append(frame)
        self._vad_held = self._vad_held or self._key_down
        if prob >= self.offset:
            self._silence_run = 0
            self._last_speech_t = t_end
        else:
            self._silence_run += 1

        ended = self._silence_run >= self.hangover_frames
        too_long = len(self._vad_frames) >= self.max_vad_frames
        if not (ended or too_long):
            return []
        utt = Utterance(
            source="vad",
            audio=np.concatenate(self._vad_frames),
            t_start=self._vad_t_start,
            speech_end=self._last_speech_t,
            t_closed=t_end,
            ptt_held=self._vad_held,
            truncated=too_long and not ended,
        )
        self._reset_vad()
        return [utt]

    def _on_key(self, pressed, t):
        self._key_down = pressed
        if pressed:
            self._vad_held = self._vad_held or self._vad_active
            if self._ptt_active:
                self._ptt_release_t = None      # re-pressed during post-roll
                return
            self._ptt_active = True
            self._ptt_release_t = None
            # Pre-roll: frames from just before the press.
            keep = [(te, f) for te, f in self._history if te > t - self.preroll_frames * FRAME_S]
            self._ptt_frames = [f for _, f in keep]
            self._ptt_t_start = (keep[0][0] - FRAME_S) if keep else t
        elif self._ptt_active:
            self._ptt_release_t = t

    def _step_ptt(self, frame, t_end):
        if not self._ptt_active:
            return []
        self._ptt_frames.append(frame)
        released = (self._ptt_release_t is not None and
                    t_end >= self._ptt_release_t + self.postroll_s)
        too_long = len(self._ptt_frames) >= self.max_ptt_frames
        if not (released or too_long):
            return []
        utt = Utterance(
            source="ptt",
            audio=np.concatenate(self._ptt_frames),
            t_start=self._ptt_t_start,
            speech_end=self._ptt_release_t if self._ptt_release_t is not None else t_end,
            t_closed=t_end,
            ptt_held=True,
            truncated=too_long and not released,
        )
        still_down = self._key_down and not released
        self._reset_ptt()
        if still_down:                      # held past the cap: keep recording
            self._ptt_active = True
            self._ptt_t_start = t_end
        return [utt]

    def _reset_vad(self):
        self._vad_active = False
        self._vad_frames = []
        self._vad_t_start = None
        self._vad_held = False
        self._speech_run = 0
        self._silence_run = 0
        self._last_speech_t = None

    def _reset_ptt(self):
        self._ptt_active = False
        self._ptt_frames = []
        self._ptt_t_start = None
        self._ptt_release_t = None


if __name__ == "__main__":
    # Offline check: stream a recording through the segmenter in ~32 ms
    # blocks, exactly like the live audio callback would, and print what
    # comes out. Optionally simulate a key press with --ptt START END.
    import argparse
    import wave

    parser = argparse.ArgumentParser()
    parser.add_argument("wav")
    parser.add_argument("--ptt", nargs=2, type=float, metavar=("PRESS_S", "RELEASE_S"))
    args = parser.parse_args()

    with wave.open(args.wav) as w:
        sr, ch = w.getframerate(), w.getnchannels()
        raw = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16)
    audio = raw.reshape(-1, ch).mean(axis=1).astype(np.float32) / 32768.0
    if sr != SR:
        n = int(len(audio) * SR / sr)
        audio = np.interp(np.linspace(0, len(audio), n, endpoint=False),
                          np.arange(len(audio)), audio).astype(np.float32)

    seg = VadSegmenter()
    if args.ptt:
        seg.set_ptt(True, args.ptt[0])
        seg.set_ptt(False, args.ptt[1])

    block = 512
    for i in range(0, len(audio), block):
        chunk = audio[i:i + block]
        t_last = (i + len(chunk)) / SR       # "clock" = seconds into the file
        for u in seg.feed(chunk, t_last):
            print(f"{u.source:>3}  {u.t_start:5.2f}s -> speech_end {u.speech_end:5.2f}s "
                  f"(closed {u.t_closed:5.2f}s, {len(u.audio)/SR:4.2f}s audio, "
                  f"held={u.ptt_held}, truncated={u.truncated})")
    # Pad with silence so a trailing utterance gets closed.
    for u in seg.feed(np.zeros(SR, dtype=np.float32), len(audio) / SR + 1.0):
        print(f"{u.source:>3}  {u.t_start:5.2f}s -> speech_end {u.speech_end:5.2f}s "
              f"(closed {u.t_closed:5.2f}s, flushed by padding)")
