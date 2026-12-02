"""
event_log.py

Timestamped JSONL event logger for VoicePacman sessions. One file per
session under logs/. Every record has:
  t     -- time.perf_counter(): monotonic, and the same clock voice_control.py
           uses for its timestamps, so latencies are plain subtractions
  wall  -- wall-clock time, only for humans skimming the file
  event -- event name
plus any keyword fields passed to log().

Deliberately dumb: no game knowledge, no analysis. GameController decides
what to log; analyze_log.py decides what it means.
"""

import json
import os
import threading
import time
from datetime import datetime


class EventLog:
    def __init__(self, log_dir="logs", session_name=None):
        os.makedirs(log_dir, exist_ok=True)
        name = session_name or datetime.now().strftime("session_%Y%m%d_%H%M%S")
        self.path = os.path.join(log_dir, name + ".jsonl")
        # line-buffered: every record hits disk immediately, so a crash or
        # Ctrl+C never loses the events leading up to it
        self._file = open(self.path, "a", encoding="utf-8", buffering=1)
        self._lock = threading.Lock()  # cheap insurance if a thread ever logs
        print(f"[log] writing events to {self.path}")

    def log(self, event, t=None, **fields):
        record = {
            "t": time.perf_counter() if t is None else t,
            "wall": datetime.now().isoformat(timespec="milliseconds"),
            "event": event,
            **fields,
        }
        line = json.dumps(record, ensure_ascii=False, default=str)
        with self._lock:
            if not self._file.closed:
                self._file.write(line + "\n")

    def close(self):
        with self._lock:
            if not self._file.closed:
                self._file.close()
