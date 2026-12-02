"""
analyze_log.py

Latency summary for one VoicePacman session log.

    python analyze_log.py logs/session_YYYYMMDD_HHMMSS.jsonl

Three numbers per recognized phrase, all measured from speech_end
(when the player stopped saying the word):

  recognition  speech_end -> text ready      (endpoint wait + Whisper)
  to_game      speech_end -> command applied  (the system part of L)
  to_turn      speech_end -> turn executed or reversed   (includes waiting for a junction,
                                                          so it depends on maze geometry
                                                          and is NOT part of L)
"""

import json
import statistics
import sys

DIRNAMES = {0: "STOP", 1: "UP", -1: "DOWN", 2: "LEFT", -2: "RIGHT"}


def summarize(name, values):
    if not values:
        print(f"  {name:<12} no data")
        return
    v = sorted(values)
    p90 = v[min(len(v) - 1, int(0.9 * len(v)))]
    print(f"  {name:<12} n={len(v):<4} median={statistics.median(v):6.3f}s  "
          f"mean={statistics.mean(v):6.3f}s  p90={p90:6.3f}s")

def is_cmd(c):
    return bool(c.get("intents")) or c.get("direction") is not None


def main(path):
    with open(path, encoding="utf-8") as f:
        events = [json.loads(line) for line in f if line.strip()]
    events.sort(key=lambda e: e["t"])

    commands = [e for e in events
                if e["event"] == "voice_command" and e.get("speech_end") is not None]
    parsed = [c for c in commands if is_cmd(c)]
    discarded = [e for e in events if e["event"] == "voice_discarded"]

    recognition = [c["transcribed"] - c["speech_end"] for c in commands]
    to_game = [c["t"] - c["speech_end"] for c in commands]

    to_turn = [e["t"] - e["speech_end"] for e in events
               if e["event"] in ("cmd_turn_executed", "cmd_reversed")
               and e.get("speech_end") is not None]

    print(f"Session: {path}")
    print(f"  phrases recognized: {len(commands)}   parsed to a command: {len(parsed)}   "
          f"discarded while paused: {len(discarded)}")
    summarize("recognition", recognition)
    summarize("to_game", to_game)
    summarize("to_turn", to_turn)

    from collections import Counter
    life = Counter(e["event"][4:] for e in events if e["event"].startswith("cmd_"))
    if life:
        print("  commands: " + ", ".join(f"{k}={v}" for k, v in sorted(life.items())))
        rer = sum(1 for e in events if e["event"] == "cmd_turn_executed" and e.get("reresolved"))
        print(f"  relative turns re-resolved after a heading change: {rer}")

    unparsed = [c for c in commands if not is_cmd(c)]
    if unparsed:
        print(f"  non-command phrases: {len(unparsed)} (text withheld if LOG_CHATTER_TEXT was off)")
        for c in unparsed[:15]:
            if c.get("text"):
                print(f"    {c['text']!r}")

    by_mode = {}
    for c in commands:
        by_mode.setdefault(c.get("mode", "?"), []).append(c["t"] - c["speech_end"])
    if len(by_mode) > 1:
        print("  to_game by input mode:")
        for mode, values in sorted(by_mode.items()):
            summarize(mode, values)


if __name__ == "__main__":
    if len(sys.argv) != 2:
        print(__doc__)
        sys.exit(1)
    main(sys.argv[1])
