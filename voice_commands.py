"""
voice_commands.py

Maps recognized speech text (from VoiceController) to command *intents*.
Deliberately separate from voice_control.py, which only produces text, and
from pacman.py, which decides what an intent means for movement given
Pac-Man's heading and the maze.

The parser reports what was SAID, not what it means:
  - "left"/"right" on their own come out with frame="bare". Whether that is
    relative to Pac-Man's heading or to the screen is a game setting,
    resolved in pacman.py (Stage 2b), not here.
  - "up"/"down" and compass words are absolute; "back"/"straight" relative.

Matching rules:
  - Text is split into clauses at punctuation, so "Right, back." is two
    commands while "be right back" is one (ignored) phrase.
  - Inside a clause, the longest known phrase wins: "speed up" is FASTER,
    not UP; "all right" is IGNORE, not RIGHT.
  - Accents and apostrophes are stripped on both sides, so "atrás"/"atras"
    and "that's"/"thats" match alike.
"""

import re
import unicodedata
from dataclasses import dataclass

from constants import UP, DOWN, LEFT, RIGHT

# Intent kinds
TURN = "turn"          # direction + frame
BACK = "back"          # reverse now
STRAIGHT = "straight"  # keep going straight at the next junction
CANCEL = "cancel"      # drop the queued command ("no", "never mind")
FLIP = "flip"          # mirror the queued turn ("other way")
FASTER = "faster"
SLOWER = "slower"
PAUSE = "pause"
IGNORE = "ignore"      # contains a command word but is not a command


@dataclass(frozen=True)
class Intent:
    kind: str
    direction: int = None   # UP/DOWN/LEFT/RIGHT for TURN, else None
    frame: str = None       # "bare" | "absolute" | "relative" | None
    words: str = ""         # the phrase that matched, for logging


_BARE_L, _BARE_R = (TURN, LEFT, "bare"), (TURN, RIGHT, "bare")
_ABS = {d: (TURN, d, "absolute") for d in (UP, DOWN, LEFT, RIGHT)}
_REL = lambda kind: (kind, None, "relative")
_ONLY = lambda kind: (kind, None, None)

# phrase -> (kind, direction, frame). Write phrases lowercase, without
# accents or apostrophes (they are normalized away from the input too).
VOCAB = {
    "en": {
        "left": _BARE_L, "right": _BARE_R,
        "up": _ABS[UP], "down": _ABS[DOWN],
        "north": _ABS[UP], "south": _ABS[DOWN], "east": _ABS[RIGHT], "west": _ABS[LEFT],
        "back": _REL(BACK), "go back": _REL(BACK), "turn back": _REL(BACK),
        "turn around": _REL(BACK), "back up": _REL(BACK),
        "straight": _REL(STRAIGHT), "go straight": _REL(STRAIGHT),
        "keep going": _REL(STRAIGHT), "forward": _REL(STRAIGHT),
        "no": _ONLY(CANCEL), "cancel": _ONLY(CANCEL),
        "never mind": _ONLY(CANCEL), "forget it": _ONLY(CANCEL),
        "other way": _ONLY(FLIP), "the other way": _ONLY(FLIP),
        "faster": _ONLY(FASTER), "speed up": _ONLY(FASTER),
        "slower": _ONLY(SLOWER), "slow down": _ONLY(SLOWER),
        "pause": _ONLY(PAUSE),
        # everyday phrases that would otherwise trigger a command
        "all right": _ONLY(IGNORE), "thats right": _ONLY(IGNORE),
        "right now": _ONLY(IGNORE), "right back": _ONLY(IGNORE),
        "whats up": _ONLY(IGNORE), "no problem": _ONLY(IGNORE),
        "no idea": _ONLY(IGNORE),
    },
    "es": {
        "izquierda": _BARE_L, "derecha": _BARE_R,
        "arriba": _ABS[UP], "abajo": _ABS[DOWN],
        # "este" alone is the everyday word "this", so compass words only
        # count with a preposition; the others follow suit for consistency.
        "al norte": _ABS[UP], "al sur": _ABS[DOWN],
        "al este": _ABS[RIGHT], "al oeste": _ABS[LEFT],
        "hacia el norte": _ABS[UP], "hacia el sur": _ABS[DOWN],
        "hacia el este": _ABS[RIGHT], "hacia el oeste": _ABS[LEFT],
        "atras": _REL(BACK), "para atras": _REL(BACK), "regresa": _REL(BACK),
        "da la vuelta": _REL(BACK), "media vuelta": _REL(BACK), "reversa": _REL(BACK),
        # "derecho" (straight) is left out on purpose: one vowel away from
        # "derecha", so a misrecognition would turn instead of going straight.
        "recto": _REL(STRAIGHT), "sigue recto": _REL(STRAIGHT),
        "todo recto": _REL(STRAIGHT), "adelante": _REL(STRAIGHT),
        "no": _ONLY(CANCEL), "cancela": _ONLY(CANCEL), "cancelar": _ONLY(CANCEL),
        "olvidalo": _ONLY(CANCEL),
        "al otro lado": _ONLY(FLIP), "el otro lado": _ONLY(FLIP), "al reves": _ONLY(FLIP),
        "mas rapido": _ONLY(FASTER), "rapido": _ONLY(FASTER), "acelera": _ONLY(FASTER),
        "mas lento": _ONLY(SLOWER), "lento": _ONLY(SLOWER), "despacio": _ONLY(SLOWER),
        "pausa": _ONLY(PAUSE),
        "no se": _ONLY(IGNORE), "creo que no": _ONLY(IGNORE), "no pasa nada": _ONLY(IGNORE),
    },
}

# Words to bias Whisper toward. Kept to the core movement words: every
# extra hotword also nudges ordinary chatter toward command words.
HOTWORDS = {
    "en": "up down left right back straight faster slower",
    "es": "arriba abajo izquierda derecha atrás recto rápido lento",
}

_CLAUSE_SPLIT = re.compile(r"[,.;:!?¡¿…]+")
_NON_WORD = re.compile(r"[^\w\s]")


def _normalize(text):
    text = unicodedata.normalize("NFKD", text.lower())
    text = "".join(c for c in text if not unicodedata.combining(c))
    return text.replace("'", "").replace("’", "")


def _vocab(language):
    vocab = VOCAB.get(language, {})
    max_len = max((len(p.split()) for p in vocab), default=0)
    return vocab, max_len


def parse_intents(text, language):
    """All intents in `text`, in the order they were said. IGNORE phrases
    are consumed (so their words can't trigger anything) but not returned."""
    if not text:
        return []
    vocab, max_len = _vocab(language)
    intents = []
    for clause in _CLAUSE_SPLIT.split(_normalize(text)):
        tokens = _NON_WORD.sub(" ", clause).split()
        i = 0
        while i < len(tokens):
            for n in range(min(max_len, len(tokens) - i), 0, -1):
                phrase = " ".join(tokens[i:i + n])
                if phrase in vocab:
                    kind, direction, frame = vocab[phrase]
                    if kind != IGNORE:
                        intents.append(Intent(kind, direction, frame, phrase))
                    i += n
                    break
            else:
                i += 1
    return intents


def parse_direction(text, language):
    """Stage 1 compatibility, used by run.py until Stage 2b: direction of
    the first TURN intent, treating bare left/right as screen directions
    (exactly the old behaviour). Other intents are ignored for now."""
    for intent in parse_intents(text, language):
        if intent.kind == TURN:
            return intent.direction
    return None


def hotwords(language):
    """Words to pass as Whisper hotwords for `language` (or None)."""
    return HOTWORDS.get(language)


if __name__ == "__main__":
    I = Intent
    tests = [
        # --- old behaviour still holds (parse_direction) ---
        ("Left.", "en", [I(TURN, LEFT, "bare", "left")]),
        ("Turn right!", "en", [I(TURN, RIGHT, "bare", "right")]),
        ("up up up", "en", [I(TURN, UP, "absolute", "up")] * 3),
        ("", "en", []),
        ("Okay, go left", "en", [I(TURN, LEFT, "bare", "left")]),
        ("Arriba!", "es", [I(TURN, UP, "absolute", "arriba")]),
        ("Ve a la izquierda", "es", [I(TURN, LEFT, "bare", "izquierda")]),
        ("¡Arriba!", "es", [I(TURN, UP, "absolute", "arriba")]),
        ("a abajo", "es", [I(TURN, DOWN, "absolute", "abajo")]),
        ("Hola, hola, hola.", "es", []),
        # --- new intents ---
        ("Go north", "en", [I(TURN, UP, "absolute", "north")]),
        ("turn around", "en", [I(BACK, None, "relative", "turn around")]),
        ("Keep going straight", "en", [I(STRAIGHT, None, "relative", "keep going"),
                                       I(STRAIGHT, None, "relative", "straight")]),
        ("No, left.", "en", [I(CANCEL, words="no"), I(TURN, LEFT, "bare", "left")]),
        ("The other way!", "en", [I(FLIP, words="the other way")]),
        ("speed up", "en", [I(FASTER, words="speed up")]),
        ("slow down", "en", [I(SLOWER, words="slow down")]),
        ("Da la vuelta", "es", [I(BACK, None, "relative", "da la vuelta")]),
        ("Atrás", "es", [I(BACK, None, "relative", "atras")]),
        ("al este", "es", [I(TURN, RIGHT, "absolute", "al este")]),
        ("más rápido", "es", [I(FASTER, words="mas rapido")]),
        ("Pausa", "es", [I(PAUSE, words="pausa")]),
        # --- multi-command and clause boundaries ---
        ("Left, up, right.", "en", [I(TURN, LEFT, "bare", "left"), I(TURN, UP, "absolute", "up"),
                                    I(TURN, RIGHT, "bare", "right")]),
        ("Right, back.", "en", [I(TURN, RIGHT, "bare", "right"), I(BACK, None, "relative", "back")]),
        # --- chatter that must NOT command ---
        ("That's right.", "en", []),
        ("All right, sure.", "en", []),
        ("I'll be right back", "en", []),
        ("What's up?", "en", []),
        ("Este juego está bien", "es", []),
        ("No sé", "es", []),
        ("Sigue derecho", "es", []),
        ("Yes, exactly.", "en", []),
        ("you", "en", []),
    ]
    failures = 0
    for text, lang, expected in tests:
        result = parse_intents(text, lang)
        ok = result == expected
        failures += not ok
        shown = [(r.kind, r.direction, r.frame) for r in result]
        print(f"[{'OK' if ok else 'FAIL'}] {text!r:<26} ({lang}) -> {shown}")
        if not ok:
            print(f"        expected {[(e.kind, e.direction, e.frame) for e in expected]}")
    # parse_direction keeps the old contract
    assert parse_direction("Turn right!", "en") == RIGHT
    assert parse_direction("speed up", "en") is None      # used to be UP
    assert parse_direction("That's right", "en") is None  # used to be RIGHT
    print(f"\n{len(tests) - failures}/{len(tests)} passed")
