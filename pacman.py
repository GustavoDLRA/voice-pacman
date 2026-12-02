import time

import pygame
from pygame.locals import *
from vector import Vector2
from constants import *
from entity import Entity
from sprites import PacmanSprites
from voice_commands import TURN, BACK, STRAIGHT, CANCEL, FLIP, FASTER, SLOWER

DIRECTIONS = (UP, DOWN, LEFT, RIGHT)
LEFT_OF = {UP: LEFT, LEFT: DOWN, DOWN: RIGHT, RIGHT: UP}    # 90 degrees counter-clockwise
RIGHT_OF = {UP: RIGHT, RIGHT: DOWN, DOWN: LEFT, LEFT: UP}   # 90 degrees clockwise
DIRNAMES = {UP: "up", DOWN: "down", LEFT: "left", RIGHT: "right", STOP: "stop"}

QUEUE_MAX = 3          # voice commands waiting at once; oldest dropped beyond this
QUEUE_TTL = 8.0        # seconds before an unexecuted command expires
SPEED_STEPS = (0.5, 0.75, 1.0, 1.25, 1.5)
BASE_SPEED = 100
UNDO_WINDOW = 2.0      # seconds after a voice turn during which "other way" redoes it


class Pacman(Entity):
    """Arrow keys steer directly, exactly as before. Voice commands go
    through a queue of *intentions* that are resolved at junctions:

      - A junction is a node with 2+ exits other than going back. Only
        junctions consume queued commands; at a bend (1 exit) Pac-Man
        follows the corridor without touching the queue.
      - Relative turns ("left" in PAC-MAN frame) are resolved against the
        heading Pac-Man has *at the junction*, not when it was spoken.
      - A queued turn that isn't possible at this junction waits for the
        next one where it is ("next left"), unless Pac-Man would have to
        stop here -- then it is dropped as infeasible rather than sticking.
      - While stopped, the next command is tried immediately; if it can't
        be done from here it is dropped (no more stuck-forever commands).

    Everything that happens to a command is reported in self.events for
    GameController to log; this class knows nothing about logging.
    """

    def __init__(self, node):
        Entity.__init__(self, node)
        self.name = PACMAN
        self.color = YELLOW
        self.direction = LEFT
        self.setBetweenNodes(LEFT)
        self.alive = True
        self.sprites = PacmanSprites(self)
        self.lrFrame = "screen"   # bare left/right: "screen" (absolute) or "pacman" (relative)
        self.facing = LEFT        # last non-STOP direction: the heading while stopped
        self.queue = []
        self.lastTurn = None      # most recent voice turn at a junction, for "other way"
        self.speedIndex = SPEED_STEPS.index(1.0)
        self.inputSource = None   # "key" / "voice" / "bend" / None
        self.turnEvent = None     # (old, new, source); read and cleared by GameController
        self.events = []          # command lifecycle events; drained by GameController

    # --- input --------------------------------------------------------------

    def getValidKey(self):
        keyp_pressed = pygame.key.get_pressed()
        for key, direction in ((K_UP, UP), (K_DOWN, DOWN), (K_LEFT, LEFT), (K_RIGHT, RIGHT)):
            if keyp_pressed[key]:
                return direction
        return STOP

    def handleIntents(self, intents, meta=None):
        """Apply parsed voice intents (voice_commands.Intent) in the order
        they were said. meta: timing info of the utterance (speech_end...)."""
        meta = meta or {}
        for intent in intents:
            if intent.kind == TURN:
                self._queueTurn(intent, meta)
            elif intent.kind == STRAIGHT:
                for item in self.queue:
                    self._emit("replaced", item)
                self.queue = []
                self._enqueue(self._newItem(STRAIGHT, "relative", intent, meta))
            elif intent.kind == BACK:
                self._back(intent, meta)
            elif intent.kind == CANCEL:
                if self.queue:
                    self._emit("cancelled", self.queue.pop())
                else:
                    self._emit("nothing_to_cancel", None, words=intent.words)
            elif intent.kind == FLIP:
                self._flip(intent, meta)
            elif intent.kind in (FASTER, SLOWER):
                step = 1 if intent.kind == FASTER else -1
                self.speedIndex = max(0, min(len(SPEED_STEPS) - 1, self.speedIndex + step))
                self.setSpeed(BASE_SPEED * SPEED_STEPS[self.speedIndex])
                self._emit("speed", None, words=intent.words, factor=SPEED_STEPS[self.speedIndex])

    # --- queue helpers ------------------------------------------------------

    def _heading(self):
        return self.direction if self.direction != STOP else self.facing

    def _newItem(self, kind, frame, intent, meta):
        return {"kind": kind, "frame": frame, "words": intent.words,
                "speech_end": meta.get("speech_end"), "t_queued": time.perf_counter(),
                "heading_queued": self._heading(), "direction": None, "rel": None}

    def _queueTurn(self, intent, meta):
        frame = intent.frame
        if frame == "bare":
            frame = "relative" if self.lrFrame == "pacman" else "absolute"
        item = self._newItem(TURN, frame, intent, meta)
        if frame == "relative":
            item["rel"] = intent.direction            # LEFT or RIGHT, of Pac-Man
        else:
            item["direction"] = intent.direction
            # Absolute reverse turns back right away, like the arrow keys do.
            if self.direction != STOP and intent.direction == -self.direction:
                self._back(intent, meta)
                return
        self._enqueue(item)

    def _enqueue(self, item):
        if len(self.queue) >= QUEUE_MAX:
            self._emit("dropped", self.queue.pop(0), reason="queue_full")
        self.queue.append(item)
        self._emit("queued", item, queue_len=len(self.queue))

    def _resolve(self, item, heading):
        """Absolute direction an item means for the given heading."""
        if item["kind"] == STRAIGHT:
            return heading
        if item["frame"] == "relative":
            return LEFT_OF[heading] if item["rel"] == LEFT else RIGHT_OF[heading]
        return item["direction"]

    def _back(self, intent, meta):
        for item in self.queue:
            self._emit("replaced", item)
        self.queue = []
        old = self.direction
        if self.direction != STOP:
            self.reverseDirection()
        elif self.validDirection(-self.facing):
            self.target = self.node.neighbors[-self.facing]
            self.direction = -self.facing
        else:
            self._emit("infeasible", None, words=intent.words, reason="no_way_back")
            return
        self.facing = self.direction
        self.turnEvent = (old, self.direction, "voice")
        self._emit("reversed", None, words=intent.words, speech_end=meta.get("speech_end"),
                   resolved=DIRNAMES[self.direction])

    def _flip(self, intent, meta):
        turns = [item for item in self.queue if item["kind"] == TURN]
        if not turns:
            if self._recentTurn():
                self._redoTurn(intent, meta)
            else:
                self._emit("nothing_to_flip", None, words=intent.words)
            return
        item = turns[-1]
        if item["frame"] == "relative":
            item["rel"] = -item["rel"]       # LEFT <-> RIGHT
        else:
            item["direction"] = -item["direction"]   # LEFT<->RIGHT, UP<->DOWN
        self._emit("flipped", item)

    def _expire(self):
        now = time.perf_counter()
        for item in [i for i in self.queue if now - i["t_queued"] > QUEUE_TTL]:
            self.queue.remove(item)
            self._emit("expired", item)

    def _emit(self, name, item, **fields):
        event = {"event": name, "t": time.perf_counter()}
        if item is not None:
            event.update(kind=item["kind"], frame=item["frame"], words=item["words"],
                         speech_end=item["speech_end"], t_queued=item["t_queued"],
                         heading_queued=DIRNAMES[item["heading_queued"]])
            if item["rel"] is not None:
                event["rel"] = DIRNAMES[item["rel"]]
            if item["direction"] is not None:
                event["direction"] = DIRNAMES[item["direction"]]
        event.update(fields)
        self.events.append(event)

    # --- movement -----------------------------------------------------------

    def update(self, dt):
        self.sprites.update(dt)
        if not self.alive:
            return                      # death animation only; no movement
        self._expire()
        self.position += self.directions[self.direction] * self.speed * dt
        key = self.getValidKey()
        oldDirection = self.direction
        self.inputSource = None

        if self.overshotTarget():
            self.node = self.target
            if self.node.neighbors[PORTAL] is not None:
                self.node = self.node.neighbors[PORTAL]
            if key != STOP:
                # Arrow keys: unchanged behaviour (turn if possible, else keep going).
                self.target = self.getNewTarget(key)
                if self.target is not self.node:
                    self.direction = key
                    self.inputSource = "key"
                else:
                    self.target = self.getNewTarget(self.direction)
            else:
                self._chooseAtNode()
            if self.target is self.node:
                self.direction = STOP
            self.setPosition()
        elif key != STOP and self.oppositeDirection(key):
            self.reverseDirection()
            self.inputSource = "key"

        if self.direction != STOP:
            self.facing = self.direction
        if self.direction != oldDirection:
            self.turnEvent = (oldDirection, self.direction, self.inputSource)

    def _chooseAtNode(self):
        """Pick the next target at the node we just reached (no key held)."""
        stopped = self.direction == STOP
        heading = self._heading()
        # While moving, going back is not an "exit" (that's what BACK is for);
        # while stopped every open direction is.
        exits = [d for d in DIRECTIONS
                 if self.validDirection(d) and (stopped or d != -heading)]

        if self.queue and (stopped or len(exits) >= 2):
            item = self.queue[0]
            d = self._resolve(item, heading)
            if d in exits:
                self.queue.pop(0)
                self._take(d, "voice")
                self.lastTurn = {"node": self.node, "resolved": d, "t": time.perf_counter(),
                                 "alternatives": [e for e in exits if e != d]}
                self._emit("turn_executed", item, resolved=DIRNAMES[d],
                           heading_now=DIRNAMES[heading],
                           reresolved=(item["frame"] == "relative" and heading != item["heading_queued"]))
                return
            # Not possible here. Keep it for the next junction -- unless we
            # are about to stop (stopped, straight impossible, or a T-junction
            # with no way straight on), where waiting would mean sticking.
            if stopped or item["kind"] == STRAIGHT or heading not in exits:
                self.queue.pop(0)
                self._emit("infeasible", item, at=DIRNAMES[d],
                           exits=[DIRNAMES[e] for e in exits])

        if stopped:
            self.target = self.node                  # wait for a command
        elif heading in exits:
            self._take(heading, None)                # keep going straight
        elif len(exits) == 1:
            self._take(exits[0], "bend")             # follow the corridor
            # An absolute command for exactly this bend is now satisfied --
            # consume it, or it would fire again at the next junction.
            # (Relative ones are kept: "next left" means the next junction.)
            if self.queue and self.queue[0]["frame"] == "absolute" \
                    and self.queue[0]["direction"] == exits[0]:
                item = self.queue.pop(0)
                self.inputSource = "voice"
                self._emit("turn_executed", item, resolved=DIRNAMES[exits[0]],
                           heading_now=DIRNAMES[heading], reresolved=False, at_bend=True)
        else:
            self.target = self.node                  # T-junction or dead end: stop (Stage 5 will ask)

    def _take(self, d, source):
        self.target = self.node.neighbors[d]
        if d != self.direction:
            self.inputSource = source
        self.direction = d

    def _recentTurn(self):
        """True while Pac-Man is still on the corridor leaving his last voice
        turn, shortly after it: 'other way' then still refers to that turn."""
        lt = self.lastTurn
        return (lt is not None and self.node is lt["node"]
                and self.direction == lt["resolved"]
                and time.perf_counter() - lt["t"] <= UNDO_WINDOW)

    def _redoTurn(self, intent, meta):
        """'Other way' just after a turn: go back to that junction and take
        the other exit -- the mirrored one if the junction has it, else the
        only remaining one. If that's ambiguous, do nothing rather than guess."""
        lt = self.lastTurn
        mirror = -lt["resolved"]
        alts = lt["alternatives"]
        choice = mirror if mirror in alts else (alts[0] if len(alts) == 1 else None)
        if choice is None:
            self._emit("nothing_to_flip", None, words=intent.words, reason="ambiguous",
                       alternatives=[DIRNAMES[a] for a in alts])
            return
        self.lastTurn = None
        self._back(intent, meta)
        item = self._newItem(TURN, "absolute", intent, meta)
        item["direction"] = choice
        self._enqueue(item)
        self._emit("flipped", item, after_turn=True)

    # --- collisions, lifecycle ---------------------------------------------

    def eatPellets(self, pelletList):
        for pellet in pelletList:
            if self.collideCheck(pellet):
                return pellet
        return None

    def collideGhost(self, ghost):
        return self.collideCheck(ghost)

    def collideCheck(self, other):
        d = self.position - other.position
        dSquared = d.magnitudeSquared()
        rSquared = (self.collideRadius + other.collideRadius)**2
        if dSquared <= rSquared:
            return True
        return False

    def clearQueue(self, reason):
        for item in self.queue:
            self._emit("dropped", item, reason=reason)
        self.queue = []

    def reset(self):
        Entity.reset(self)
        self.direction = LEFT
        self.setBetweenNodes(LEFT)
        self.alive = True
        self.facing = LEFT
        self.clearQueue("reset")
        self.lastTurn = None      # most recent voice turn at a junction, for "other way"
        self.speedIndex = SPEED_STEPS.index(1.0)
        self.setSpeed(BASE_SPEED)
        self.inputSource = None
        self.turnEvent = None
        self.image = self.sprites.getStartImage()
        self.sprites.reset()

    def die(self):
        self.alive = False
        self.direction = STOP
        self.clearQueue("death")
