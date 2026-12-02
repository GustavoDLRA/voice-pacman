import pygame
from pygame.locals import *
from constants import *
from pacman import Pacman
from nodes import NodeGroup
from pellets import PelletGroup
from ghosts import GhostGroup
from fruit import Fruit
from pauser import Pause
from text import Text, TextGroup
from sprites import LifeSprites
from sprites import MazeSprites
from mazedata import MazeData
from voice_control import VoiceController
from voice_commands import parse_intents, PAUSE,  hotwords as command_hotwords
from event_log import EventLog

PTT_KEY = K_LCTRL   # Space is pause; change here (or map a foot pedal to it)
LOG_CHATTER_TEXT = True   # False for participant studies unless consent covers transcripts

class GameController(object):
    def __init__(self):
        pygame.init()
        self.screen = pygame.display.set_mode(SCREENSIZE, 0, 32)
        self.background = None
        self.background_norm = None
        self.background_flash = None
        self.clock = pygame.time.Clock()
        self.fruit = None
        self.pause = Pause(True)
        self.level = 0
        self.lives = 5
        self.score = 0
        self.textgroup = TextGroup()
        self.lifesprites = LifeSprites(self.lives)
        self.flashBG = False
        self.flashTime = 0.2
        self.flashTimer = 0
        self.mazesprites = MazeSprites("maze1.txt", "maze1_rotation.txt")
        self.fruitCaptured = []
        self.mazedata = MazeData()
        # Title-screen settings: (label, options shown, codes)
        self.menu = [
            ("LANGUAGE", ["ENGLISH", "ESPAÑOL"], ["en", "es"]),
            ("INPUT", ["OPEN MIC", "PUSH-TO-TALK"], ["open", "ptt"]),
            ("LEFT/RIGHT", ["SCREEN", "PAC-MAN"], ["screen", "pacman"]),
        ]
        self.menuChoice = [0, 0, 0]   # selected option per row
        self.lr_frame = "screen"
        self.menuRow = 0           # row the cursor is on
        self.language = "en"
        self.input_mode = "open"
        self.ptt_down = False
        self.voiceHold = False
        self.voice = VoiceController(device=None, language=self.language, compute_device="cuda",
                                     mode=self.input_mode, hotwords=command_hotwords(self.language))
        self.voice.start()
        self.log = EventLog()
        self.log.log("session_start", model=self.voice.model_name,
                     input_mode=self.voice.mode,
                     ghost_speed_multiplier=GHOST_SPEED_MULTIPLIER)

    def setBackground(self):
        self.background_norm = pygame.surface.Surface(SCREENSIZE).convert()
        self.background_norm.fill(BLACK)
        self.background_flash = pygame.surface.Surface(SCREENSIZE).convert()
        self.background_flash.fill(BLACK)
        self.background_norm = self.mazesprites.constructBackground(self.background_norm, self.level%5)
        self.background_flash = self.mazesprites.constructBackground(self.background_flash, 5)
        self.flashBG = False
        self.background = self.background_norm


    def startGame(self):
        self.mazedata.loadMaze(self.level)
        self.mazesprites = MazeSprites(self.mazedata.obj.name+".txt", self.mazedata.obj.name+"_rotation.txt")
        self.setBackground()
        self.nodes = NodeGroup(self.mazedata.obj.name+".txt")
        self.mazedata.obj.setPortalPairs(self.nodes)
        self.mazedata.obj.connectHomeNodes(self.nodes)
        self.pacman = Pacman(self.nodes.getNodeFromTiles(*self.mazedata.obj.pacmanStart))
        self.pacman.lrFrame = self.lr_frame
        self.pellets = PelletGroup(self.mazedata.obj.name+".txt")
        self.ghosts = GhostGroup(self.nodes.getStartTempNode(), self.pacman)
        self.ghosts.pinky.setStartNode(self.nodes.getNodeFromTiles(*self.mazedata.obj.addOffset(2, 3)))
        self.ghosts.inky.setStartNode(self.nodes.getNodeFromTiles(*self.mazedata.obj.addOffset(0, 3)))
        self.ghosts.clyde.setStartNode(self.nodes.getNodeFromTiles(*self.mazedata.obj.addOffset(4, 3)))
        self.ghosts.setSpawnNode(self.nodes.getNodeFromTiles(*self.mazedata.obj.addOffset(2, 3)))
        self.ghosts.blinky.setStartNode(self.nodes.getNodeFromTiles(*self.mazedata.obj.addOffset(2, 0)))
        self.nodes.denyHomeAccess(self.pacman)
        self.nodes.denyHomeAccessList(self.ghosts)
        self.ghosts.inky.startNode.denyAccess(RIGHT, self.ghosts.inky)
        self.ghosts.clyde.startNode.denyAccess(LEFT, self.ghosts.clyde)
        self.mazedata.obj.denyGhostsAccess(self.ghosts, self.nodes)
        self.title_screen = False
        self.log.log("level_start", level=self.level, maze=self.mazedata.obj.name,
                     language=self.language, input_mode=self.input_mode, lr_frame=self.lr_frame)
            
            


    def update(self):
        dt = self.clock.tick(30) / 1000.0
        if not self.title_screen:
            self.textgroup.update(dt)
            self.pellets.update(dt)
            if not self.pause.paused:
                self.ghosts.update(dt)
                if self.fruit is not None:
                    self.fruit.update(dt)
                self.checkPelletEvents()
                self.checkGhostEvents()
                self.checkFruitEvents()
                self.checkVoiceEvents()
            elif not self.voiceHold:
                self.discardVoiceText()
            if self.pacman.alive:
                if not self.pause.paused:
                    self.pacman.update(dt)
                    self.checkTurnEvents()
            else:
                self.pacman.update(dt)

            if self.flashBG:
                self.flashTimer += dt
                if self.flashTimer >= self.flashTime:
                    self.flashTimer = 0
                    if self.background == self.background_norm:
                        self.background = self.background_flash
                    else:
                        self.background = self.background_norm

            afterPauseMethod = self.pause.update(dt)
            if afterPauseMethod is not None:
                afterPauseMethod()
        self.checkShadowEvents()
        self.checkPacmanEvents()
        self.checkEvents()
        self.render()

    def updateScore(self, points):
        self.score += points
        self.textgroup.updateScore(self.score)

    def checkGhostEvents(self):
        for ghost in self.ghosts:
            if self.pacman.collideGhost(ghost):
                if ghost.mode.current is FREIGHT:
                    self.pacman.visible = False
                    ghost.visible = False
                    self.updateScore(ghost.points)
                    self.textgroup.addText(str(ghost.points), WHITE, ghost.position.x, ghost.position.y, 8, time=1)
                    self.log.log("ghost_eaten", ghost=ghost.name, points=ghost.points)
                    self.ghosts.updatePoints()
                    self.pause.setPause(pauseTime=1, func=self.showEntities)
                    self.voiceHold = True   # keep commands said during this short freeze
                    ghost.startSpawn()
                    self.nodes.allowHomeAccess(ghost)
                elif ghost.mode.current is not SPAWN:
                    if self.pacman.alive:
                        self.lives -= 1
                        self.lifesprites.removeImage()
                        self.pacman.die()
                        self.log.log("death", lives=self.lives, ghost=ghost.name, ghost_mode=ghost.mode.current)
                        self.ghosts.hide()
                        if self.lives <= 0:
                            self.log.log("game_over", score=self.score, level=self.level)
                            self.textgroup.showText(GAMEOVERTXT)
                            self.pause.setPause(pauseTime=3, func=self.restartGame)
                        else:
                            self.pause.setPause(pauseTime=3, func=self.resetLevel)

    def showEntities(self):
        self.pacman.visible = True
        self.voiceHold = False
        self.ghosts.show()

    def hideEntities(self):
        self.pacman.visible = False
        self.ghosts.hide()


    def checkEvents(self):
        for event in pygame.event.get():
            if event.type == QUIT:
                self.log.log("session_end", score=self.score)
                self.log.close()
                self.voice.stop()
                exit()
            elif event.type == KEYUP:
                if event.key == PTT_KEY:
                    self.setPTT(False)
            elif event.type == KEYDOWN:
                if not self.title_screen:
                    if event.key == PTT_KEY:
                        self.setPTT(True)
                    if event.key == K_SPACE:
                        self.togglePlayerPause()
                else:
                    if event.key in (K_UP, K_DOWN):
                        step = -1 if event.key == K_UP else 1
                        self.menuRow = (self.menuRow + step) % len(self.menu)
                        self.updateMenu()
                    elif event.key in (K_LEFT, K_RIGHT):
                        step = -1 if event.key == K_LEFT else 1
                        n = len(self.menu[self.menuRow][1])
                        self.menuChoice[self.menuRow] = (self.menuChoice[self.menuRow] + step) % n
                        self.updateMenu()
                    elif event.key == K_RETURN:
                        self.applyMenu()
                        self.startGame()


    def checkPelletEvents(self):
        pellet = self.pacman.eatPellets(self.pellets.pelletList)
        if pellet:
            self.pellets.numEaten += 1
            self.updateScore(pellet.points)
            if self.pellets.numEaten == 30:
                self.ghosts.inky.startNode.allowAccess(RIGHT, self.ghosts.inky)
            if self.pellets.numEaten == 70:
                self.ghosts.clyde.startNode.allowAccess(LEFT, self.ghosts.clyde)
            self.pellets.pelletList.remove(pellet)
            if pellet.name == POWERPELLET:
                self.ghosts.startFreight()
            if self.pellets.isEmpty():
                self.log.log("level_complete", level=self.level, score=self.score)
                self.flashBG = True
                self.hideEntities()
                self.pause.setPause(pauseTime=3, func=self.nextLevel)

    def checkFruitEvents(self):
        if self.pellets.numEaten == 50 or self.pellets.numEaten == 140:
            if self.fruit is None:
                self.fruit = Fruit(self.nodes.getNodeFromTiles(9, 20))
        if self.fruit is not None:
            if self.pacman.collideCheck(self.fruit):
                self.updateScore(self.fruit.points)
                self.textgroup.addText(str(self.fruit.points), WHITE, self.fruit.position.x, self.fruit.position.y, 8, time=1)
                fruitCaptured = False
                for fruit in self.fruitCaptured:
                    if fruit.get_offset() == self.fruit.image.get_offset():
                        fruitCaptured = True
                        break
                if not fruitCaptured:
                    self.fruitCaptured.append(self.fruit.image)
                self.fruit = None
            elif self.fruit.destroy:
                self.fruit = None

    def checkVoiceEvents(self):
        utterance = self.voice.get_utterance()
        if utterance is None:
            return
        text, meta = utterance
        self.textgroup.updateVoiceText(text)
        intents = parse_intents(text, self.language)
        meta = dict(meta)
        meta.pop("rejected", None)
        self.log.log("voice_command",
                     intents=[[i.kind, i.direction, i.frame, i.words] for i in intents],
                     **self.textFields(text, meta.get("ptt_held")), **meta)
        if any(i.kind == PAUSE for i in intents):
            self.togglePlayerPause(source="voice")
            return   # anything said along with "pause" is dropped
        self.pacman.handleIntents(intents, meta)

    def discardVoiceText(self):
        utterance = self.voice.get_utterance()
        if utterance is not None:
            text, meta = utterance
            meta = dict(meta)
            meta.pop("rejected", None)
            self.log.log("voice_discarded", **self.textFields(text, meta.get("ptt_held")), **meta)

    def checkTurnEvents(self):
        if self.pacman.turnEvent is not None:
            old, new, source = self.pacman.turnEvent
            self.log.log("turn", old=old, new=new, source=source)
            self.pacman.turnEvent = None

    def render(self):
        self.screen.blit(self.background, (0, 0))
        if not self.title_screen:
            #self.nodes.render(self.screen) ## LINE TO DRAW THE NODES
            self.pellets.render(self.screen)
            if self.fruit is not None:
                self.fruit.render(self.screen)
            self.pacman.render(self.screen)
            self.ghosts.render(self.screen)
            self.textgroup.render(self.screen)

            for i in range(len(self.lifesprites.images)):
                x = self.lifesprites.images[i].get_width() * i
                y = SCREENHEIGHT - self.lifesprites.images[i].get_height()
                self.screen.blit(self.lifesprites.images[i], (x, y))

            for i in range(len(self.fruitCaptured)):
                x = SCREENWIDTH - self.fruitCaptured[i].get_width() * (i+1)
                y = SCREENHEIGHT - self.fruitCaptured[i].get_height()
                self.screen.blit(self.fruitCaptured[i], (x, y))
        else:
            self.titleText.render(self.screen)
            for text in self.menuTexts:
                text.render(self.screen)
            self.hintText.render(self.screen)

        pygame.display.update()

    def nextLevel(self):
        self.showEntities()
        self.level += 1
        self.pause.paused = True
        self.startGame()
        self.textgroup.updateLevel(self.level)

    def restartGame(self):
        self.lives = 5
        self.level = 0
        self.pause.paused = True
        self.fruit = None
        self.startGame()
        self.score = 0
        self.textgroup.updateScore(self.score)
        self.textgroup.updateLevel(self.level)
        self.textgroup.showText(READYTXT)
        self.lifesprites.resetLives(self.lives)
        self.fruitCaptured = []
        self.loadTitleScreen()


    def resetLevel(self):
        self.pause.paused = True
        self.pacman.reset()
        self.ghosts.reset()
        self.fruit = None
        self.textgroup.showText(READYTXT)

    def loadTitleScreen(self):
        self.title_screen = True
        self.setTitleScreenBackground()
        self.titleText = Text("PACMAN", YELLOW, 32, 10, 64)
        self.menuTexts = [Text("", WHITE, 32, 220 + 40 * i, 12) for i in range(len(self.menu))]
        self.hintText = Text("ARROWS: CHOOSE   ENTER: START", WHITE, 32, 360, 8)
        self.setPTT(False)   # never carry a held talk key into the menu
        self.updateMenu()
        

    def setTitleScreenBackground(self):
        self.background = pygame.surface.Surface(SCREENSIZE).convert()
        self.background.fill(BLACK)


    def textFields(self, text, ptt_held):
        """Privacy rule for logs: raw text only for commands or speech the
        player deliberately addressed to the game (talk key held).
        Everything else is reduced to a word count."""
        if text is None:
            return {"n_words": 0, "is_command": False}
        is_command = bool(parse_intents(text, self.language))
        fields = {"n_words": len(text.split()), "is_command": is_command}
        if is_command or ptt_held or LOG_CHATTER_TEXT:
            fields["text"] = text
        return fields

    def checkShadowEvents(self):
        for e in self.voice.get_shadow_events():
            text = e.pop("text")
            rejected = e.pop("rejected", None) or []
            e.update(self.textFields(text, e["ptt_held"]))
            if rejected:
                keep = (LOG_CHATTER_TEXT or e["ptt_held"]
                        or any(parse_intents(r, self.language) for r in rejected))
                e["rejected"] = rejected if keep else len(rejected)
            self.log.log("utterance", **e)

    def setPTT(self, pressed):
        if self.input_mode != "ptt" or pressed == self.ptt_down:
            return
        self.ptt_down = pressed
        self.voice.set_ptt(pressed)
        self.textgroup.updatePTT(self.input_mode, pressed)
        self.log.log("ptt_down" if pressed else "ptt_up")

    def applyMenu(self):
        self.lr_frame = self.menu[2][2][self.menuChoice[2]]
        self.language = self.menu[0][2][self.menuChoice[0]]
        self.input_mode = self.menu[1][2][self.menuChoice[1]]
        self.voice.language = self.language
        self.voice.hotwords = command_hotwords(self.language)
        self.voice.mode = self.input_mode
        self.textgroup.updatePTT(self.input_mode, False)

    def updateMenu(self):
        for i, text in enumerate(self.menuTexts):
            label, options, _ = self.menu[i]
            text.color = YELLOW if i == self.menuRow else WHITE
            text.setText(f"{label:<10} < {options[self.menuChoice[i]]} >")

    def togglePlayerPause(self, source="key"):
        if not self.pacman.alive:
            return
        self.pause.setPause(playerPaused=True)
        if not self.pause.paused:
            self.textgroup.hideText()
            self.showEntities()
        else:
            self.textgroup.showText(PAUSETXT)
            self.hideEntities()
        self.log.log("pause" if self.pause.paused else "unpause", source=source)

    def checkPacmanEvents(self):
        pacman = getattr(self, "pacman", None)   # doesn't exist before the first game
        if pacman is None:
            return
        for e in pacman.events:
            name, t = e.pop("event"), e.pop("t")
            self.log.log("cmd_" + name, t=t, **e)
        pacman.events.clear()



if __name__ == "__main__":
    game = GameController()
    #game.startGame()
    game.loadTitleScreen()
    while True:
        game.update()
