import pygame
from pygame.locals import *
from vector import Vector2
from constants import *
from entity import Entity
from sprites import PacmanSprites


class Pacman(Entity):
    def __init__(self, node):
        Entity.__init__(self, node)
        self.name = PACMAN
        self.color = YELLOW
        self.direction = LEFT
        self.setBetweenNodes(LEFT)
        self.alive = True
        self.sprites = PacmanSprites(self)
        self.voiceDirection = None
        self.inputSource = None   # "key" / "voice" / None
        self.turnEvent = None     # (old, new, source); read and cleared by GameController


    def getValidKey(self):
        keyp_pressed = pygame.key.get_pressed()
        for key, direction in ((K_UP, UP), (K_DOWN, DOWN), (K_LEFT, LEFT), (K_RIGHT, RIGHT)):
            if keyp_pressed[key]:
                self.inputSource = "key"
                return direction
        if self.voiceDirection is not None:
            self.inputSource = "voice"
            return self.voiceDirection
        self.inputSource = None
        return STOP

    def update(self, dt):
        self.sprites.update(dt)
        self.position += self.directions[self.direction] * self.speed * dt
        direction = self.getValidKey()
        oldDirection = self.direction

        if self.overshotTarget():
            self.node = self.target
            if self.node.neighbors[PORTAL] is not None:
                self.node = self.node.neighbors[PORTAL]
            self.target = self.getNewTarget(direction)
            if self.target is not self.node:
                self.direction = direction
            else:
                self.target = self.getNewTarget(self.direction)
            if self.target is self.node:
                self.direction = STOP
            self.setPosition()
        else:
            if self.oppositeDirection(direction):
                self.reverseDirection()
        if self.direction != oldDirection:
            self.turnEvent = (oldDirection, self.direction, self.inputSource)
            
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

    def reset(self):
        Entity.reset(self)
        self.direction = LEFT
        self.setBetweenNodes(LEFT)
        self.alive = True
        self.voiceDirection = None
        self.inputSource = None   # "key" / "voice" / None
        self.turnEvent = None     # (old, new, source); read and cleared by GameController
        self.image = self.sprites.getStartImage()
        self.sprites.reset()

    def die(self):
        self.alive = False
        self.direction = STOP
