from __future__ import annotations

class BaseEffect:
    name = "base"
    def __init__(self, cfg=None):
        self.cfg = cfg or {}
        self.enabled = True
    def on_enter(self):
        pass
    def reset(self):
        pass
    def update(self, dt, hands, gesture):
        pass
    def render(self, frame, layer, hands, gesture, t):
        pass
    def on_exit(self):
        pass

