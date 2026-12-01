"""Pace simulation and optimization without changing simulated game time."""
import math
import time


class DutyCycleLimiter:
    def __init__(self, fraction=0.5, interval=0.05):
        if not math.isfinite(fraction) or not 0 < fraction <= 1:
            raise ValueError('cpu duty cycle must be in (0, 1]')
        self.fraction, self.interval = fraction, interval
        self.started = time.monotonic()

    def pace(self, *, force=False):
        if self.fraction == 1:
            return
        elapsed = time.monotonic()-self.started
        if force or elapsed >= self.interval:
            # Sleep in small chunks so interruption stays responsive even
            # after a long optimizer update or a slow disk operation.
            wait = elapsed*(1/self.fraction-1)
            deadline = time.monotonic()+wait
            while (remaining := deadline-time.monotonic()) > 0:
                time.sleep(min(.1, remaining))
            self.started = time.monotonic()
