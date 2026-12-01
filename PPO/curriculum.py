"""Procedural practice tasks and validation-gated progression; no action oracle."""
from dataclasses import dataclass, field, replace
import numpy as np

from pingu_ball.config import PHYSICS
from pingu_ball.engine import Level, Platform
from .map_info import make_training_level

STAGE_NAMES = ('짧은 이동', '점프 블록 활용', '발판 연결', '전체 맵')
SPLITS = {'train': 0, 'validation': 1, 'test': 2}
GAPS = {
    'train': ((0, 16, 32), (48, 64, 80)),
    'validation': ((8, 24), (56, 72, 88)),
    'test': ((4, 12, 20, 28), (52, 60, 68, 76, 84)),
}


@dataclass
class PracticeLevel(Level):
    learning_links: tuple = ()


@dataclass
class Curriculum:
    stage: int = 0
    consecutive_passes: int = 0
    promotions: list = field(default_factory=list)

    def validate(self, success_rate, episodes, steps):
        # A single lucky episode must never advance the curriculum.
        passed = episodes >= 6 and success_rate >= .7
        self.consecutive_passes = self.consecutive_passes + 1 if passed else 0
        if self.stage < 3 and self.consecutive_passes >= 2:
            self.promotions.append({'steps': steps, 'from': self.stage,
                                    'to': self.stage + 1, 'validation_success': success_rate})
            self.stage += 1
            self.consecutive_passes = 0
            return True
        return False

    def snapshot(self):
        return {'stage': self.stage, 'consecutive_passes': self.consecutive_passes,
                'promotions': list(self.promotions)}

    @classmethod
    def restore(cls, data):
        if not 0 <= data['stage'] <= 3:
            raise ValueError('invalid curriculum stage')
        return cls(**data)


def mirror_level(level):
    width = level.width
    # Procedural tasks and tutorial 2 contain no devices or directional items.
    if level.specials or level.powerups or level.spikes:
        raise ValueError('mirror is only defined for the jump practice maps')
    return replace(level,
        platforms=[replace(p, x=width-p.x-p.w, arrow=-p.arrow) for p in level.platforms],
        spawn=(width-level.spawn[0], level.spawn[1]),
        goal=(width-level.goal[0]-level.goal[2], *level.goal[1:]),
        no_fish_waypoints=[], fish_waypoints=[])


def practice_level(stage, seed, split='train'):
    if stage not in range(4) or split not in SPLITS:
        raise ValueError('invalid practice stage or split')
    # The seed families for train / validation / final test are disjoint.
    layout_id = int(seed) * 3 + SPLITS[split]
    rng = np.random.default_rng(layout_id)
    if stage == 3:
        level = make_training_level()
        dx, dy = int(rng.integers(-6, 7))*4, int(rng.integers(-3, 4))*4
        offsets = [0]
        for _ in range(3):
            offsets.append(offsets[-1]+int(rng.choice(GAPS[split][1]))-64)
        def deck_index(block):
            if block.id.startswith(('start-', 'spring-1-')):
                return 0
            if block.id.startswith(('middle-', 'spring-2-')):
                return 1
            if block.id.startswith(('upper-', 'spring-3-')):
                return 2
            return 3
        level = replace(level,
            platforms=[replace(p, x=p.x+dx+offsets[deck_index(p)], y=p.y+dy) for p in level.platforms],
            spawn=(level.spawn[0]+dx, level.spawn[1]+dy),
            goal=(level.goal[0]+dx+offsets[-1], level.goal[1]+dy, *level.goal[2:]),
            width=level.width+offsets[-1],
            no_fish_waypoints=[], fish_waypoints=[])
    else:
        platforms = []
        # Match the game's integer tile geometry. Fractional seam coordinates
        # can cause expensive repeated corner contacts in the original CCD.
        x, y = int(rng.integers(20, 29))*8, int(rng.integers(56, 61))*8
        count = 1 if stage < 2 else int(rng.integers(2, 4))
        first_right = x + 192
        for index in range(count + 1):
            spring = stage >= 1 and index < count
            # A connected plain deck has one collision body: internal tile
            # seams are artwork, not extra corners or independent landings.
            platforms.append(Platform(f'deck-{index}-0', x, y, w=128. if spring else 192.))
            if spring:
                platforms.append(Platform(f'deck-{index}-2', x+128, y, kind='spring'))
            if index == 0:
                # Start above real terrain with no initial velocity or credit.
                # Easy tasks shorten the distance, rather than giving actions.
                sx = first_right - int(rng.integers(28, 45))
                drop = int(rng.integers(2, 9)) if stage >= 1 else int(rng.integers(24, 81))
                spawn = (sx, y-PHYSICS.radius-drop)
            if index < count:
                gap = int(rng.choice(GAPS[split][0 if stage == 0 else 1]))
                x += 192 + gap
                # Screen y grows downward. No reward is tied to this sign.
                dy = int(rng.choice((0, 32, 64))) if stage == 0 else int(rng.choice((-128, 0, 64)))
                y += dy
        goal = (x+96, y-64, 64, 64)
        width = max(1024, int(x+320))
        height = max(832, int(max(p.y for p in platforms)+240))
        links = tuple((f'deck-{i}-2', (f'deck-{i+1}-0', f'deck-{i+1}-2')
                       if i+1 < count else (f'deck-{i+1}-0',))
                      for i in range(count)) if stage >= 1 else ()
        level = PracticeLevel(0, STAGE_NAMES[stage], 'PPO 연습 과제', platforms, [], [],
                      spawn, goal, width=width, height=height, time_limit=180., learning_links=links)
    level = replace(level, title=f'연습 {stage+1} · {STAGE_NAMES[stage]}')
    if rng.random() < .5:
        level = mirror_level(level)
    return level, f'{split}:{stage}:{layout_id}'


def sample_task(controller, rng):
    stage = controller.stage
    if stage == 3 and rng.random() < .6:
        return make_training_level(), 'tutorial2', 3
    # Rehearse earlier skills while learning longer tasks.
    difficulty = stage
    if stage > 0 and rng.random() < .2:
        difficulty = int(rng.integers(0, stage))
    seed = int(rng.integers(0, 2**31-1))
    level, layout_id = practice_level(difficulty, seed, 'train')
    return level, layout_id, difficulty
