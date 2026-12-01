"""Common landing rewards plus bounded, once-per-section flight milestones."""
from .config import RewardConfig, ShapingConfig


class RewardTracker:
    def __init__(self, sections, config=None, shaping_config=None):
        self.sections = sections
        self.config = config or RewardConfig()
        self.shaping_config = shaping_config or ShapingConfig(enabled=False)
        self.reset()

    def reset(self):
        self.completed = set()
        self.armed = None
        self.finished = False
        self.height_completed = set()
        self.alignment_completed = set()

    def progress_by_source(self):
        """Extend the existing 0/1 reward-history feature without changing shape.

        0 = untouched, .25 = height reached, .5 = aligned, 1 = landed.
        Alignment always includes height, so these states retain all reward
        eligibility information needed before a section is completed.
        """
        return {source: (1. if section.id in self.completed else
                         .5 if section.id in self.alignment_completed else
                         .25 if section.id in self.height_completed else 0.)
                for section in self.sections for source in section.sources}

    @staticmethod
    def _segment_enters(start, end, x_bounds, tolerance):
        """Intersect a swept relative position with the horizontal height band."""
        first, last = 0., 1.
        bounds = (x_bounds, (-tolerance, tolerance))
        for old, new, limit in zip(start, end, bounds):
            if limit is None:
                continue
            low, high = limit
            change = new-old
            if abs(change) < 1e-12:
                if old < low-1e-7 or old > high+1e-7:
                    return False
                continue
            enter, leave = sorted(((low-old)/change, (high-old)/change))
            first, last = max(first, enter), min(last, leave)
            if first > last+1e-7:
                return False
        return True

    def shape(self, world, previous_position, previous_time, *, timeout=False):
        """Call before consume(): a target landing must not clear the armed jump.

        Inspect each physics tick, including crossings inside one policy action.
        A different landing ends the jump; side/underside contacts never award
        the common +10. No new milestones are paid on a failed/expired tick.
        """
        config = self.shaping_config
        if (not config.enabled or self.finished or self.armed is None
                or world.failed or timeout or self.armed in self.completed):
            return 0., []
        section = next(s for s in self.sections if s.id == self.armed)
        if any(event == 'land' and block not in section.target_ids
               for event, block in world.events):
            return 0., []
        height = aligned = False
        radius = world.physics.radius
        old_x, old_y = previous_position
        for tile in world.platforms:
            if (tile.id not in section.target_ids or tile.destroyed
                    or not tile.active(world.time, world.switches)):
                continue
            old_left, old_top, _, _ = tile.rect_at(previous_time)
            left, top, width, _ = tile.rect_at(world.time)
            start = (old_x-old_left, old_y+radius-old_top)
            end = (world.ball.x-left, world.ball.y+radius-top)
            height |= self._segment_enters(start, end, None, config.vertical_tolerance)
            aligned |= self._segment_enters(start, end, (-radius, width+radius),
                                           config.vertical_tolerance)
        events = []
        if height and section.id not in self.height_completed:
            self.height_completed.add(section.id)
            events.append({'section': section.id, 'kind': 'height', 'amount': config.height,
                           'simulation_time': world.time})
        if aligned and section.id not in self.alignment_completed:
            self.alignment_completed.add(section.id)
            events.append({'section': section.id, 'kind': 'alignment', 'amount': config.alignment,
                           'simulation_time': world.time})
        return sum(event['amount'] for event in events), events

    def consume(self, events, *, success=False, failure=False, timeout=False):
        if self.finished:
            return 0.0, []
        reward, awarded = 0.0, []
        for event, block_id in events:
            if event != 'land':
                continue
            if self.armed is not None:
                section = next(s for s in self.sections if s.id == self.armed)
                if block_id in section.target_ids and section.id not in self.completed:
                    self.completed.add(section.id)
                    awarded.append(section.id)
                    reward += self.config.section
                # A different intervening landing cancels the spring's credit.
                # Repeated bounce on the same spring re-arms it below.
                self.armed = None
            for section in self.sections:
                if block_id in section.sources and section.id not in self.completed:
                    self.armed = section.id
                    break
        # Only one terminal reward, even when failure and timeout coincide.
        if failure:
            reward += self.config.failure
        elif success:
            reward += self.config.success
        elif timeout:
            reward += self.config.timeout
        self.finished = failure or success or timeout
        return reward, awarded
