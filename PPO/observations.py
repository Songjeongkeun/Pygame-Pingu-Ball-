"""Fixed-size local geometry for maps with arbitrary platform counts."""
import math
import numpy as np

OBSERVATION_SCHEMA = 'local-geometry-v2'
STATE_FEATURES = 16
PLATFORM_SLOTS, PLATFORM_FEATURES = 16, 20
HAZARD_SLOTS, HAZARD_FEATURES = 8, 10
OBSERVATION_SIZE = STATE_FEATURES + PLATFORM_SLOTS*PLATFORM_FEATURES + HAZARD_SLOTS*HAZARD_FEATURES
KINDS = ('normal', 'spring', 'moving', 'breakable', 'timed', 'launcher', 'switch', 'linked')


def proximity(rect, x, y):
    left, top, w, h = rect
    return max(left-x, 0, x-left-w)**2 + max(top-y, 0, y-top-h)**2


def observe(world, previous_action, time_limit, tracker):
    b, p, now = world.ball, world.physics, world.time
    gx, gy, gw, gh = world.level.goal
    result = np.zeros(OBSERVATION_SIZE, dtype=np.float32)
    result[:STATE_FEATURES] = [b.vx/p.max_speed, b.vy/p.pad_speed,
        (gx+gw/2-b.x)/512, (gy+gh/2-b.y)/512, gw/256, gh/256,
        max(0, time_limit-now)/time_limit, previous_action,
        b.x/512, (p.width-b.x)/512, b.y/512, (p.height-b.y)/512,
        float(b.power_up == 'up'), float(b.power_up == 'forward'),
        float(b.launch), max(0, b.boost_until-now)]
    source_progress = tracker.progress_by_source()
    armed_sources = {source for s in tracker.sections if s.id == tracker.armed for source in s.sources}
    tiles = [(q, q.rect_at(now)) for q in world.platforms if not q.destroyed]
    tiles.sort(key=lambda item: (proximity(item[1], b.x, b.y), *item[1], item[0].kind))
    offset = STATE_FEATURES
    for index, (q, rect) in enumerate(tiles[:PLATFORM_SLOTS]):
        x, y, w, h = rect
        later = q.rect_at(now+1/120)
        # First column is an occupancy mask; empty slots remain all zero.
        kind = q.kind if q.kind in KINDS else 'normal'
        if hasattr(q, 'device') and q.device.type_id == 508:
            kind = 'moving'
        phase = 2*math.pi*(now+q.phase)/q.period if q.period else 0
        row = [1., (x-b.x)/256, (y-b.y)/256, w/256, h/256,
               (later[0]-x)*120/p.max_speed, (later[1]-y)*120/p.max_speed]
        row.extend(float(kind == name) for name in KINDS)
        row.extend((float(q.active(now, world.switches)),
                    source_progress.get(q.id, 0.), float(q.id in armed_sources),
                    math.sin(phase) if kind in ('moving', 'timed') else 0.,
                    math.cos(phase) if kind in ('moving', 'timed') else 0.))
        result[offset+index*PLATFORM_FEATURES:offset+(index+1)*PLATFORM_FEATURES] = row
    offset += PLATFORM_SLOTS*PLATFORM_FEATURES
    hazards = [(s.x, s.y, s.w, s.h, 0., 0., 1., 0., 1.) for s in world.level.spikes]
    from pingu_ball.specials import SOLID
    for d in world.special.devices.values():
        if d.type_id in SOLID:
            continue
        x, y, w, h = world.special.rect(d, now)
        later = world.special.rect(d, now+1/120)
        hazards.append((x, y, w, h, (later[0]-x)*120/p.max_speed,
                        (later[1]-y)*120/p.max_speed, float(d.type_id != 410),
                        d.type_id/1000, float(world.special.enabled(d))))
    for shot in world.special.projectiles:
        x, y = shot.center(now)
        hazards.append((x-shot.radius, y-shot.radius, 2*shot.radius, 2*shot.radius,
                        shot.vx/p.max_speed, shot.vy/p.max_speed, 1., .9, 1.))
    hazards.sort(key=lambda row: (proximity(row[:4], b.x, b.y), *row))
    for index, row in enumerate(hazards[:HAZARD_SLOTS]):
        x, y, w, h, vx, vy, lethal, kind, active = row
        result[offset+index*HAZARD_FEATURES:offset+(index+1)*HAZARD_FEATURES] = (
            1., (x-b.x)/256, (y-b.y)/256, w/256, h/256, vx, vy, lethal, kind, active)
    return np.clip(result, -16, 16)
