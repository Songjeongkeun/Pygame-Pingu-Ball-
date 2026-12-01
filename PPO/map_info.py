"""Coordinate-based sections derived from the exact map used by the game UI."""
from dataclasses import asdict, dataclass, replace
import json
import math
from pathlib import Path

from pingu_ball.playfield import expand_playfield
from pingu_ball.special_lab import make_lab


@dataclass(frozen=True)
class Section:
    id: str
    source_id: str
    target_ids: tuple[str, ...]
    source_rect: tuple[float, ...]
    target_rect: tuple[float, ...]
    source_ids: tuple[str, ...] = ()

    @property
    def sources(self):
        return self.source_ids or (self.source_id,)


def make_training_level():
    # App.start_special() applies this same translation and world expansion.
    return expand_playfield(make_lab(2))


def sections_for(level, platforms=None):
    platforms = level.platforms if platforms is None else platforms
    blocks = {block.id: block for block in platforms}
    links = getattr(level, 'learning_links', None)
    if links is not None:
        return tuple(_section(f'transition-{i+1}', source, targets, blocks)
                     for i, (source, targets) in enumerate(links))
    if not all(f'spring-{n}-0' in blocks for n in (1, 2, 3)):
        return _generic_sections(platforms)
    result = []
    for number, prefix in enumerate(('middle-', 'upper-', 'finish-'), 1):
        source = blocks[f'spring-{number}-0']
        # Include the next spring tile in its connected target deck. Landing
        # on that tile can complete one section and arm the next section.
        targets = [q for q in level.platforms if q.id.startswith(prefix)
                   or (number < 3 and q.id == f'spring-{number + 1}-0')]
        x, y = min(q.x for q in targets), min(q.y for q in targets)
        right = max(q.x + q.w for q in targets)
        result.append(Section(f'jump-{number}', source.id,
                              tuple(q.id for q in targets), source.rect_at(0),
                              (x, y, right - x, 64.0)))
    return tuple(result)


def _section(name, source_id, targets, blocks):
    targets = tuple(targets)
    rects = [blocks[target].rect_at(0) for target in targets]
    left, top = min(r[0] for r in rects), min(r[1] for r in rects)
    right, bottom = max(r[0]+r[2] for r in rects), max(r[1]+r[3] for r in rects)
    return Section(name, source_id, targets, blocks[source_id].rect_at(0),
                   (left, top, right-left, bottom-top))


def _motion_key(block):
    device = getattr(block, 'device', None)
    if device is not None and device.type_id in (501, 508):
        return (device.type_id, block.travel, block.phase,
                tuple(sorted((key, str(value)) for key, value in device.options.items())))
    return ('moving', block.travel, block.phase) if block.kind == 'moving' else ('static',)


def connected_components(platforms):
    """Adjacent tiles with identical motion are one landing deck, not prizes."""
    parents = list(range(len(platforms)))
    def root(i):
        while parents[i] != i:
            parents[i] = parents[parents[i]]
            i = parents[i]
        return i
    for i, first in enumerate(platforms):
        ax, ay, aw, ah = first.rect_at(0)
        for j in range(i):
            second = platforms[j]
            if _motion_key(first) != _motion_key(second):
                continue
            bx, by, bw, bh = second.rect_at(0)
            overlap_x = min(ax+aw, bx+bw)-max(ax, bx)
            overlap_y = min(ay+ah, by+bh)-max(ay, by)
            if overlap_x >= -1e-6 and overlap_y >= -1e-6 and max(overlap_x, overlap_y) > 1e-6:
                parents[root(i)] = root(j)
    result = {}
    for index, block in enumerate(platforms):
        result.setdefault(root(index), []).append(block)
    return tuple(tuple(group) for group in result.values())


def _generic_sections(platforms):
    from pingu_ball.config import PHYSICS as p
    blocks = {block.id: block for block in platforms}
    components = connected_components(platforms)
    result = []
    for group in components:
        grouped_sources = []
        group_targets = set()
        for source in group:
            if source.kind != 'spring':
                continue
            grouped_sources.append(source)
            targets = []
            for other in components:
                if other is group:
                    continue
                reachable = []
                for target in other:
                    x, y, width, _ = target.rect_at(0)
                    # Ignore covered tile tops and use descending flight time.
                    if any(q.id != target.id and q.y < y and q.y+q.h >= y-1e-6
                           and q.x <= x+width/2 <= q.x+q.w for q in platforms):
                        continue
                    disc = p.pad_speed**2 + 2*p.gravity*(y-source.y)
                    if disc < 0:
                        continue
                    flight = (p.pad_speed+math.sqrt(disc))/p.gravity
                    gap = max(x-source.x-source.w, source.x-x-width, 0.)
                    if gap <= p.max_speed*flight:
                        reachable.append(target.id)
                targets.extend(reachable)
            group_targets.update(targets)
        if group_targets:
            first = grouped_sources[0]
            section = _section('spring-transfer:'+first.id, first.id, sorted(group_targets), blocks)
            result.append(replace(section, source_ids=tuple(s.id for s in grouped_sources)))
    return tuple(result)


def map_info():
    level = make_training_level()
    source = make_lab(2)
    return {
        'tutorial': 2, 'title': level.title,
        'coordinate_system': 'logical pixels; top-left origin; x right, y down',
        'world_size': [level.width, level.height],
        'source_world_size': [source.width, source.height],
        'ui_translation_x': level.spawn[0] - source.spawn[0],
        'spawn': level.spawn, 'goal': level.goal, 'time_limit': 180.0,
        'platforms': [{'id': q.id, 'kind': q.kind, 'rect': q.rect_at(0)}
                      for q in level.platforms],
        'sections': [asdict(section) for section in sections_for(level)],
        'section_rule': 'spring top landing followed directly by a top landing '
                        'on the next connected deck; once per section per episode',
    }


def export_map(path):
    Path(path).write_text(json.dumps(map_info(), ensure_ascii=False, indent=2),
                          encoding='utf-8')


if __name__ == '__main__':
    export_map(Path(__file__).with_name('tutorial2_map.json'))
