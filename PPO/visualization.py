"""Live game, separate learning curves, and the policy's action probabilities."""
import os
from pathlib import Path
import time

from .config import TrainConfig


CANVAS_SIZE = (1280, 960)


def initial_window_size(desktop_size):
    """Leave room for the macOS menu bar, window title, and Dock."""
    available_w = max(1, desktop_size[0] - 80)
    available_h = max(1, desktop_size[1] - 160)
    scale = min(1.0, available_w / CANVAS_SIZE[0], available_h / CANVAS_SIZE[1])
    return max(1, int(CANVAS_SIZE[0] * scale)), max(1, int(CANVAS_SIZE[1] * scale))


class TrainingViewer:
    def __init__(self, *, fps=30, headless=False):
        os.environ.setdefault('PYGAME_HIDE_SUPPORT_PROMPT', '1')
        if headless:
            os.environ['SDL_VIDEODRIVER'] = 'dummy'
        import pygame
        from pingu_ball.skin import WinterSkin
        self.pg = pygame
        pygame.display.init()
        pygame.font.init()
        desktop_size = pygame.display.get_desktop_sizes()[0]
        self.window = pygame.display.set_mode(initial_window_size(desktop_size), pygame.RESIZABLE)
        pygame.display.set_caption('Pingu Ball · PPO · Tutorial 2')
        self.canvas = pygame.Surface(CANVAS_SIZE).convert()
        self._scaled_canvas = None
        self._map_layer = None
        self.viewport = pygame.Rect(0, 0, *self.window.get_size())
        root = Path(__file__).resolve().parents[1]
        self.skin = WinterSkin(root)
        self.font_path = str(root / 'assets/fonts/NanumGothic-Regular.ttf')
        self.fonts = {}
        self.background = pygame.image.load(str(root / 'assets/stage_background.png')).convert()
        self.background = pygame.transform.smoothscale(self.background, (936, 500))
        self.fps, self.last_draw = fps, 0.0
        self.running, self.paused = True, False
        self.history = []

    def ready(self):
        return self.running and time.monotonic() - self.last_draw >= 1 / self.fps

    def text(self, text, x, y, size=19, color=(218, 235, 248)):
        if size not in self.fonts:
            self.fonts[size] = self.pg.font.Font(self.font_path, size)
        self.canvas.blit(self.fonts[size].render(str(text), True, color), (x, y))

    def poll(self):
        for event in self.pg.event.get():
            if event.type == self.pg.QUIT:
                self.running = False
            elif event.type == self.pg.VIDEORESIZE:
                size = max(1, event.w), max(1, event.h)
                self.window = self.pg.display.set_mode(size, self.pg.RESIZABLE)
                self.present()
            elif event.type == self.pg.KEYDOWN:
                if event.key == self.pg.K_ESCAPE:
                    self.running = False
                elif event.key == self.pg.K_SPACE:
                    self.paused = not self.paused
        return self.running

    def present(self):
        """Fit the entire dashboard, including both graphs, inside the window."""
        width, height = self.window.get_size()
        scale = min(width / CANVAS_SIZE[0], height / CANVAS_SIZE[1])
        size = (max(1, min(width, int(CANVAS_SIZE[0] * scale))),
                max(1, min(height, int(CANVAS_SIZE[1] * scale))))
        self.viewport = self.pg.Rect((width - size[0]) // 2, (height - size[1]) // 2, *size)
        self.window.fill((12, 23, 40))
        if size == CANVAS_SIZE:
            self.window.blit(self.canvas, self.viewport)
        else:
            if self._scaled_canvas is None or self._scaled_canvas.get_size() != size:
                self._scaled_canvas = self.pg.Surface(size).convert()
            self.pg.transform.smoothscale(self.canvas, size, self._scaled_canvas)
            self.window.blit(self._scaled_canvas, self.viewport)
        self.pg.display.flip()

    def record_episode(self, number, reward, success, *, base_reward=None, shaping_reward=0.):
        self.history.append({'episode': number, 'reward': float(reward),
                             'base_reward': float(reward if base_reward is None else base_reward),
                             'shaping_reward': float(shaping_reward),
                             'success': bool(success)})
        recent = self.history[-100:]
        self.history[-1]['mean_reward'] = sum(p['reward'] for p in recent) / len(recent)
        self.history[-1]['mean_base_reward'] = sum(p['base_reward'] for p in recent) / len(recent)
        self.history[-1]['mean_shaping_reward'] = sum(p['shaping_reward'] for p in recent) / len(recent)
        self.history[-1]['success_rate'] = sum(p['success'] for p in recent) / len(recent)

    def draw_probabilities(self, stats):
        pg = self.pg
        self.text('입력키 선택 확률', 986, 432, 20, (102, 222, 244))
        self.text('직전 행동을 선택할 때의 정책', 986, 460, 13, (143, 169, 191))
        probs, chosen = stats.get('action_probabilities'), stats.get('selected_action')
        labels = ('← 왼쪽', '키 놓기', '→ 오른쪽')
        for action, label in enumerate(labels):
            y = 490 + action * 51
            color = (255, 205, 106) if action == chosen else (102, 222, 244)
            self.text(label + ('  선택' if action == chosen else ''), 986, y, 16, color)
            self.text(f'{float(probs[action]):.1%}' if probs is not None else '—',
                      1186, y, 16)
            pg.draw.rect(self.canvas, (43, 62, 82), (986, y + 24, 266, 10), border_radius=5)
            if probs is not None:
                width = round(266 * max(0.0, min(1.0, float(probs[action]))))
                if width:
                    pg.draw.rect(self.canvas, color, (986, y + 24, width, 10), border_radius=5)

    def draw_curve(self, panel, *, title, lines, low, high, percent=False):
        pg = self.pg
        pg.draw.rect(self.canvas, (18, 33, 52), panel, border_radius=12)
        self.text(title, panel.x + 14, panel.y + 12, 16)
        chart = pg.Rect(panel.x + 53, panel.y + 58, panel.w - 73, panel.h - 93)
        for fraction in (0.0, 0.5, 1.0):
            y = chart.bottom - round(fraction * chart.h)
            pg.draw.line(self.canvas, (43, 62, 82), (chart.left, y), (chart.right, y))
            value = low + fraction * (high - low)
            label = f'{value:.0%}' if percent else f'{value:g}'
            self.text(label, panel.x + 7, y - 7, 12, (143, 169, 191))
        if not self.history:
            self.text('에피소드 종료 후 표시됩니다', chart.left + 90, chart.y + 48,
                      16, (143, 169, 191))
            return
        first, last = self.history[0]['episode'], self.history[-1]['episode']
        # Keep the whole run on the x axis; reduce drawing work for long runs.
        indices = sorted({round(i * (len(self.history) - 1) / min(499, max(1, len(self.history) - 1)))
                          for i in range(min(500, len(self.history)))})
        for key, color, thickness in lines:
            coords = []
            for index in indices:
                point = self.history[index]
                x = chart.left + round((point['episode'] - first) * chart.w / max(1, last - first))
                fraction = max(0.0, min(1.0, (point[key] - low) / (high - low)))
                coords.append((x, chart.bottom - round(fraction * chart.h)))
            if len(coords) > 1:
                pg.draw.lines(self.canvas, color, False, coords, thickness)
            elif coords:
                pg.draw.circle(self.canvas, color, coords[0], 3)
        self.text(str(first), chart.left, chart.bottom + 9, 12, (143, 169, 191))
        self.text(f'{last} 에피소드', chart.right - 95, chart.bottom + 9, 12, (143, 169, 191))

    def draw_world(self, world):
        from pingu_ball.special_draw import draw_patrols, draw_runtime
        pg = self.pg
        size = (world.physics.width, world.physics.height)
        if self._map_layer is None or self._map_layer.get_size() != size:
            self._map_layer = pg.Surface(size, pg.SRCALPHA)
        layer = self._map_layer
        layer.fill((0, 0, 0, 0))
        draw_patrols(layer, world, self.skin)
        for tile in world.platforms:
            if tile.kind == 'normal' and not hasattr(tile, 'device') and tile.h == 64 and tile.w > 64:
                x, y, _, _ = tile.rect_at(world.time)
                image = self.skin.image('normal')
                for offset in range(0, round(tile.w), 64):
                    width = min(64, round(tile.w)-offset)
                    layer.blit(image, (round(x)+offset, round(y)), pg.Rect(0, 0, width, 64))
                continue
            image = self.skin.platform(tile, world.time, world.switches)
            if image is not None:
                x, y, _, _ = tile.rect_at(world.time)
                layer.blit(image, (round(x), round(y)))
        for spike in world.level.spikes:
            layer.blit(self.skin.image('spike', (spike.w, spike.h)), (round(spike.x), round(spike.y)))
        draw_runtime(layer, world, self.skin)
        for index, fish in enumerate(world.level.collectibles):
            if index not in world.collected:
                image = self.skin.collectible(fish.value < 0, int(fish.size), fish.height)
                layer.blit(image, image.get_rect(center=(round(fish.x), round(fish.y))))
        for index, item in enumerate(world.level.powerups):
            if index not in world.collected_powerups:
                image = self.skin.image('power_'+item.kind, (item.size, item.size))
                layer.blit(image, image.get_rect(center=(round(item.x), round(item.y))))
        gx, gy, gw, gh = world.level.goal
        layer.blit(self.skin.image('goal', (gw, gh)), (round(gx), round(gy)))
        ball = self.skin.ball(round(world.physics.radius*2), charged=world.ball.power_up or False)
        layer.blit(ball, ball.get_rect(center=(round(world.ball.x), round(world.ball.y))))
        scale = min(936/size[0], 500/size[1])
        target = (max(1, round(size[0]*scale)), max(1, round(size[1]*scale)))
        offset = (20+(936-target[0])//2, 92+(500-target[1])//2)
        self.canvas.blit(pg.transform.smoothscale(layer, target), offset)

    def draw(self, env, stats, *, force=False):
        if not self.running or (not force and not self.ready()):
            return
        self.last_draw = time.monotonic()
        pg, screen, world = self.pg, self.canvas, env.world
        screen.fill((12, 23, 40))
        self.text('PINGU BALL  /  PPO', 22, 16, 28, (102, 222, 244))
        self.text(world.level.title, 22, 55, 20)
        self.text(f'처리 속도 {stats.get("fps", 0):.0f} 행동/초', 670, 57, 16, (143, 169, 191))
        self.text(stats.get('phase', '학습 중'), 986, 26, 22, (255, 205, 106))
        screen.blit(self.background, (20, 92))
        self.draw_world(world)
        self.text(f'에피소드 시간 {world.time:6.2f} / {env.time_limit:.0f}초', 34, 108, 18, (13, 46, 80))
        self.text(f'현재 보상  공통 {env.base_return:+.1f} / 보조 {env.shaping_return:+.1f}'
                  f' / 합계 {env.episode_return:+.1f}', 34, 138, 18, (13, 46, 80))
        self.text(f'보조 달성  높이 {len(env.rewards.height_completed)}'
                  f' / 가로 정렬 {len(env.rewards.alignment_completed)}', 34, 165, 15, (13, 46, 80))
        if stats.get('exploration_stalled', False):
            pg.draw.rect(screen, (98, 28, 34), (28, 550, 520, 31), border_radius=6)
            self.text('탐색 정체: 구간 보상 없이 입력이 한쪽으로 고정됨',
                      38, 556, 16, (255, 226, 211))
        total = stats.get('total_timesteps', TrainConfig().total_timesteps)
        evaluation = stats.get('evaluation_mode', False)
        rows = [
            ('학습 행동 (전체 환경)', f'{stats.get("run_steps", stats.get("steps", 0)):,} / {total:,}'),
            ('학습률 / 할인율', f'{stats.get("learning_rate", TrainConfig().learning_rate)} / '
                               f'{stats.get("gamma", TrainConfig().gamma)}'),
            ('완료 에피소드', f'{stats.get("episodes", 0)}'),
            ('100회 평균 공통 / 보조 보상', f'{stats.get("mean_base_reward", 0):+.2f}'
                f' / {stats.get("mean_shaping_reward", 0):+.2f}'),
            ('튜토리얼 2 성공률 (100회)', f'{stats.get("success_rate", 0):.1%}'),
            ('실제 튜토리얼 평가 성공률', f'{stats.get("eval_success_rate", 0):.1%}'),
            ('최고 평가 공통 보상', f'{stats.get("best_reward", 0):+.2f}'),
            ('최근 결과', stats.get('last_reason', '-')),
        ]
        if evaluation:
            rows = [
                ('고정 모델의 학습 시점', f'{stats.get("steps", 0):,} 행동'),
                ('확률적 행동 평가 진행', f'{stats.get("episodes", 0)} / {stats.get("evaluation_total", 100)}회'),
                ('누적 성공 / 실패', f'{stats.get("successes", 0)} / {stats.get("failures", 0)}회'),
                ('누적 평균 공통 / 보조 보상', f'{stats.get("mean_base_reward", 0):+.2f}'
                    f' / {stats.get("mean_shaping_reward", 0):+.2f}'),
                ('확률적 행동 누적 성공률', f'{stats.get("success_rate", 0):.1%}'),
                ('최대 확률 행동 · 별도 1회', stats.get('deterministic_result', '-')),
                ('평가 중 가중치 업데이트', '없음 · 학습하지 않음'),
                ('최근 결과', stats.get('last_reason', '-')),
            ]
        for i, (label, value) in enumerate(rows):
            y = 100 + i * 40
            self.text(label, 986, y, 13, (143, 169, 191))
            self.text(value, 986, y + 17, 19)
        self.draw_probabilities(stats)
        self.text('성공 +100   ·   실패/시간 초과 -25   ·   핵심 구간 최초 달성 +10', 22, 614, 16)
        hints = env.rewards.shaping_config
        maximum_bonus = len(env.sections)*(hints.height+hints.alignment)
        hint_text = (f'보조: 높이 +{hints.height:g} / 가로 정렬 +{hints.alignment:g}'
                     f' · 구간별 각 1회 · 합계 최대 +{maximum_bonus:g}'
                     if hints.enabled else '보조 보상 사용 안 함 · 공통 보상만 적용')
        self.text(hint_text,
                  22, 638, 15, (199, 170, 245))
        self.text('평가 회차별 결과 / 평균과 성공률은 지금까지 완료한 확률적 행동 평가의 누적값'
                  if evaluation else '전체 학습 추이 / 이동 평균은 최근 100회 / 최고 모델은 공통 보상·성공률로 선정',
                  22, 662, 13, (143, 169, 191))
        self.draw_curve(pg.Rect(20, 688, 405, 220), title='공통 보상 · 회차 / 누적 평균' if evaluation else '공통 보상 · 회차 / 100회 평균',
                        lines=[('base_reward', (84, 108, 130), 1),
                               ('mean_base_reward', (102, 222, 244), 2)], low=-25, high=130)
        self.draw_curve(pg.Rect(436, 688, 405, 220), title='보조 보상 · 회차 / 누적 평균' if evaluation else '보조 보상 · 회차 / 100회 평균',
                        lines=[('shaping_reward', (117, 99, 142), 1),
                               ('mean_shaping_reward', (199, 170, 245), 2)],
                        low=0, high=max(1., maximum_bonus))
        self.draw_curve(pg.Rect(852, 688, 408, 220), title='평가 성공률 · 누적' if evaluation else '튜토리얼 2 성공률 · 최근 100회',
                        lines=[('success_rate', (255, 205, 106), 2)], low=0, high=1, percent=True)
        self.text('SPACE 일시 정지 / 재개     ESC 종료 및 저장', 22, 931, 15, (143, 169, 191))
        if self.paused:
            self.text('일시 정지', 420, 335, 36, (255, 205, 106))
        self.present()

    def close(self):
        self.pg.display.quit()
        self.pg.font.quit()
