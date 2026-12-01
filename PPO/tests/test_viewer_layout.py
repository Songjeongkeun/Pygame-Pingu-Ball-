"""Check that resizing cannot crop the bottom of the learning dashboard."""
import os
import unittest
from unittest.mock import patch


class ViewerLayoutTests(unittest.TestCase):
    def test_laptop_startup_leaves_space_for_macos_bars(self):
        from PPO.visualization import CANVAS_SIZE, initial_window_size
        for desktop in ((1280, 800), (1440, 900), (1512, 982), (1920, 1080)):
            with self.subTest(desktop=desktop):
                width, height = initial_window_size(desktop)
                self.assertLessEqual(width, desktop[0] - 80)
                self.assertLessEqual(height, desktop[1] - 160)
                self.assertAlmostEqual(width / height, CANVAS_SIZE[0] / CANVAS_SIZE[1], places=2)

    def test_bottom_content_stays_visible_after_window_resize(self):
        with patch.dict(os.environ, {'SDL_VIDEODRIVER': 'dummy', 'PYGAME_HIDE_SUPPORT_PROMPT': '1'}):
            import pygame
            from PPO.visualization import TrainingViewer
            with patch('pygame.display.get_desktop_sizes', return_value=[(1440, 900)]):
                viewer = TrainingViewer()
            try:
                self.assertLessEqual(viewer.window.get_height(), 740)
                viewer.canvas.fill((0, 0, 0))
                # The last ten rows represent the footer beneath both graphs.
                pygame.draw.rect(viewer.canvas, (255, 205, 106), (0, 950, 1280, 10))
                for size in ((1100, 620), (620, 820), (800, 600)):
                    with self.subTest(size=size):
                        pygame.event.post(pygame.event.Event(pygame.VIDEORESIZE,
                                          size=size, w=size[0], h=size[1]))
                        self.assertTrue(viewer.poll())
                        viewer.present()
                        viewport = viewer.viewport
                        self.assertTrue(viewer.window.get_rect().contains(viewport))
                        sample = viewer.window.get_at((viewport.centerx, viewport.bottom - 2))
                        # Smooth scaling can round channels by a few levels.
                        self.assertTrue(all(abs(actual - expected) <= 4
                                            for actual, expected in zip(sample[:3], (255, 205, 106))))
            finally:
                viewer.close()


if __name__ == '__main__':
    unittest.main()
