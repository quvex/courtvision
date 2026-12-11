import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pytest
from feature_helpers import make_possession, still

from courtvision.viz.animate import Playback, PossessionAnimator, format_clock, game_clock_at


def test_playback_tick_speed_and_end() -> None:
    pb = Playback(n_frames=50, fps=25.0)
    assert pb.tick(0.2) == 5  # 0.2 s at 1x = 5 frames
    pb.faster()
    assert pb.speed == 2.0 and pb.tick(0.2) == 15
    pb.faster()
    assert pb.speed == 2.0  # capped
    pb.slower()
    pb.slower()
    assert pb.speed == 0.5 and pb.tick(0.2) == 17  # 2.5 frames: 2 now, 0.5 carried
    pb.tick(10.0)
    assert pb.frame == 49 and not pb.playing  # stops on the last frame
    pb.toggle()
    assert pb.frame == 0 and pb.playing  # play again from the start


def test_playback_step_pauses_and_clamps() -> None:
    pb = Playback(n_frames=10, fps=25.0)
    assert pb.step(-1) == 0 and not pb.playing
    assert pb.step(3) == 3
    assert pb.step(100) == 9
    pb.restart()
    assert pb.frame == 0 and pb.playing


def test_format_and_game_clock() -> None:
    assert format_clock(39.44) == "0:39.4"
    assert format_clock(707.0) == "11:47.0"
    p = make_possession([still(20, 25, 5)], fps=25.0)
    assert game_clock_at(p, 0) is None


def _possession() -> object:
    n = 30
    handler = np.column_stack([np.linspace(30, 20, n), np.full(n, 25.0)])
    mate = still(10, 10, n)
    ball = np.column_stack([handler, np.full(n, 4.0)])
    ball[20:, 2] = 12.0  # shot in the air: no handler
    return make_possession([handler, mate], [still(25, 25, n)], ball=ball, fps=25.0)


def test_animator_moves_dots_trails_and_handler_ring() -> None:
    fig, ax = plt.subplots()
    anim = PossessionAnimator(ax, _possession(), names={1: "Kyle Lowry"})  # type: ignore[arg-type]
    anim.draw_frame(10)
    np.testing.assert_allclose(anim.dots.get_offsets()[0], anim.xy[10, 0])
    assert len(anim.trails[0].get_segments()) == 10  # frames 0..10
    np.testing.assert_allclose(anim.ring.get_offsets()[0], anim.xy[10, 0])  # player 1 has it
    assert next(t.get_text() for t in anim.name_texts if t is not None) == "Lowry"

    anim.draw_frame(25)
    assert len(anim.ring.get_offsets()) == 0  # ball in the air
    assert anim.ball.get_sizes()[0] == pytest.approx(20 + 6 * 12.0)

    anim.show_handler = False
    anim.draw_frame(5)
    assert len(anim.ring.get_offsets()) == 0  # ring toggled off
    plt.close(fig)
