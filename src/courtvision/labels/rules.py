"""Rule-based auto-labeller ("Baseline 0"): simple, documented rules from the labelling guide.

The rules work on **ball-handler runs**: stretches where one offensive player holds the ball
(see :func:`courtvision.features.ball.stable_runs`), in the half-court part of the possession.
Following the guide's "up to one pass" rule, only the shooter's run (``last``) and the run before
it (``prev``) can supply the main action. The shooter is ``meta["end_player_id"]`` if they're on
offense, otherwise the last handler.

Rules, checked in this order (the first match wins). Thresholds are in :class:`RuleConfig`:

1. **handoff**: the ball goes from ``prev`` to ``last`` while the two players are within
   ``handoff_ft`` of each other, and the ball stays low (no pass through the air).
2. **pick_and_roll**: in ``last`` or ``prev``, a teammate stays within ``screen_ft`` of the
   handler for at least ``screen_min_s`` while the handler keeps the ball. Within
   ``after_screen_s`` the handler then either drives (gets ``drive_ft`` closer to the basket) or
   shoots, or (in ``prev``) makes the one pass to the shooter (roll/pop or kick-out).
3. **post_up**: a run (``last``, or ``prev`` followed by one pass out) starts within ``post_ft``
   of the basket and lasts at least ``post_min_s``. During it the handler moves slowly and the
   nearest defender is within ``post_defender_ft`` and **closer to the basket** (behind the
   handler) in at least half the frames. That's the proxy for "back to the basket", because
   tracking data has no facing direction.
4. **off_ball_screen**: in the ``offball_window_s`` before the shooter catches the ball, a
   teammate other than the passer comes within ``offball_ft`` of the shooter while the shooter is
   moving faster than ``offball_min_speed`` (cutting off the screen).
5. **isolation**: ``last`` lasts at least ``iso_min_s`` with no teammate within ``iso_clear_ft``.
6. **other**: nothing matched. The reason says "closeout" if the shooter held the ball less than
   ``iso_min_s`` with no screen.

The thresholds were fixed before any labels existed. Tuning them on labels counts as training
and must happen inside cross-validation folds (``docs/decisions.md``).
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from courtvision.features import halfcourt_part
from courtvision.features.ball import ball_handler, stable_runs
from courtvision.features.kinematics import speeds
from courtvision.schema import BASKET_X_FT, BASKET_Y_FT, Possession

FloatArray = NDArray[np.float64]
RULES_VERSION = "v1"


@dataclass(frozen=True)
class RuleConfig:
    min_run_s: float = 0.2  # debounce for handler runs
    ball_low_ft: float = 9.0  # ball below this height is "in hand", not a pass in the air
    handoff_ft: float = 3.0
    screen_ft: float = 5.0
    screen_min_s: float = 0.3
    after_screen_s: float = 2.5
    drive_ft: float = 5.0
    post_ft: float = 15.0
    post_min_s: float = 1.5
    post_defender_ft: float = 4.0
    post_max_speed: float = 4.0  # ft/s, median over the run
    offball_ft: float = 5.0
    offball_window_s: float = 2.0
    offball_min_speed: float = 6.0  # ft/s
    iso_min_s: float = 3.0
    iso_clear_ft: float = 8.0


@dataclass(frozen=True)
class RuleResult:
    label: str
    reason: str


@dataclass(frozen=True)
class Run:
    start: int
    stop: int  # exclusive
    player: int


class _Ctx:
    """Per-possession arrays shared by the rules."""

    def __init__(self, p: Possession, names: Mapping[int, str] | None, cfg: RuleConfig) -> None:
        self.p = p
        self.cfg = cfg
        self.fps = p.fps
        self.names = names or {}
        self.off = {t.player_id: t.xy for t in p.offense_tracks()}
        self.dfn = (
            np.stack([t.xy for t in p.defense_tracks()], axis=1) if p.defense_tracks() else None
        )
        self.speed = {pid: speeds(xy, p.fps) for pid, xy in self.off.items()}

    def name(self, pid: int) -> str:
        full = self.names.get(pid)
        return full.split(" ")[-1] if full else f"#{pid}"

    def t(self, frame: int) -> float:
        return frame / self.fps

    def dist(self, a: int, b: int, frames: slice) -> FloatArray:
        return np.asarray(np.linalg.norm(self.off[a][frames] - self.off[b][frames], axis=1))

    def basket_dist(self, pid: int, frames: slice | int) -> FloatArray:
        xy = self.off[pid][frames]
        return np.asarray(np.hypot(xy[..., 0] - BASKET_X_FT, xy[..., 1] - BASKET_Y_FT))

    def ball_low(self, frames: slice) -> bool:
        if self.p.ball is None:
            return False
        z = self.p.ball[frames, 2]
        return bool(np.all(~(z > self.cfg.ball_low_ft)))  # NaN height counts as low


def _longest_close_stretch(close: NDArray[np.bool_]) -> tuple[int, int]:
    """(start, stop) of the last longest run of True values (stop exclusive); (0, 0) if none."""
    best, start = (0, 0), None
    for i, c in enumerate([*close.tolist(), False]):
        if c and start is None:
            start = i
        elif not c and start is not None:
            if i - start >= best[1] - best[0]:
                best = (start, i)
            start = None
    return best


def _handoff(c: _Ctx, prev: Run | None, last: Run, cfg: RuleConfig) -> RuleResult | None:
    if prev is None or prev.player == last.player:
        return None
    a, b = prev.stop - 1, last.start
    d = float(np.min(c.dist(prev.player, last.player, slice(a, b + 1))))
    if d <= cfg.handoff_ft and c.ball_low(slice(a, b + 1)):
        return RuleResult(
            "handoff",
            f"handed {c.name(prev.player)} -> {c.name(last.player)} at {d:.1f} ft, {c.t(b):.1f} s",
        )
    return None


def _screen_in_run(c: _Ctx, run: Run, cfg: RuleConfig) -> tuple[int, float, int, int] | None:
    """Latest screen on the handler in ``run``: (screener, min dist, start, stop) or None."""
    frames = slice(run.start, run.stop)
    min_frames = max(1, round(cfg.screen_min_s * c.fps))
    best: tuple[int, float, int, int] | None = None
    for mate in c.off:
        if mate == run.player:
            continue
        d = c.dist(run.player, mate, frames)
        s, e = _longest_close_stretch(d <= cfg.screen_ft)
        if e - s >= min_frames and (best is None or run.start + e > best[3]):
            best = (mate, float(np.min(d[s:e])), run.start + s, run.start + e)
    return best


def _pick_and_roll(c: _Ctx, prev: Run | None, last: Run, cfg: RuleConfig) -> RuleResult | None:
    window = round(cfg.after_screen_s * c.fps)
    for run in (last, prev):
        if run is None:
            continue
        screen = _screen_in_run(c, run, cfg)
        if screen is None:
            continue
        mate, dmin, s, e = screen
        what = (
            f"screen by {c.name(mate)} ({dmin:.1f} ft, {(e - s) / c.fps:.1f} s) at {c.t(s):.1f} s"
        )
        hi = min(e - 1 + window, run.stop - 1)
        bd = c.basket_dist(run.player, slice(e - 1, hi + 1))
        gain = float(bd[0] - np.nanmin(bd)) if len(bd) else 0.0
        if gain >= cfg.drive_ft:
            return RuleResult("pick_and_roll", f"{what}, then drive {gain:.0f} ft")
        if run is last and c.p.n_frames - e <= window:
            return RuleResult("pick_and_roll", f"{what}, then shot")
        if run is prev and last.start - e <= window:
            kind = "roll/pop to screener" if last.player == mate else "kick-out"
            return RuleResult("pick_and_roll", f"{what}, then {kind} to {c.name(last.player)}")
    return None


def _post_up(c: _Ctx, prev: Run | None, last: Run, cfg: RuleConfig) -> RuleResult | None:
    if c.dfn is None:
        return None
    for run in (last, prev):
        if run is None or (run.stop - run.start) / c.fps < cfg.post_min_s:
            continue
        catch_d = float(c.basket_dist(run.player, run.start))
        if catch_d > cfg.post_ft:
            continue
        frames = slice(run.start, run.stop)
        hxy = c.off[run.player][frames]
        dxy = c.dfn[frames]  # (k, D, 2)
        dd = np.linalg.norm(dxy - hxy[:, None, :], axis=2)
        j = np.nanargmin(np.where(np.isfinite(dd), dd, np.inf), axis=1)
        rows = np.arange(len(j))
        near = dd[rows, j] <= cfg.post_defender_ft
        nearest_xy = dxy[rows, j]
        behind = np.hypot(nearest_xy[:, 0] - BASKET_X_FT, nearest_xy[:, 1] - BASKET_Y_FT) < (
            c.basket_dist(run.player, frames)
        )
        frac = float(np.mean(near & behind))
        slow = float(np.nanmedian(c.speed[run.player][frames])) <= cfg.post_max_speed
        if frac >= 0.5 and slow:
            tail = "" if run is last else f", then pass out to {c.name(last.player)}"
            return RuleResult(
                "post_up",
                f"{c.name(run.player)} caught at {catch_d:.0f} ft, held "
                f"{(run.stop - run.start) / c.fps:.1f} s, defender behind {100 * frac:.0f}%{tail}",
            )
    return None


def _off_ball_screen(c: _Ctx, prev: Run | None, last: Run, cfg: RuleConfig) -> RuleResult | None:
    lo = max(0, last.start - round(cfg.offball_window_s * c.fps))
    if lo >= last.start:
        return None
    frames = slice(lo, last.start)
    moving = c.speed[last.player][frames] >= cfg.offball_min_speed
    passer = prev.player if prev is not None else None
    for mate in c.off:
        if mate in (last.player, passer):
            continue
        d = c.dist(last.player, mate, frames)
        hit = (d <= cfg.offball_ft) & moving
        if hit.any():
            k = int(np.flatnonzero(hit)[0])
            before = (last.start - (lo + k)) / c.fps
            return RuleResult(
                "off_ball_screen",
                f"screen by {c.name(mate)} for {c.name(last.player)} ({float(d[k]):.1f} ft) "
                f"{before:.1f} s before the catch",
            )
    return None


def _isolation(c: _Ctx, last: Run, cfg: RuleConfig) -> RuleResult | None:
    held = (last.stop - last.start) / c.fps
    if held < cfg.iso_min_s:
        return None
    frames = slice(last.start, last.stop)
    nearest = min(
        float(np.nanmin(c.dist(last.player, m, frames))) for m in c.off if m != last.player
    )
    if nearest > cfg.iso_clear_ft:
        return RuleResult(
            "isolation",
            f"{c.name(last.player)} held {held:.1f} s, nearest teammate {nearest:.0f} ft",
        )
    return None


def label_possession(
    possession: Possession,
    features: Mapping[str, float] | None = None,
    *,
    names: Mapping[int, str] | None = None,
    cfg: RuleConfig | None = None,
) -> RuleResult:
    """Label one possession with the rules above. ``features`` is accepted for API symmetry
    with the trained models; the rules need per-frame data, so they read the possession."""
    del features  # not needed: every rule is computed from the trajectories
    cfg = cfg or RuleConfig()
    p = halfcourt_part(possession)
    c = _Ctx(p, names, cfg)
    min_frames = max(1, round(cfg.min_run_s * p.fps))
    runs = [Run(*r) for r in stable_runs(ball_handler(p), min_frames)]
    if not runs:
        return RuleResult("other", "no ball handler detected")
    end_player = possession.meta.get("end_player_id", "")
    shooter = int(end_player) if end_player.isdigit() and int(end_player) in c.off else None
    idx = max((i for i, r in enumerate(runs) if r.player == shooter), default=len(runs) - 1)
    last = runs[idx]
    prev = runs[idx - 1] if idx > 0 else None

    for rule in (_handoff, _pick_and_roll, _post_up, _off_ball_screen):
        result = rule(c, prev, last, cfg)
        if result is not None:
            return result
    iso = _isolation(c, last, cfg)
    if iso is not None:
        return iso
    held = (last.stop - last.start) / p.fps
    if held < cfg.iso_min_s:
        return RuleResult("other", f"closeout: {c.name(last.player)} held {held:.1f} s, no screen")
    return RuleResult("other", f"{c.name(last.player)} held {held:.1f} s, no clear action")
