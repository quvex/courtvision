"""The interactive labelling window (``courtvision label``).

:class:`Controller` holds all state and maps key names to actions. It has no GUI, so it's
unit-tested directly. :func:`run_app` is the thin matplotlib layer: a figure, a 40 ms timer
driving :class:`~courtvision.viz.animate.Playback`, key events forwarded to the controller, and a
``TextBox`` for notes.

Keys: ``1``-``6`` label · ``u`` unsure · ``space`` play/pause · ``left``/``right`` step a frame
(``shift`` for 10) · ``[``/``]`` speed · ``r`` replay · ``n`` skip · ``b`` back · ``h`` handler
ring · ``t`` note · ``q`` quit.
"""

from __future__ import annotations

import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import Any

from courtvision.labels.dataset import PossessionInfo
from courtvision.labels.rules import RuleResult
from courtvision.labels.session import Item, Session
from courtvision.labels.taxonomy import DISPLAY, LABEL_KEYS
from courtvision.viz.animate import Playback, format_clock, game_clock_at

KEY_HELP = (
    "1 pick-and-roll  2 isolation  3 post-up  4 handoff  5 off-ball screen  6 other   |   "
    "u unsure  t note  space play/pause  ←/→ step  [ ] speed  r replay  "
    "n skip  b back  h handler ring  q quit"
)


FLASH_S = 1.2  # how long the rule's answer stays up after you label


@dataclass(frozen=True)
class Flash:
    """The rule labeller's answer, shown briefly *after* you answered (never before)."""

    text: str
    agree: bool
    shown_at: float


@dataclass
class Controller:
    """All labelling-window state. ``on_key`` returns True if the shown possession changed."""

    session: Session
    possessions: Mapping[str, PossessionInfo]
    show_handler: bool = True
    unsure: bool = False
    note: str = ""
    typing: bool = False  # note box has focus: shortcuts are off
    quit: bool = False
    playback: Playback | None = None
    message: str = ""
    rule_labels: Mapping[str, RuleResult] = field(default_factory=dict)
    show_rule: bool = True  # config: show_rule_after_label
    clock: Callable[[], float] = time.monotonic
    flash: Flash | None = None
    _shown: Item | None = field(default=None, repr=False)

    def __post_init__(self) -> None:
        self._load_item()

    # -- current item --------------------------------------------------------------------

    @property
    def item(self) -> Item | None:
        return self.session.current

    @property
    def info(self) -> PossessionInfo | None:
        return None if self.item is None else self.possessions[self.item.possession_id]

    def _load_item(self) -> None:
        """Reset per-possession state for the session's current item."""
        self._shown = self.item
        info = self.info
        self.playback = (
            None if info is None else Playback(info.possession.n_frames, info.possession.fps)
        )
        existing = self.session.current_label()
        self.unsure = existing.unsure if existing else False
        self.note = existing.note if existing else ""

    def _changed(self) -> bool:
        changed = self.item != self._shown
        if changed:
            self._load_item()
        return changed

    # -- keys ----------------------------------------------------------------------------

    def on_key(self, key: str | None) -> bool:
        if key is None or self.typing:
            return False
        pb = self.playback
        self.message = ""
        if key in LABEL_KEYS and self.item is not None:
            label = LABEL_KEYS[key]
            kind = "recheck" if self.item.is_recheck else "label"
            rule = self.rule_labels.get(self.item.possession_id)
            self.session.label(
                label, unsure=self.unsure, note=self.note, rule_label=rule.label if rule else ""
            )
            self.message = f"saved {kind}: {DISPLAY[label]}" + (" (unsure)" if self.unsure else "")
            self.flash = None
            if rule is not None and self.show_rule:
                agree = rule.label == label
                verdict = "same" if agree else "DIFFERENT"
                text = (
                    f"last possession: you {DISPLAY[label]}, rule {DISPLAY[rule.label]} "
                    f"({verdict}) \u2014 {rule.reason}"
                )
                self.flash = Flash(text, agree, self.clock())
            return self._changed()
        if key == "u":
            self.unsure = not self.unsure
        elif key == "h":
            self.show_handler = not self.show_handler
        elif key == "t":
            self.typing = True
        elif key == "n":
            self.session.skip()
            return self._changed()
        elif key == "b":
            if self.item is not None and self.item.is_recheck:
                self.message = "back is off during a consistency check"
            self.session.back()
            return self._changed()
        elif key == "q":
            self.quit = True
        elif pb is not None:
            if key == " ":
                pb.toggle()
            elif key in ("left", "right", "shift+left", "shift+right"):
                step = 10 if key.startswith("shift") else 1
                pb.step(-step if key.endswith("left") else step)
            elif key == "]":
                pb.faster()
            elif key == "[":
                pb.slower()
            elif key == "r":
                pb.restart()
        return False

    def active_flash(self) -> Flash | None:
        """The rule flash while it's still within ``FLASH_S`` of the answer, else None."""
        if self.flash is not None and self.clock() - self.flash.shown_at < FLASH_S:
            return self.flash
        return None

    def submit_note(self, text: str) -> None:
        self.note = text.strip()
        self.typing = False

    def cancel_note(self) -> None:
        self.typing = False

    # -- text shown in the window --------------------------------------------------------

    def header(self) -> str:
        info, pb = self.info, self.playback
        if info is None or pb is None:
            return "All possessions labelled. Press q to quit."
        p = info.possession
        off = info.teams.get(p.offense_team_id, str(p.offense_team_id))
        dfn = info.teams.get(p.defense_team_id, str(p.defense_team_id))
        clock = game_clock_at(p, pb.frame)
        clock_s = format_clock(clock) if clock is not None else "?"
        return (
            f"{off} (offense) vs {dfn}   game {p.game_id}   Q{p.period}   {clock_s}\n"
            f"Ends with: {p.meta.get('end_description', '?')}"
        )

    def status(self) -> str:
        pb = self.playback
        parts = [f"labelled {self.session.n_labelled} / {self.session.n_total}"]
        if self.item is not None and self.item.is_recheck:
            parts.append(f"CONSISTENCY CHECK ({len(self.session.pending_rechecks())} left)")
        if pb is not None:
            state = "playing" if pb.playing else "paused"
            parts.append(f"{pb.speed:g}x {state}  frame {pb.frame + 1}/{pb.n_frames}")
        parts.append("UNSURE" if self.unsure else "sure")
        parts.append(f"handler ring {'on' if self.show_handler else 'off'}")
        existing = self.session.current_label()
        if existing is not None:
            parts.append(f"current label: {DISPLAY[existing.label]}")
        if self.note:
            parts.append(f"note: {self.note}")
        if self.message:
            parts.append(self.message)
        return "   |   ".join(parts)


def run_app(controller: Controller) -> None:  # pragma: no cover - GUI wiring, tested by hand
    import matplotlib as mpl
    import matplotlib.pyplot as plt
    from matplotlib.widgets import TextBox

    from courtvision.viz.animate import PossessionAnimator

    for name in [k for k in mpl.rcParams if k.startswith("keymap.")]:
        mpl.rcParams[name] = []  # our keys only (s, q, l, f, ... are matplotlib defaults)

    fig = plt.figure(figsize=(13, 8.5))
    fig.canvas.manager.set_window_title("courtvision labelling")  # type: ignore[union-attr]
    header = fig.text(0.02, 0.965, "", fontsize=11, va="top", family="monospace")
    status = fig.text(0.02, 0.06, "", fontsize=9, va="bottom", family="monospace")
    fig.text(0.02, 0.02, KEY_HELP, fontsize=8, va="bottom", color="#555555")
    note_ax = fig.add_axes((0.62, 0.885, 0.36, 0.04))
    note_box = TextBox(note_ax, "note ", initial="")
    banner = fig.text(
        0.5,
        0.875,
        "",
        fontsize=12,
        ha="center",
        va="center",
        weight="bold",
        bbox={"boxstyle": "round,pad=0.4", "fc": "white", "ec": "none"},
    )
    state: dict[str, Any] = {"ax": None, "anim": None, "t": time.monotonic()}

    def build() -> None:
        if state["ax"] is not None:
            state["ax"].remove()
        ax = fig.add_axes((0.02, 0.12, 0.96, 0.74))
        state["ax"], state["anim"] = ax, None
        info = controller.info
        if info is not None:
            state["anim"] = PossessionAnimator(
                ax, info.possession, names=info.names, show_handler=controller.show_handler
            )
        else:
            ax.set_axis_off()
        note_box.set_val(controller.note)

    def render() -> None:
        anim, pb = state["anim"], controller.playback
        if anim is not None and pb is not None:
            anim.show_handler = controller.show_handler
            anim.draw_frame(pb.frame)
        flash = controller.active_flash()
        banner.set_visible(flash is not None)
        if flash is not None:
            banner.set_text(flash.text)
            box = banner.get_bbox_patch()
            if box is not None:
                box.set_facecolor("#d8f0d8" if flash.agree else "#ffd9b3")
        header.set_text(controller.header())
        status.set_text(controller.status())
        fig.canvas.draw_idle()

    def on_tick() -> None:
        now = time.monotonic()
        dt, state["t"] = now - state["t"], now
        if controller.playback is not None:
            controller.playback.tick(dt)
        render()

    def on_key(event: Any) -> None:
        if controller.typing:
            if event.key == "escape":
                controller.cancel_note()
                note_box.stop_typing()
                note_box.set_val(controller.note)
            return
        changed = controller.on_key(event.key)
        if controller.typing:  # "t" was pressed
            note_box.begin_typing()
        if controller.quit:
            plt.close(fig)
            return
        if changed:
            build()
        render()

    def on_submit(text: str) -> None:
        if controller.typing:
            controller.submit_note(text)
            note_box.stop_typing()
            render()

    note_box.on_submit(on_submit)
    fig.canvas.mpl_connect("key_press_event", on_key)
    timer = fig.canvas.new_timer(interval=40)
    timer.add_callback(on_tick)
    build()
    render()
    timer.start()
    plt.show()


def launch(config_path: Any) -> int:  # pragma: no cover - GUI entry point
    """Load possessions for ``config_path`` and open the labelling window."""
    from courtvision.labels.dataset import LabelConfig, load_possessions
    from courtvision.labels.rule_labels import (
        compute_rule_labels,
        read_rule_labels,
        write_rule_labels,
    )
    from courtvision.labels.session import load_order
    from courtvision.labels.store import LabelStore

    cfg = LabelConfig.from_yaml(config_path)
    print("loading possessions (cached after the first run) ...")
    possessions = load_possessions(cfg)
    order = load_order(cfg.order_path, list(possessions), cfg.session.seed)
    session = Session(order, LabelStore(cfg.labels_path), cfg.session)
    rules = read_rule_labels(cfg.rule_labels_path)
    if set(possessions) - set(rules):
        print(f"computing rule labels -> {cfg.rule_labels_path}")
        rules = compute_rule_labels(possessions)
        write_rule_labels(cfg.rule_labels_path, rules)
    print(f"{len(possessions)} possessions, {session.n_labelled} labelled -> {cfg.labels_path}")
    run_app(
        Controller(session, possessions, rule_labels=rules, show_rule=cfg.show_rule_after_label)
    )
    print(f"saved: {session.n_labelled} labelled in {cfg.labels_path}")
    return 0
