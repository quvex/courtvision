# Labelling guide

**Status:** agreed 2026-12-11 (decisions in `docs/decisions.md`).

## The rule

> **Label the main action that leads to the shot.**

The main action is the last action that creates the shot: the screen, handoff, post-up or
one-on-one move that leaves the shooter open or gives them the angle. If the possession ends in
a turnover or a foul instead of a shot, label the action that leads to it.

A few consequences:

- **The last action wins.** A set often chains actions (e.g. an off-ball screen into a
  pick-and-roll). Label the one the shot comes out of, not the first one.
- **One pass out of an action still counts as that action.** If a pick-and-roll drive draws help
  and the ball is kicked out for an open three, label it pick-and-roll. If the ball moves on
  (two or more passes, a reversal, a new action), the earlier action no longer counts.
- **The name of the set doesn't matter.** Horns, floppy, Spain, "21" and so on are sets. Label
  the action at the end of the set that produces the shot (often pick-and-roll or off-ball
  screen).

You see dots, not video: offense in blue, defense in orange, the ball in grey (larger when
higher). Paths fade from light (earlier) to dark (later).

## The six labels

**1. Pick-and-roll (`pick_and_roll`).** A teammate sets a screen on the ball handler's defender,
and the shot comes from that screen. The handler uses the screen to drive, pull up or pass. Or
the screener gets the shot by rolling to the rim, popping out for a jumper, or slipping the
screen before contact. In the dots, a blue player stops next to the blue ball handler, the
handler moves past them, and the handler's defender has to go around or switch. Re-screens,
pick-and-pops, slips and short rolls are all pick-and-roll. A pick-and-pop jumper by the screener
is pick-and-roll (note tag `pop`). A Spain pick-and-roll, where a third player back-screens the
roller's defender, is pick-and-roll too (tag `spain`).

**2. Isolation (`isolation`).** One player attacks their defender one-on-one, facing the basket.
All three must hold:
- the ball handler **holds the ball for about 3 s or more** before the move;
- **no screen** is involved in the final action;
- teammates are **spaced away**.

In the dots, one blue player keeps the ball outside the paint for 3 s or more while the other
blues stand still around the arc. No teammate comes within a few feet of the handler before
the move.

A **quick catch-and-drive is not an isolation.** That's a drive or pull-up within about 3 s of
the catch, with no screen, usually attacking a defender who is closing out. Label it **other**,
with tag `closeout`. Closeout attacks look different in tracking data, and mixing them in would
blur the isolation class.

**3. Post-up (`post_up`).** A player catches the ball near the basket, typically on the low
block, mid-post or elbow inside about 15 ft, usually with their back to the basket, and the
shot (or the pass out of a double team) comes from that position. In the dots, a blue player
holds a spot close to the paint with a defender right behind them, catches an entry pass and
then moves slowly toward the rim or turns. A post-up still counts if the player turns to face
up after the catch: the catch location decides.

**4. Handoff (`handoff`).** The ball is handed or pitched, at very short range, from one player
to a teammate running past them. The passer usually becomes a screen for the receiver. This
covers dribble handoffs (DHO) and handoffs from a stationary player at the elbow or wing.
**The ball changes hands at the contact point.** In the dots, two blues meet and the ball moves
from one to the other within a couple of feet, with no pass through the air. A **fake handoff**,
where the handler keeps the ball and uses the screen, is **pick-and-roll**, not a handoff (tag
`fake-dho`).

**5. Off-ball screen (`off_ball_screen`).** A screen set for a player **without** the ball:
down screens, pin-downs, flare screens, back screens, cross screens, staggers and floppy
action. The shot comes from the player who used the screen, catching and shooting or driving,
or from the screener slipping out after it. In the dots, a blue player without the ball runs
past a stationary blue teammate, often from the paint toward the wing or the corner, then
catches and shoots. The ball handler isn't being screened.

**6. Other (`other`).** Anything where none of the five actions creates the shot:
- transition and early offense;
- closeout attacks: a drive or pull-up within about 3 s of the catch, with no screen
  (tag `closeout`);
- putbacks and tip-ins;
- cuts without a screen (e.g. a back-door cut);
- broken plays, scrambles and loose balls;
- late-clock heaves;
- possessions that end in a turnover or foul before any action happens.

Also use it when the shot comes after a long sequence of passes with no clear final action.

## Close cases

| If you're torn between | Ask | Then |
|---|---|---|
| Handoff vs pick-and-roll | Did the ball change hands at the screen? | Yes → handoff. No, the handler kept it → pick-and-roll. |
| Isolation vs other | How long did the handler hold the ball before attacking, with no screen? | About 3 s or more, with teammates spaced away → isolation. Less (a closeout attack) → other, tag `closeout`. |
| Isolation vs post-up | Where did the one-on-one start? | Caught inside about 15 ft, near the block or elbow, back to the basket → post-up. Facing up on the perimeter → isolation. |
| Pick-and-roll vs off-ball screen | Did the screened player have the ball? | Yes → pick-and-roll. No → off-ball screen. |
| Pick-and-roll vs isolation | Did a screen actually happen in the final action? | A screen that was set and used → pick-and-roll. The handler waved the screener away, or the screen came long before the move → isolation. |
| Off-ball screen vs handoff | How did the shooter get the ball? | Through the air after using a screen → off-ball screen. Handed over at short range → handoff. |
| Any action vs other | Did that action create *this* shot? | Two or more passes, or a new action after it → judge the later part. Nothing clear → other. |
| Two actions at once (e.g. a pick-and-roll while an off-ball screen happens on the weak side) | Which one did the shooter come out of? | Label that one. |

## Edge-case tags

Type these exact tags in the note field (`t`) when they apply, separated by spaces if there
are several. `courtvision label-stats` counts each one, so later we can check whether a class
is mixing two kinds of play.

| Tag | When | Label to use |
|---|---|---|
| `pop` | Pick-and-pop: the screener pops out for the jumper | pick-and-roll |
| `spain` | Spain pick-and-roll: a back screen on the roller's defender | pick-and-roll |
| `fake-dho` | Fake handoff: the handler keeps the ball and uses the screen | pick-and-roll |
| `closeout` | Quick catch-and-drive or pull-up (under about 3 s), no screen | other |

Notes can contain free text as well. Only these exact tags are counted.

## The rule labeller's flash

After you press `1`-`6`, the window shows for about a second what the rule-based labeller
(Baseline 0) said about the possession you just labelled, with its reason. It is green if it
matches you and orange if not. It is **never** shown before you answer.

- Don't change your mind just because the rule disagrees: it is a crude baseline, and is
  wrong often (it can't see facing direction, and handler detection can slip).
- If the flash makes you realise you mis-pressed or missed something, press `b` and relabel
  (the latest label counts).
- If you notice your answers drifting towards the rule's, set `show_rule_after_label: false`
  in `configs/m2_labels.yaml`.

## The unsure flag

Press **U** to mark a label as unsure. You still pick the best label. Use it when:
- two labels are close and you couldn't decide in about 10 seconds;
- the dots don't make the action clear (e.g. players overlapping in the paint, or a tracking
  glitch);
- the possession looks badly segmented (e.g. it starts mid-action, or two possessions seem
  merged). Add a note in that case.

Unsure labels are kept. They let us measure how often the labels are ambiguous and test the
model with and without them.

## Consistency checks

After every 100 labels, the tool shows 10 possessions you've already labelled, without your
earlier answer. Label them fresh; don't try to remember. Both answers are stored, so we can
measure how consistent the labels are. That agreement rate is a rough ceiling on what any model
can reach.
