"""Synthetic scenes imitating the lab skin, with dense object labels.

SYNTHETIC pretraining data: pixels are drawn here. While training, the cursor
is placed without regard to timing, so it cannot reveal the answer.
"""

from __future__ import annotations

from bisect import bisect_left, bisect_right
from dataclasses import dataclass
from itertools import pairwise

import cv2
import numpy as np

from osu_vision.datasets import drawing, effects
from osu_vision.datasets.beatmap import SLIDER, SPINNER, Chart, HitObject
from osu_vision.datasets.labels import Labels, WayAhead
from osu_vision.datasets.style import OSU_CENTRE, Style
from osu_vision.frame import WAY_PX, ring_radius

VISIBLE_ALPHA = 0.35
# Measured on lab recordings: where the hit circle outline sits, in radii.
OUTLINE_RATIO = 0.858
AFTER_MS = effects.LIGHT_MS / 0.75  # With HT things stay longer.
THINNEST_PX = 0.8
ARROW_SIZE = 0.28  # In radii.
SPINNER_RING = 114.0  # osu! pixels, for a picture of normal size.


@dataclass(frozen=True)
class Shown:
    """One object near the current moment."""

    index: int
    obj: HitObject
    combo: int
    number: int


class Timeline:
    """A chart prepared for drawing many moments of it."""

    def __init__(self, chart: Chart):
        self.chart = chart
        self.starts = [o.start_ms for o in chart.objects]
        self._longest = max(o.end_ms - o.start_ms for o in chart.objects)
        self._shown = []
        combo = number = 0
        for index, obj in enumerate(chart.objects):
            combo, number = (
                (combo + 1, 1) if obj.new_combo else (combo, number + 1)
            )
            self._shown.append(Shown(index, obj, combo, number))

    def near(self, now: float, preempt: float) -> list[Shown]:
        first = bisect_left(self.starts, now - AFTER_MS - self._longest)
        last = bisect_right(self.starts, now + preempt)
        return [
            shown
            for shown in self._shown[first:last]
            if shown.obj.end_ms > now - AFTER_MS
        ]

    def slides(self, now: float) -> bool:
        """Whether a slider is running."""
        return any(
            shown.obj.kind == SLIDER
            and shown.obj.start_ms <= now < shown.obj.end_ms
            for shown in self.near(now, 0.0)
        )


class Play:
    """When each head left the screen. By default: hit exactly on time."""

    def __init__(self, timeline: Timeline):
        self.gone_ms = np.array(timeline.starts, np.float64)
        self.missed = np.zeros(len(self.gone_ms), bool)
        self.holding = True  # Whether sliders are being followed.
        self.first_visible = True  # osu!lazer spares the first note from HD.

    def shows(self, index: int) -> bool:
        """Whether a note keeps its approach circle even with HD."""
        return self.first_visible and index == 0


def _body_alpha(slider: HitObject, now, style: Style, hides: bool) -> float:
    left = slider.start_ms - now
    if not hides:
        return style.alpha_of(max(0.0, left), False)
    return style.hidden_body_alpha(left, slider.end_ms - slider.start_ms)


def _visible_path(slider: HitObject, now, style: Style) -> np.ndarray:
    """Frame positions along the part that has grown in and is not gone."""
    path = slider.path
    if path is None:
        return np.empty((0, 2))
    first, last = effects.snaked(slider, now, style.preempt)
    end = len(path) - 1
    return style.to_pixels(path[round(first * end) : round(last * end) + 1])


def _visible_arrows(slider: HitObject, now, style: Style) -> list[int]:
    grown = effects.snaked(slider, now, style.preempt)[1] == 1
    return slider.arrows_at(now) if grown else []


class Painter:
    """Draw one moment in layers, back to front."""

    def __init__(self, timeline: Timeline, now, style: Style, play: Play):
        self.now, self.style, self.play = now, style, play
        self.skin = style.skin
        self.shown = timeline.near(now, style.preempt)
        self.line = self._width(style.skin.thickness)
        self.image = style.background.copy()

    def paint(self) -> np.ndarray:
        if self.skin.follow_points:
            self._follow_points()
        self._after_hits()
        self._objects()
        self._approach_circles()
        return self.image

    def _colour(self, shown, gain=1.0) -> tuple[int, ...]:
        colour = self.style.palette[shown.combo % 4]
        return tuple(int(c * gain) for c in colour)

    def _dim(self, shown) -> float:
        return self.style.dim_of(shown.obj.start_ms - self.now)

    def _outline(self, shown) -> tuple[int, ...]:
        gain = self._dim(shown)
        if self.skin.tinted_outline:
            return self._colour(shown, gain)
        return (int(self.skin.outline * gain),) * 3

    def _width(self, radii: float) -> float:
        """Skins are pictures, so their lines shrink with the circles."""
        return max(THINNEST_PX, radii * self.style.radius)

    def _gone(self, shown) -> bool:
        return self.now > self.play.gone_ms[shown.index]

    def _hides(self, shown) -> bool:
        return self.style.hidden and not self.play.shows(shown.index)

    def _follow_points(self):
        for first, second in pairwise(self.shown):
            kinds = first.obj.kind, second.obj.kind
            if second.obj.new_combo or SPINNER in kinds:
                continue
            for spot, alpha in effects.follow_points(
                first.obj, second.obj, self.now, self.style
            ):
                centre = self.style.to_pixels(spot)
                drawing.ring(self.image, centre, 1.7, (240,) * 3, -1, alpha)

    def _after_hits(self):
        """What a hit leaves behind: a coloured light and a swelling note."""
        for shown in self.shown:
            hit = self.play.gone_ms[shown.index]
            elapsed = (self.now - hit) * self.style.rate
            if shown.obj.kind == SPINNER or self.play.missed[shown.index]:
                continue
            if not 0 < elapsed < effects.LIGHT_MS:
                continue
            if self.skin.lights:
                size, alpha = effects.light(elapsed)
                centre = self.style.to_pixels((shown.obj.x, shown.obj.y))
                size, colour = size * self.style.radius, self._colour(shown)
                drawing.ring(self.image, centre, size, colour, 1, alpha * 0.8)
            if elapsed < effects.BURST_MS and not self._hides(shown):
                size, alpha = effects.burst(elapsed)
                self._head(shown, alpha, size)

    def _objects(self):
        for shown in reversed(self.shown):
            obj = shown.obj
            if obj.kind == SPINNER:
                self._spinner(obj)
                continue
            style, hides = self.style, self._hides(shown)
            alpha = style.alpha_of(max(0, obj.start_ms - self.now), hides)
            if obj.kind == SLIDER and self.now <= obj.end_ms:
                self._slider(shown, _body_alpha(obj, self.now, style, hides))
            if alpha > 0 and not self._gone(shown):
                self._head(shown, alpha)
            if obj.kind == SLIDER and obj.start_ms < self.now:
                self._ball(shown)

    def _spinner(self, obj):
        if not obj.start_ms <= self.now <= obj.end_ms:
            return
        style, skin = self.style, self.skin
        centre = style.to_pixels(OSU_CENTRE)
        if skin.disc:
            self._disc(centre)
        size = skin.spinner_dot * style.scale
        drawing.ring(self.image, centre, size, (110,) * 3, -1, 0.9)
        drawing.ring(self.image, centre, size, (230,) * 3, 1.2, 0.9)
        if style.hidden:  # HD hides the ring that tells how long it takes.
            return
        left = (obj.end_ms - self.now) / max(1, obj.end_ms - obj.start_ms)
        # As in the game, from 1.86 to 0.1 times the size of the picture.
        size = SPINNER_RING * (0.1 + 1.76 * left) * style.scale
        thick = max(THINNEST_PX, 2.2 * (0.3 + left))
        drawing.ring(self.image, centre, size, (225,) * 3, thick, 0.9)

    def _disc(self, centre):
        """What many skins show below the ring, turning all the time."""
        size = self.skin.disc * self.style.scale
        shade = (self.skin.disc_shade,) * 3
        drawing.ring(self.image, centre, size, shade, -1, 0.6)
        turn = 2 * np.pi * self.now / 400
        for angle in turn + np.linspace(0, 2 * np.pi, 3, endpoint=False):
            way = np.array([np.cos(angle), np.sin(angle)])
            spot = centre + 0.7 * size * way
            drawing.ring(self.image, spot, size * 0.12, (200,) * 3, -1, 0.5)

    def _slider(self, shown, alpha):
        pixels = _visible_path(shown.obj, self.now, self.style)
        self._body(shown, pixels, alpha)
        if len(pixels) < 2:
            return
        third = len(pixels) // 3
        for spot in pixels[third :: max(3, third)][:2]:
            drawing.ring(self.image, spot, 1.6, (230,) * 3, -1, alpha)
        for end in _visible_arrows(shown.obj, self.now, self.style):
            self._reverse_arrow(pixels if end else pixels[::-1], alpha)

    def _body(self, shown, pixels, alpha):
        """A border around a dark body that is lighter along its middle."""
        skin, dim = self.skin, self._dim(shown)
        line, outer = drawing.fixed_line(pixels), self.style.radius
        layers = [(skin.border[0], self._outline(shown))]
        for share, glow in ((1, 0.0), (0.6, 0.4), (0.25, 0.9)):
            level = (skin.shade + skin.glow * glow) * dim
            tone = (int(level),) * 3
            if skin.tinted_body:
                tone = self._colour(shown, (0.2 + 0.2 * glow) * dim)
            layers.append((skin.border[1] * share, tone))

        def draw(canvas):
            for width, colour in layers:
                thick = max(1, round(2 * width * outer))
                smooth, shift = cv2.LINE_AA, drawing.SHIFT
                cv2.polylines(
                    canvas, [line], False, colour, thick, smooth, shift
                )

        drawing.blend(self.image, draw, alpha)

    def _reverse_arrow(self, pixels, alpha):
        tip, size = pixels[-1], ARROW_SIZE * self.style.radius
        back = pixels[-2] - tip
        back = back / (np.linalg.norm(back) + 1e-6) * size
        side = np.array([-back[1], back[0]])
        corners = [
            tip + back,
            tip - back * 0.8 + side,
            tip - back * 0.8 - side,
        ]
        arrow = drawing.fixed_line(np.stack(corners))

        def draw(canvas):
            smooth, shift = cv2.LINE_AA, drawing.SHIFT
            cv2.fillPoly(canvas, [arrow], (240,) * 3, smooth, shift)

        drawing.blend(self.image, draw, alpha)

    def _head(self, shown, alpha, grown=1.0):
        style, skin = self.style, self.skin
        centre = style.to_pixels((shown.obj.x, shown.obj.y))
        inner = style.radius * OUTLINE_RATIO * grown
        gain, solid = skin.fill_gain, alpha
        if skin.glass:
            gain, solid = 1.0, alpha * skin.fill_gain
        fill = self._colour(shown, gain * self._dim(shown))
        edge = self._outline(shown)
        drawing.ring(self.image, centre, inner, fill, -1, solid)
        drawing.ring(self.image, centre, inner, edge, self.line, alpha)
        if not skin.digit_size or grown > 1:
            return
        size = style.radius / 26 * skin.digit_size
        words, level = str(shown.number), int(235 * self._dim(shown))
        origin = centre[0] - 9 * size * len(words), centre[1] + 9 * size

        def draw(canvas):
            drawing.text(canvas, words, origin, size, level)

        drawing.blend(self.image, draw, alpha)

    def _ball(self, shown):
        style, skin, obj = self.style, self.skin, shown.obj
        ball = style.to_pixels(obj.position_at(self.now))
        if self.now <= obj.end_ms:
            inner, edge = style.radius * OUTLINE_RATIO, self._outline(shown)
            drawing.ring(self.image, ball, inner, edge, self.line, 1)
        # The follow circle only shows while tracking.
        if skin.follow_circle and self.play.holding and self._gone(shown):
            size, alpha = effects.follow_circle(
                (self.now - self.play.gone_ms[shown.index]) * style.rate,
                (self.now - obj.end_ms) * style.rate,
            )
            size *= style.radius * skin.follow_circle
            thick = self._width(0.17)
            drawing.ring(self.image, ball, size, (245,) * 3, thick, alpha)

    def _approach_circles(self):
        """Drawn above every hit object."""
        style, preempt = self.style, self.style.preempt
        for shown in reversed(self.shown):
            obj = shown.obj
            remaining = obj.start_ms - self.now
            if obj.kind == SPINNER or remaining < 0 or self._gone(shown):
                continue
            if self._hides(shown):
                continue
            size = style.radius * ring_radius(remaining / preempt)
            fade = (preempt - remaining) / min(2 * style.fade_in, preempt)
            centre = style.to_pixels((obj.x, obj.y))
            alpha = 0.9 * float(np.clip(fade, 0, 1))
            grown = size / style.radius
            thick = self._width(self.skin.approach_thickness * grown)
            colour = self._colour(shown)
            drawing.ring(self.image, centre, size, colour, thick, alpha)


def label_moment(
    timeline: Timeline, now, style: Style, play: Play | None = None
) -> Labels:
    """Dense labels shared by synthetic scenes and aligned recordings."""
    play = play or Play(timeline)
    labels = Labels(style.radius)
    heads = []
    _label_bodies(labels, timeline.near(now, style.preempt), now, style, play)
    for shown in timeline.near(now, style.preempt):
        obj = shown.obj
        if obj.kind == SPINNER:
            if obj.start_ms <= now <= obj.end_ms:
                labels.spinner(style.to_pixels(OSU_CENTRE))
            continue
        if now <= play.gone_ms[shown.index]:
            heads.append((obj, style.hidden and not play.shows(shown.index)))
        if obj.kind == SLIDER and obj.start_ms < now < obj.end_ms:
            spot = style.to_pixels(obj.position_at(now))
            labels.ball(spot, _way_ahead(obj, now, style))
    _label_heads(labels, heads, now, style)
    return labels


def _way_ahead(slider: HitObject, now, style: Style) -> WayAhead:
    distances = np.array((0.0, *WAY_PX)) / style.scale
    points, turns = slider.way_from(now, distances)
    pixels = np.array([style.to_pixels(point) for point in points])
    return WayAhead(pixels[1:] - pixels[0], turns)


def _label_bodies(labels: Labels, near, now, style: Style, play) -> None:
    for shown in reversed(near):
        slider = shown.obj
        if slider.kind != SLIDER or now > slider.end_ms:
            continue
        hides = style.hidden and not play.shows(shown.index)
        alpha = _body_alpha(slider, now, style, hides)
        if alpha <= 0:
            continue
        clear = alpha >= VISIBLE_ALPHA
        path = _visible_path(slider, now, style)
        if len(path) < 2:
            continue
        labels.body(path, clear)
        for end in _visible_arrows(slider, now, style):
            labels.arrow(path[end], clear)


def _label_heads(labels: Labels, heads, now, style: Style) -> None:
    """Heads are (object, hidden), the earliest first."""
    clear = []
    for obj, hidden in heads:
        remaining = max(0.0, obj.start_ms - now)
        alpha = style.alpha_of(remaining, hidden)
        point = style.to_pixels((obj.x, obj.y))
        if alpha >= VISIBLE_ALPHA:
            approach = remaining / style.preempt
            slides = obj.kind == SLIDER
            way = _way_ahead(obj, obj.start_ms, style) if slides else None
            clear.append((point, approach, way, hidden))
        elif alpha > 0:
            labels.ignore_head(point)
    for head in clear:
        labels.head(*head)
    labels.draw_heads()
