"""How a synthetic scene looks and where the playfield lies in the frame."""

from __future__ import annotations

from dataclasses import dataclass, replace

import cv2
import numpy as np

from osu_vision.datasets import effects
from osu_vision.datasets.beatmap import Chart, approach_rate_for
from osu_vision.datasets.mods import SPEEDS
from osu_vision.frame import CENTRE_X, CENTRE_Y, HEIGHT, WIDTH

# AR0 with HT (2400 ms) to AR10 with DT (300 ms), and CS0 (54.4) to CS10 (9.6),
# with a margin.
PREEMPT_RANGE_MS, RADIUS_RANGE = (270.0, 2450.0), (8.8, 56.0)
HIDDEN_SHARE = 0.4  # The hardest mod to read.
# With HD a note fades in for 40% of its time, then out for 30%. By the
# formula it is gone 30% before the hit; on recordings it was 28%.
HIDDEN_IN, HIDDEN_OUT, HIDDEN_GONE = 0.4, 0.3, 0.28
OSU_CENTRE = np.array([256, 192])


@dataclass(frozen=True)
class Skin:
    """Drawing choices that differ between skins. Defaults match the lab."""

    # Widths and sizes are in circle radii.
    fill_gain: float = 0.33
    glass: bool = True  # The fill lets what lies below shine through.
    outline: float = 230.0
    tinted_outline: bool = False
    thickness: float = 0.11
    approach_thickness: float = 0.07
    # The slider border lies between these radii; the body is lit inside.
    border: tuple[float, float] = (0.95, 0.79)
    shade: int = 6
    glow: int = 38
    tinted_body: bool = False
    digit_size: float = 0.75  # 0 hides the numbers.
    lights: bool = True  # Coloured rings that hits leave behind.
    follow_circle: float = 1.7  # Radii; 0 hides it.
    follow_points: bool = True
    # In osu! pixels. The lab skin shows a small dot in an empty field.
    spinner_dot: float = 8.0
    disc: float = 0.0
    disc_shade: int = 60


@dataclass(frozen=True)
class Style:
    """Appearance and geometry; keep one to render a whole sequence."""

    preempt: float
    osu_radius: float
    scale: float
    shift: np.ndarray
    mirror: np.ndarray
    background: np.ndarray
    palette: np.ndarray
    skin: Skin
    hidden: bool = False  # The HD mod.
    rate: float = 1.0  # DT and HT also change how fast things fade.

    @property
    def radius(self) -> float:
        return self.osu_radius * self.scale

    @property
    def map_preempt(self) -> float:
        """The approach time on the map's own clock."""
        return self.preempt * self.rate

    @property
    def fade_in(self) -> float:
        return 400 * min(1.0, self.map_preempt / 450) / self.rate

    def to_pixels(self, points) -> np.ndarray:
        centred = np.asarray(points, np.float32) - OSU_CENTRE
        return centred * self.mirror * self.scale + self.shift

    def to_osu(self, points) -> np.ndarray:
        centred = np.asarray(points, np.float64) - self.shift
        return centred / self.scale * self.mirror + OSU_CENTRE

    def alpha_of(self, remaining, hidden=False) -> float:
        """How visible a head is this long before its hit."""
        if not hidden:
            shown = (self.preempt - remaining) / self.fade_in
            return float(np.clip(shown, 0, 1))
        left = remaining / self.preempt
        coming = (1 - left) / HIDDEN_IN
        going = (left - HIDDEN_GONE) / HIDDEN_OUT
        return float(np.clip(min(coming, going), 0, 1))

    def dim_of(self, remaining) -> float:
        return effects.dim(remaining * self.rate)

    def hidden_body_alpha(self, remaining, duration) -> float:
        """With HD a slider body fades until the slider ends."""
        start = self.preempt - self.fade_in
        if remaining > start:
            return self.alpha_of(remaining)
        gone = (start - remaining) / (start + duration)
        return float(np.clip(1 - gone, 0, 1)) ** 2


def _background(rng: np.random.Generator) -> np.ndarray:
    if rng.random() < 0.55:
        return np.zeros((HEIGHT, WIDTH, 3), np.uint8)
    size = (WIDTH, HEIGHT)
    coarse = rng.integers(0, rng.integers(8, 75), (4, 5, 3)).astype(np.uint8)
    return cv2.resize(coarse, size, interpolation=cv2.INTER_CUBIC)


def _skin(rng: np.random.Generator) -> Skin:
    edge = rng.uniform(0.88, 1.0)
    return Skin(
        fill_gain=rng.uniform(0.05, 0.85),
        outline=rng.uniform(150, 255),
        tinted_outline=rng.random() < 0.2,
        glass=rng.random() < 0.6,
        thickness=rng.uniform(0.06, 0.26),
        approach_thickness=rng.uniform(0.04, 0.16),
        border=(edge, edge - rng.uniform(0.05, 0.2)),
        shade=int(rng.integers(3, 50)),
        glow=int(rng.integers(0, 60)),
        tinted_body=rng.random() < 0.25,
        digit_size=(rng.random() < 0.85) * rng.uniform(0.6, 1.1),
        lights=rng.random() < 0.8,
        follow_circle=(rng.random() < 0.75) * rng.uniform(1.4, 2.4),
        follow_points=rng.random() < 0.7,
        spinner_dot=float(rng.choice([8.0, rng.uniform(5, 24)])),
        disc=(rng.random() < 0.4) * rng.uniform(50, 200),
        disc_shade=int(rng.integers(20, 200)),
    )


def _radius(rng: np.random.Generator) -> float:
    """Small circles are the hard ones, so half of the draws favour them."""
    if rng.random() < 0.5:
        return rng.uniform(*RADIUS_RANGE)
    return float(np.exp(rng.uniform(*np.log(RADIUS_RANGE))))


def _rate(rng: np.random.Generator, preempt: float) -> float:
    """No map asks for less than 450 or more than 1800 ms by itself."""
    if preempt < 450:
        return SPEEDS["DT"]
    if preempt > 1800:
        return SPEEDS["HT"]
    return float(rng.choice([1.0, *SPEEDS.values()], p=[0.7, 0.2, 0.1]))


def sample_style(rng: np.random.Generator) -> Style:
    preempt = float(np.exp(rng.uniform(*np.log(PREEMPT_RANGE_MS))))
    palette = rng.integers(30, 256, (4, 3))
    palette[np.arange(4), rng.integers(0, 3, 4)] = rng.integers(180, 256, 4)
    return Style(
        preempt=preempt,
        osu_radius=_radius(rng),
        scale=rng.uniform(0.44, 0.53),
        shift=np.array([CENTRE_X, CENTRE_Y]) + rng.uniform(-9, 9, 2),
        mirror=np.where(rng.random(2) < 0.5, -1, 1),
        background=_background(rng),
        palette=palette,
        skin=_skin(rng),
        hidden=rng.random() < HIDDEN_SHARE,
        rate=_rate(rng, preempt),
    )


def lab_style(rng: np.random.Generator, chart: Chart) -> Style:
    """The measured lab geometry with this chart's approach rate and size."""
    return replace(
        sample_style(rng),
        preempt=chart.preempt_ms,
        osu_radius=chart.radius,
        scale=0.5,
        shift=np.array([CENTRE_X, CENTRE_Y]),
        mirror=np.ones(2),
        skin=Skin(),
        hidden=False,
        rate=chart.clock_rate,
    )


def fit_chart(chart: Chart, style: Style) -> Chart:
    """Give the chart the approach rate and circle size of the style."""
    return replace(
        chart,
        approach_rate=approach_rate_for(style.preempt),
        circle_size=(54.4 - style.osu_radius) / 4.48,
    )
