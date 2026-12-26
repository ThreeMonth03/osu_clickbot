"""The pixel frame every part agrees on, and the detector's output channels.

This module holds constants only. Live code imports it instead of the dataset
package, which reads beatmaps.
"""

# The playfield fills 256x192 of it. Notes may lie on its very edge, so the
# margin shows at least half of the largest ones.
WIDTH, HEIGHT = 288, 224
OSU_PX_PER_PX = 2.0
# Positions count from the centre of the first pixel, as OpenCV does.
CENTRE_X, CENTRE_Y = (WIDTH - 1) / 2, (HEIGHT - 1) / 2

# Detector output: four heatmaps, a mask of the middle of every slider, then
# values that count at the peaks of heads and balls.
HEAD, BALL, SPIN, ARROW, BODY = range(5)
NOTES, PEAKS, MAPS = slice(0, 3), slice(0, 4), slice(0, 5)
OFFSET_X, OFFSET_Y, APPROACH, IS_SLIDER, DOUBT, HIDDEN, SIZE = range(5, 12)
OFFSETS = slice(OFFSET_X, OFFSET_Y + 1)
SIZE_UNIT_PX = 28.0  # SIZE is the note radius in this unit; CS0 is about 1.
# At slider heads and balls: where the ball will be after rolling this far, as
# x and y from where it is now. Past the end of the slider it stays there.
WAY_PX = 10.0, 22.0, 40.0, 70.0, 120.0, 200.0
WAY = slice(SIZE + 1, SIZE + 1 + 2 * len(WAY_PX))
WAY_UNIT_PX = 32.0
TURNS, WAY_DOUBT = WAY.stop, WAY.stop + 1  # Whether it comes back from there.
# On the mask: the points of the slider this far to both sides, in any order,
# or its ends if they are closer. A network answers this with what it sees
# close by, so whole sliders are followed step by step.
ARM_PX = 16.0
ARMS = slice(WAY_DOUBT + 1, WAY_DOUBT + 5)
CHANNELS = ARMS.stop

# An approach ring is a picture that shrinks from four times the size of its
# note to its size, and the line in it lies a little inside its edge. Measured
# on full screen recordings at AR9 to AR11: 0.947 to 0.951.
RING_LINE = 0.95

# Older frames a detector with memory sees next to the newest one. Rings shrink
# visibly within the longest lag at AR0, and are still nearby at AR11.
HISTORY_LAGS_MS = (0.0, 33.0, 83.0)


def ring_radius(approach):
    """Where the line of an approach ring is, in radii of its note."""
    return RING_LINE * (1 + 3 * approach)


def ring_approach(radius):
    return (radius / RING_LINE - 1) / 3
