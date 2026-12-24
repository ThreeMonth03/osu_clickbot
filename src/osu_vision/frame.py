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

# Detector output: three heatmaps, then values that count at their peaks.
HEAD, BALL, SPIN = range(3)
OFFSET_X, OFFSET_Y, APPROACH, IS_SLIDER, DOUBT, HIDDEN, SIZE = range(3, 10)
CHANNELS = 10
SIZE_UNIT_PX = 28.0  # SIZE is the note radius in this unit; CS0 is about 1.

# An approach ring appears this many radii outside its note, plus one.
RING_GROWTH = 2.84

# Older frames a detector with memory sees next to the newest one. Rings shrink
# visibly within the longest lag at AR0, and are still nearby at AR11.
HISTORY_LAGS_MS = (0.0, 33.0, 83.0)
