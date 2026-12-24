"""The pixel frame every part agrees on, and the detector's output channels.

This module holds constants only. Live code imports it instead of the dataset
package, which reads beatmaps.
"""

WIDTH, HEIGHT = 256, 192
OSU_PX_PER_PX = 2.0  # The default playfield is 512 osu! pixels wide.

# Detector output: three heatmaps, then values that count at their peaks.
HEAD, BALL, SPIN = range(3)
OFFSET_X, OFFSET_Y, APPROACH, IS_SLIDER, DOUBT, HIDDEN, SIZE = range(3, 10)
CHANNELS = 10
SIZE_UNIT_PX = 28.0  # SIZE is the note radius in this unit; CS0 is about 1.

# Older frames a detector with memory sees next to the newest one. Rings shrink
# visibly within the longest lag at AR0, and are still nearby at AR11.
HISTORY_LAGS_MS = (0.0, 33.0, 83.0)
