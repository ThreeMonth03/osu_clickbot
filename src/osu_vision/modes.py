"""What kind of run a report describes. The two must never be mixed up."""

OBSERVED = "shadow_no_inputs"  # The model watched; it sent no input.
PLAYED = "ai_play"  # The model moved the mouse and pressed the keys.
