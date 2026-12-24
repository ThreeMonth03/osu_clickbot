# Project constraints

- Never log in to osu!, enter credentials, restore a saved session, or submit AI scores online.
- Use the isolated portable Windows client under `%USERPROFILE%\osu-ai-lab\lazer` for experiments. Do not copy the user's osu data or authentication files into it.
- User-authorized exception: export/import only the skin currently selected in the original client. Read the original Realm database in read-only mode, export only that skin's assets, and never copy the database or authentication files.
- Model inference takes pixels only. Beatmaps may supply training labels, never live policy inputs.
- User-authorized exception: the isolated client's own sound may correct predicted hit times. Only onset times and strengths leave the capture module; never record or send audio, and never listen to other programs.
- Keep synthetic pretraining, captured game data, shadow inference and actual gameplay results clearly distinguished.
- Default to observation only. Do not enable mouse/keyboard control without verified logged-out state and explicit run scope.
- User-authorized exception (2026-12-25): the `play` command may control the mouse and keyboard in the isolated client. Verify the logged-out state before every test run, and never test on the user's account. The tool itself needs no login check. Add nothing that evades anti-cheat.
- Measure timestamps on one clock for round trips. Never subtract Windows and Linux monotonic clocks directly.

# Code quality

- Keep CLI setup separate from reusable capture, transport, inference and recording logic. Share common parsing and validation instead of duplicating it.
- Prefer readable formatting and explicit timestamp units and clock domains. Format changed Python files with Ruff and check for correctness issues.
- Add focused tests for protocol boundaries and meaningful behavior changes; avoid tests that only mirror the implementation.
- Distinguish acquired frames, processed frames and pixel changes in performance reports. Keep diagnostic instrumentation outside the normal inference path.
- Follow `STYLE.md`, `SECURITY.md` and `docs/layout.md`. Run `make check` before reporting work as done.
- Fix the cause of a finding. A suppression needs its reason on the same line.
