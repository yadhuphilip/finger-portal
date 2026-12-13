# Finger Portal

Webcam fingertip portal with live filters: your thumb and index fingertips
from both hands define a polygon, and a filter is applied only inside it.

## Table of Contents

- [About](#about)
- [Features](#features)
- [Requirements](#requirements)
- [Setup](#setup)
- [Run](#run)
- [How it works](#how-it-works)
- [Releases](#releases)
- [PR title suggestions](#pr-title-suggestions)
- [Contributing](#contributing)
- [Development and tests](#development-and-tests)
- [License](#license)

## About

Finger Portal reads your webcam, detects hand landmarks with MediaPipe, and
builds one polygon from all thumb/index fingertips (a rectangle when only one
hand is visible). A selected filter is applied inside that polygon only. It
runs on macOS and Windows 11, writes nothing to disk, and makes no network
calls. Custom code owns the geometry, smoothing, filters, masking, and UI.

## Features

- Live built-in camera feed on macOS and Windows 11.
- One 4-point portal polygon spanning both hands (rectangle for one hand).
- Adaptive smoothing (One Euro filter + deadband) for a stable shape.
- Clap once to toggle between greyscale and rainbow colour mode.
- Filters: greyscale, rainbow, sepia, invert, cool, warm, vivid, cartoon, edges.
- Keyboard shortcuts: `1` grey, `2` rainbow, `t`/clap toggle, `f` cycle,
  `m` mirror, `h` overlay.
- Fully isolated `.venv`; no global installs.

## Requirements

- Python 3.10 - 3.12 (MediaPipe does not support 3.13 yet).
- A webcam (MacBook Air built-in camera or a Windows 11 laptop camera).
- macOS or Windows 11.

## Setup

macOS:

```sh
/opt/homebrew/bin/python3.12 -m venv .venv
./.venv/bin/python -m pip install --upgrade pip
./.venv/bin/python -m pip install -r requirements.txt
```

Windows 11 (PowerShell):

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

## Run

macOS:

```sh
./.venv/bin/python -m src.main
```

Windows 11:

```powershell
.\.venv\Scripts\python.exe -m src.main
```

Common flags:

| Flag | Default | Purpose |
| --- | --- | --- |
| `--filter` | `grayscale` | Filter name or `1` (grey) / `2` (rainbow) |
| `--camera` | `0` | Camera index |
| `--no-clap` | off | Disable clap-to-toggle |
| `--min-cutoff` | `0.8` | Lower = more stable at rest |
| `--beta` | `0.008` | Higher = follows fast movement more closely |
| `--deadband` | `2.0` | Ignore jitter below this many pixels |
| `--list-cameras` | - | Probe camera indexes and exit |

See `docs/logic.md` for all defaults and edge cases.

## How it works

1. Capture a webcam frame and detect hand landmarks.
2. Take thumb/index tips from all hands, order them into a polygon, and smooth.
3. Clap both palms together to toggle grey/rainbow, then mask the polygon and
   apply the filter inside it.

Details live in `docs/architecture.md` and `docs/logic.md`.

## Releases

Every push to `main` runs the tests in
`.github/workflows/validate-test-and-tag-release.yml`. When the merged PR
title (or direct-push commit subject) contains one of these keywords, a new
`vX.Y.Z` tag is created after the tests pass:

| Keyword | Version change | Example |
|---------|----------------|---------|
| `major` | first number   | `v1.2.3` → `v2.0.0` |
| `minor` | second number  | `v1.2.3` → `v1.3.0` |
| `patch` | third number   | `v1.2.3` → `v1.2.4` |

Precedence is `major` > `minor` > `patch`. With no keyword the tests still
run but no tag is created. Tags are the source of truth; there is no version
file. The workflow pushes only the tag, never commits to `main`.

## PR title suggestions

Put the release keyword in the **PR title** when opening a PR into `main`.

| Change type | Suggested PR title | Result from `v1.0.0` |
|-------------|--------------------|----------------------|
| Breaking change | `feat: major replace <API>` | `v2.0.0` |
| New feature | `feat: minor add <feature>` | `v1.1.0` |
| Fix / docs / chore | `fix: patch <fix>` | `v1.0.1` |
| No release needed | `docs: update setup steps` | tests only, no tag |

- Keywords are matched as whole words and are case-insensitive.
- Keep the keyword in the title, not only in the description.
- Check the current version with `git tag --sort=-v:refname | head -1`.

## Contributing

1. Branch from `main` and make one focused change.

   ```sh
   git checkout main
   git pull --ff-only
   git checkout -b feat/my-change
   ```

2. Run the tests, commit, and push.

   ```sh
   git add -A
   git commit -m "feat: minor describe your change"
   git push -u origin feat/my-change
   ```

3. Open a PR into `main` with `major`, `minor`, or `patch` in the title.

## Development and tests

Dependencies are installed in the project venv (see Setup). Run:

```sh
./.venv/bin/python -m compileall -q src tests
./.venv/bin/python -m unittest discover -s tests -v
```

The unit tests need only `numpy` and `opencv-python`; no camera is required.

## License

MIT - see [LICENSE](LICENSE).
