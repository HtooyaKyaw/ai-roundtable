# AI Roundtable

A zero-dependency Python 3 CLI tool that runs a parallel 3-AI brainstorming debate using your locally installed terminal CLIs:

- **Claude:** `claude -p "<prompt>"`
- **Codex (ChatGPT):** `codex exec "<prompt>"`
- **Antigravity (Gemini):** `agy -p "<prompt>"`

## How It Works

1. **Stage 1 — Parallel Proposals:** All three CLIs propose an approach, trade-offs, and pitfalls concurrently (under 300 words each).
2. **Stage 2 — Parallel Cross-Critique** *(skipped with `--fast`)*: All Stage 1 proposals are shared back so each model can spot blind spots, cut over-engineering, and vote on the best route.
3. **Stage 3 — Final Consensus Report:** A moderator (`claude -p`, with automatic fallback to `agy -p`) synthesizes everything into `./debates/YYYY-MM-DD_HH-MM_topic.md` with four sections:
   1. Agreed Best Route (Consensus Blueprint)
   2. Scrapped Ideas & Why
   3. Human Intervention Needed
   4. Next Actionable Prompt

If a CLI is missing, rate-limited, or times out (default `120s`), the remaining models finish the debate cleanly.

## Prerequisites

- Python 3.9+ (stdlib only — no `pip install` required)
- One or more of `claude`, `codex`, and `agy` installed and authenticated on your `PATH`

## Usage — macOS (`zsh`)

```zsh
# Debate an idea directly
python3 roundtable.py "Build a local-first habit tracker CLI with SQLite"

# Read the idea from a text or Markdown file
python3 roundtable.py --file idea.md

# Fast mode (skips Stage 2 cross-critique to save tokens and time)
python3 roundtable.py --fast "Weekend co-op puzzle game in Godot"

# Custom timeout (seconds) and output folder
python3 roundtable.py --timeout 180 --output-dir ./debates "Offline recipe app"

# Dry run (checks CLI availability, prompt size, and output filename without calling models)
python3 roundtable.py --dry-run "Test idea"

# Show all flags
python3 roundtable.py --help
```

## Usage — Windows (`PowerShell`)

```powershell
# Debate an idea directly
python roundtable.py "Build a local-first habit tracker CLI with SQLite"

# Read the idea from a text or Markdown file
python roundtable.py --file idea.md

# Fast mode (skips Stage 2 cross-critique to save tokens and time)
python roundtable.py --fast "Weekend co-op puzzle game in Godot"

# Custom timeout (seconds) and output folder
python roundtable.py --timeout 180 --output-dir .\debates "Offline recipe app"

# Dry run (checks CLI availability, prompt size, and output filename without calling models)
python roundtable.py --dry-run "Test idea"

# Show all flags
python roundtable.py --help
```

> **Note:** On Windows, `py -3 roundtable.py ...` also works if `python` is not mapped to Python 3. Generated reports in `debates/` are ignored by git via `.gitignore`.
