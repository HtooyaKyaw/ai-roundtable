#!/usr/bin/env python3
"""Zero-dependency CLI that orchestrates a 3-AI brainstorming roundtable.

Runs Claude (`claude -p`), Codex (`codex exec`), and Antigravity (`agy -p`)
in parallel across a 3-stage debate:
  1. Independent proposals (parallel)
  2. Cross-critique & voting (parallel, skipped with --fast)
  3. Final consensus synthesis (claude -p, fallback to agy -p)

After each turn it prompts for a follow-up. Later turns receive a compressed
"Current Agreed State" block plus the previous consensus instead of raw logs.

Each session lives in one Markdown file, ./debates/YYYY-MM-DD_HH-MM_topic.md, which
is updated after every turn and can be resumed with --continue or --session.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from datetime import datetime
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time
from typing import Callable

DEFAULT_TIMEOUT_SECONDS = 120
DEFAULT_OUTPUT_DIR = Path("debates")
MAX_TOPIC_SLUG_LEN = 40
EXIT_WORDS = {"exit", "quit"}
FOLLOW_UP_PROMPT = "Follow-up prompt (or type 'exit' to save & quit): "

# Session files are read back on --continue, so the parts we need are delimited by
# HTML comments (invisible when rendered) rather than by headings a model might reuse.
REPORT_TITLE_PREFIX = "# Roundtable Report:"
STATE_HEADING = "## Current Agreed State & Scrapped Ideas"
MARKER_PREFIX = "<!-- roundtable:"
STATE_START = f"{MARKER_PREFIX}state:start -->"
STATE_END = f"{MARKER_PREFIX}state:end -->"
CONSENSUS_START = f"{MARKER_PREFIX}consensus:start -->"
CONSENSUS_END = f"{MARKER_PREFIX}consensus:end -->"
TURN_MARKER = re.compile(re.escape(MARKER_PREFIX) + r"turn:(\d+) -->")
STATE_HEADING_PATTERN = re.compile(
    r"^##\s+(?:5\.\s*)?Current Agreed State\b.*$", re.IGNORECASE | re.MULTILINE
)

RATE_LIMIT_PATTERNS = re.compile(
    r"rate[\s_-]?limit|too many requests|429|quota exceeded|overloaded",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class ModelSpec:
    """Configuration for a locally installed AI terminal CLI."""

    key: str
    display_name: str
    binary: str
    args_builder: Callable[[str], list[str]]
    # Prefer stdin: on Windows, npm installs CLIs as .cmd shims, and cmd.exe cuts
    # multi-line arguments off at the first newline.
    prompt_via_stdin: bool = False

    def build_command(self, prompt: str, resolved_binary: str | None = None) -> list[str]:
        exe = resolved_binary or self.binary
        return [exe, *self.args_builder(prompt)]

    def display_command(self) -> str:
        command = " ".join([self.binary, *self.args_builder("<prompt>")])
        return f"{command} < prompt" if self.prompt_via_stdin else command


@dataclass
class ModelResult:
    """Outcome of a single CLI invocation."""

    spec: ModelSpec
    ok: bool
    output: str = ""
    error: str = ""
    elapsed_s: float = 0.0
    missing: bool = False


@dataclass
class Session:
    """Rolling memory for one multi-turn discussion, backed by one Markdown file."""

    path: Path
    state: str = ""
    consensus: str = ""
    turn: int = 0
    unsaved: list[str] = field(default_factory=list)


MODELS: tuple[ModelSpec, ...] = (
    ModelSpec(
        key="claude",
        display_name="Claude",
        binary="claude",
        args_builder=lambda _prompt: ["-p"],
        prompt_via_stdin=True,
    ),
    ModelSpec(
        key="codex",
        display_name="Codex",
        binary="codex",
        args_builder=lambda _prompt: ["exec", "-"],
        prompt_via_stdin=True,
    ),
    ModelSpec(
        key="agy",
        display_name="Antigravity",
        binary="agy",
        args_builder=lambda prompt: ["-p", prompt],
    ),
)

MODEL_BY_KEY: dict[str, ModelSpec] = {model.key: model for model in MODELS}
MODERATOR_ORDER: tuple[str, ...] = ("claude", "agy")


def log(message: str) -> None:
    """Print a live status update immediately."""
    print(message, flush=True)


def slugify_topic(text: str, max_len: int = MAX_TOPIC_SLUG_LEN) -> str:
    """Create a short, filesystem-safe topic slug from the idea text."""
    first_line = next((line.strip() for line in text.splitlines() if line.strip()), "")
    first_line = re.sub(r"^[#>*\-\s]+", "", first_line)
    slug = re.sub(r"[^a-zA-Z0-9]+", "-", first_line.lower()).strip("-")
    if len(slug) > max_len:
        truncated = slug[:max_len].rstrip("-")
        if "-" in truncated:
            truncated = truncated.rsplit("-", 1)[0]
        slug = truncated or slug[:max_len].rstrip("-")
    return slug or "idea"


def build_report_path(output_dir: Path, idea: str, now: datetime | None = None) -> Path:
    """Build ./debates/YYYY-MM-DD_HH-MM_topic.md without clobbering existing files."""
    timestamp = (now or datetime.now()).strftime("%Y-%m-%d_%H-%M")
    slug = slugify_topic(idea)
    candidate = output_dir / f"{timestamp}_{slug}.md"
    counter = 2
    while candidate.exists():
        candidate = output_dir / f"{timestamp}_{slug}_{counter}.md"
        counter += 1
    return candidate


def format_report_path_for_display(path: Path) -> str:
    """Show paths cleanly relative to cwd when possible."""
    try:
        rel = path.resolve().relative_to(Path.cwd().resolve())
        return f"./{rel.as_posix()}"
    except ValueError:
        return str(path)


def shorten_error(text: str, max_chars: int = 180) -> str:
    """Collapse multiline CLI errors into a single concise terminal message."""
    cleaned = " ".join(text.split())
    if len(cleaned) <= max_chars:
        return cleaned
    return cleaned[: max_chars - 3].rstrip() + "..."


def run_model_cli(spec: ModelSpec, prompt: str, timeout: int) -> ModelResult:
    """Invoke a local AI CLI non-interactively and capture its output safely."""
    resolved = shutil.which(spec.binary)
    if not resolved:
        return ModelResult(
            spec=spec,
            ok=False,
            error=f"CLI '{spec.binary}' not found on PATH",
            missing=True,
        )

    if not spec.prompt_via_stdin and resolved.lower().endswith((".cmd", ".bat")):
        return ModelResult(
            spec=spec,
            ok=False,
            error=f"'{resolved}' is a batch shim, which would truncate multi-line prompts",
            missing=True,
        )

    # Exactly one of these applies: feed the prompt on stdin, or give the CLI no stdin
    # so it can't consume the follow-ups typed at our own prompt.
    stdin_kwargs = (
        {"input": prompt} if spec.prompt_via_stdin else {"stdin": subprocess.DEVNULL}
    )
    cmd = spec.build_command(prompt, resolved_binary=resolved)
    start = time.monotonic()
    try:
        completed = subprocess.run(
            cmd,
            **stdin_kwargs,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout,
            shell=False,
            check=False,
        )
    except subprocess.TimeoutExpired:
        elapsed = time.monotonic() - start
        return ModelResult(
            spec=spec,
            ok=False,
            error=f"timed out after {timeout}s",
            elapsed_s=elapsed,
        )
    except FileNotFoundError:
        elapsed = time.monotonic() - start
        return ModelResult(
            spec=spec,
            ok=False,
            error=f"CLI '{spec.binary}' could not be executed",
            elapsed_s=elapsed,
            missing=True,
        )
    except OSError as exc:
        elapsed = time.monotonic() - start
        return ModelResult(
            spec=spec,
            ok=False,
            error=f"OS error: {exc}",
            elapsed_s=elapsed,
        )

    elapsed = time.monotonic() - start
    stdout = (completed.stdout or "").strip()
    stderr = (completed.stderr or "").strip()

    if completed.returncode != 0:
        detail = shorten_error(stderr or stdout or f"exit code {completed.returncode}")
        if RATE_LIMIT_PATTERNS.search(stderr) or RATE_LIMIT_PATTERNS.search(stdout):
            detail = f"rate limited or quota error ({detail})"
        else:
            detail = f"exited with code {completed.returncode}: {detail}"
        return ModelResult(
            spec=spec,
            ok=False,
            error=detail,
            elapsed_s=elapsed,
        )

    if not stdout:
        detail = shorten_error(stderr) if stderr else "returned empty output"
        return ModelResult(
            spec=spec,
            ok=False,
            error=detail,
            elapsed_s=elapsed,
        )

    return ModelResult(
        spec=spec,
        ok=True,
        output=stdout,
        elapsed_s=elapsed,
    )


def run_parallel(
    specs: list[ModelSpec],
    prompt_for_model: Callable[[ModelSpec], str],
    timeout: int,
) -> dict[str, ModelResult]:
    """Run multiple model CLIs concurrently and collect their results."""
    results: dict[str, ModelResult] = {}
    if not specs:
        return results

    with ThreadPoolExecutor(max_workers=len(specs)) as executor:
        future_map = {
            executor.submit(run_model_cli, spec, prompt_for_model(spec), timeout): spec
            for spec in specs
        }
        for future in as_completed(future_map):
            spec = future_map[future]
            try:
                result = future.result()
            except Exception as exc:  # pragma: no cover - defensive guard
                result = ModelResult(spec=spec, ok=False, error=f"unexpected error: {exc}")
            results[spec.key] = result
            if result.ok:
                log(f"  + {spec.display_name} finished ({result.elapsed_s:.1f}s)")
            else:
                log(f"  ! {spec.display_name} failed: {result.error}")

    return results


def build_context(request: str, session: Session) -> str:
    """Build the context block shared by all stages.

    Turn 1 is just the idea. Later turns get the compressed state and the previous
    consensus, never the raw debate logs.
    """
    if session.turn == 0:
        return f"Project / Idea:\n{request}\n\n"
    # Section 4 is a starter prompt for a coding agent, which only costs tokens here.
    consensus = consensus_sections(session.consensus, 1, 4) or "_None recorded._"
    return (
        f"This is turn {session.turn + 1} of an ongoing discussion. Treat the decisions "
        "below as settled: do not re-propose scrapped ideas or reopen agreed decisions "
        "unless the follow-up calls for it, and say so explicitly when you change one.\n\n"
        f"<agreed_state>\n{session.state}\n</agreed_state>\n\n"
        f"<previous_consensus>\n{consensus}\n</previous_consensus>\n\n"
        f"New follow-up from the user:\n{request}\n\n"
    )


def build_stage1_prompt(context: str) -> str:
    return (
        "You are participating in Stage 1 of a 3-AI technical brainstorming roundtable.\n"
        "Respond directly with your analysis only. Do not create, modify, or inspect files, "
        "and do not run shell commands.\n\n"
        f"{context}"
        "Provide a concise proposal (strictly under 300 words) with these exact headings:\n"
        "### Best Architecture / Approach\n"
        "### Key Trade-offs\n"
        "### Potential Pitfalls\n"
    )


def build_stage2_prompt(context: str, stage1_results: list[ModelResult]) -> str:
    proposals_block = "\n\n".join(
        f"## Proposal from {res.spec.display_name}\n{res.output}"
        for res in stage1_results
    )
    return (
        "You are participating in Stage 2 (Cross-Critique) of a 3-AI brainstorming roundtable.\n"
        "Respond directly with your critique only. Do not create, modify, or inspect files, "
        "and do not run shell commands.\n\n"
        f"{context}"
        "Here are the Stage 1 proposals:\n\n"
        f"{proposals_block}\n\n"
        "Keep your response concise (under 250 words) with these exact headings:\n"
        "### Blind Spots\n"
        "(Point out gaps, risks, or incorrect assumptions across the proposals.)\n"
        "### Cut Over-Engineering\n"
        "(Identify ideas, tools, or layers that should be scrapped for simplicity.)\n"
        "### Vote for Best Route\n"
        "(Pick ONE proposal or a tight minimal hybrid, and briefly justify why.)\n"
    )


def build_stage3_prompt(
    context: str,
    stage1_results: list[ModelResult],
    stage2_results: list[ModelResult],
    fast_mode: bool,
) -> str:
    proposals_block = "\n\n".join(
        f"### {res.spec.display_name}\n{res.output}"
        for res in stage1_results
    )
    if fast_mode:
        critique_section = "Stage 2 cross-critique was skipped (--fast mode)."
    elif stage2_results:
        critique_section = "\n\n".join(
            f"### {res.spec.display_name}\n{res.output}"
            for res in stage2_results
        )
    else:
        critique_section = "No Stage 2 cross-critiques were completed."

    return (
        "You are the Moderator synthesizing a 3-AI brainstorming roundtable into a final "
        "decision memo.\n"
        "Respond with clean Markdown only. Do not create, modify, or inspect files, "
        "do not run shell commands, and do not add preamble before the first heading.\n\n"
        f"{context}"
        "## Stage 1 Proposals\n\n"
        f"{proposals_block}\n\n"
        "## Stage 2 Cross-Critiques\n\n"
        f"{critique_section}\n\n"
        "Synthesize the strongest consensus using EXACTLY these five Markdown headings:\n\n"
        "## 1. Agreed Best Route (Consensus Blueprint)\n"
        "Concrete architecture, stack/approach, core components, and MVP scope.\n\n"
        "## 2. Scrapped Ideas & Why\n"
        "Ideas proposed or discussed that were rejected or cut, with concise reasoning.\n\n"
        "## 3. Human Intervention Needed\n"
        "Creative, budget, legal/policy, or product decisions only the user can make.\n\n"
        "## 4. Next Actionable Prompt\n"
        "One ready-to-paste starter prompt inside a fenced text/markdown block that the user "
        "can give to a coding agent to start building immediately.\n\n"
        f"{STATE_HEADING}\n"
        "The only long-term memory carried into future turns, so it must be cumulative: "
        "merge any existing agreed state above with this turn's outcome. Keep every "
        "decision and scrapped idea that still holds, and replace those this turn changed. "
        "Use terse bullets (aim for under 300 words) under these subheadings: "
        "### Project, ### Agreed Decisions, ### Scrapped Ideas & Why, ### Open Questions.\n"
    )


def consensus_sections(body: str, first: int, stop: int) -> str:
    """Return numbered sections first..stop-1, or the whole body if they aren't found."""
    start = re.search(rf"^##\s*{first}\.", body, re.MULTILINE)
    if not start:
        return body.strip()
    end = re.compile(rf"^##\s*{stop}\.", re.MULTILINE).search(body, start.end())
    return body[start.start() : end.start() if end else len(body)].strip()


def split_state(synthesis: str) -> tuple[str, str]:
    """Split moderator output into (consensus, state); state is '' if it was omitted."""
    matches = list(STATE_HEADING_PATTERN.finditer(synthesis))
    if not matches:
        return synthesis.strip(), ""
    last = matches[-1]
    return synthesis[: last.start()].strip(), synthesis[last.end() :].strip()


def merge_state_without_moderator(previous: str, request: str, consensus: str) -> str:
    """Carry decisions forward verbatim when no compressed state is available.

    Longer than a moderator-written state, but nothing is lost, and the next successful
    synthesis compresses it again.
    """
    parts = [previous or f"### Project\n{request.strip()}"]
    if consensus:
        outcome = consensus_sections(consensus, 1, 3)
        parts.append(re.sub(r"^## ", "### ", outcome, flags=re.MULTILINE))
    elif not previous:
        parts.append("### Agreed Decisions\n_None yet._")
    return "\n\n".join(parts)


def format_status_line(results: dict[str, ModelResult]) -> str:
    parts: list[str] = []
    for spec in MODELS:
        res = results.get(spec.key)
        if res is None:
            continue
        if res.ok:
            parts.append(f"{spec.display_name} ({res.elapsed_s:.1f}s)")
        else:
            parts.append(f"{spec.display_name} (failed)")
    return ", ".join(parts) if parts else "none"


def make_title(text: str) -> str:
    return slugify_topic(text, max_len=60).replace("-", " ").title()


def strip_markers(text: str) -> str:
    """Stop user or model text from being mistaken for our session-file markers."""
    return text.replace(MARKER_PREFIX, "<!-- ")


def render_state_block(state: str) -> str:
    return f"{STATE_START}\n{STATE_HEADING}\n\n{strip_markers(state)}\n{STATE_END}"


def render_turn(
    turn: int,
    request: str,
    consensus: str,
    stage1_map: dict[str, ModelResult],
    stage2_map: dict[str, ModelResult],
    moderator_label: str,
    synthesis_ok: bool,
    fast_mode: bool,
    created_at: datetime,
) -> str:
    """Render one turn. Only successful consensus is marked for reuse as memory."""
    mode_label = "Fast (Stage 1 + Synthesis)" if fast_mode else "Full (3-Stage Debate)"
    request_block = "\n".join(
        f"> {line}" if line else ">"
        for line in strip_markers(request.strip()).splitlines()
    )

    lines: list[str] = [
        f"# Turn {turn}: {make_title(request)}",
        "",
        f"- **Date:** {created_at.strftime('%Y-%m-%d %H:%M')}",
        f"- **Mode:** {mode_label}",
        f"- **Stage 1 Participants:** {format_status_line(stage1_map)}",
    ]
    if not fast_mode:
        stage2_status = format_status_line(stage2_map) if stage2_map else "skipped"
        lines.append(f"- **Stage 2 Participants:** {stage2_status}")
    lines.extend(
        [
            f"- **Moderator:** {moderator_label}",
            "",
            "## Idea" if turn == 1 else "## Follow-up",
            "",
            request_block,
            "",
        ]
    )
    marked = strip_markers(consensus.strip())
    lines.extend([CONSENSUS_START, marked, CONSENSUS_END] if synthesis_ok else [marked])
    lines.extend(
        [
            "",
            "---",
            "",
            "<details>",
            "<summary>Raw Debate Transcript</summary>",
            "",
            "### Stage 1: Initial Proposals",
            "",
        ]
    )

    for spec in MODELS:
        res = stage1_map.get(spec.key)
        if not res:
            continue
        lines.append(f"#### {spec.display_name}")
        lines.append("")
        lines.append(strip_markers(res.output if res.ok else f"_Failed: {res.error}_"))
        lines.append("")

    if not fast_mode and stage2_map:
        lines.append("### Stage 2: Cross-Critiques")
        lines.append("")
        for spec in MODELS:
            res = stage2_map.get(spec.key)
            if not res:
                continue
            lines.append(f"#### {spec.display_name}")
            lines.append("")
            lines.append(strip_markers(res.output if res.ok else f"_Failed: {res.error}_"))
            lines.append("")

    lines.extend(["</details>", ""])
    return f"{MARKER_PREFIX}turn:{turn} -->\n" + "\n".join(lines)


def extract_between(text: str, start: str, end: str) -> str:
    """Return the last start..end block in text, or ''."""
    begin = text.rfind(start)
    if begin == -1:
        return ""
    begin += len(start)
    stop = text.find(end, begin)
    return text[begin:stop].strip() if stop != -1 else ""


def save_session(session: Session) -> bool:
    """Refresh the state block and append unsaved turns, replacing the file atomically.

    On failure the turns stay queued in session.unsaved for the next attempt.
    """
    state_block = render_state_block(session.state)
    try:
        if session.path.exists():
            text = session.path.read_text(encoding="utf-8-sig")
            start = text.find(STATE_START)
            end = text.find(STATE_END, start)
            if start != -1 and end != -1:
                text = text[:start] + state_block + text[end + len(STATE_END) :]
            else:  # Transcript from before sessions existed: add state under the title.
                title, _, rest = text.partition("\n")
                text = f"{title}\n\n{state_block}\n{rest}"
        else:
            title = session.path.stem.split("_", 2)[-1].replace("-", " ").title()
            text = f"{REPORT_TITLE_PREFIX} {title}\n\n{state_block}\n"

        for turn_block in session.unsaved:
            text = f"{text.rstrip()}\n\n{turn_block}"

        session.path.parent.mkdir(parents=True, exist_ok=True)
        temp_path = session.path.with_name(session.path.name + ".tmp")
        temp_path.write_text(text, encoding="utf-8")
        os.replace(temp_path, session.path)
    except (OSError, UnicodeError) as exc:
        log(f"  ! Could not save {session.path}: {exc}")
        return False
    session.unsaved.clear()
    return True


def load_session(path: Path) -> Session:
    """Restore rolling memory from a saved transcript."""
    try:
        text = path.read_text(encoding="utf-8-sig")
    except (OSError, UnicodeError) as exc:
        raise SystemExit(f"Error: Could not read session '{path}': {exc}") from exc
    if not text.startswith(REPORT_TITLE_PREFIX):
        raise SystemExit(f"Error: '{path}' is not a roundtable transcript.")

    turn = max((int(n) for n in TURN_MARKER.findall(text)), default=0)
    if turn:
        state = extract_between(text, STATE_START, STATE_END)
        state = state.replace(STATE_HEADING, "", 1).strip()
        consensus = extract_between(text, CONSENSUS_START, CONSENSUS_END)
    else:  # Transcript from before sessions existed: one turn, no markers.
        report = text.split("\n---\n\n<details>", 1)[0]
        header, heading, rest = report.partition("\n## 1.")
        consensus = (heading + rest).strip()
        idea = re.sub(r"^> ?", "", header.partition("\n## Idea\n")[2], flags=re.MULTILINE)
        turn = 1
        state = merge_state_without_moderator("", idea, consensus) if consensus else ""
    if not state:
        raise SystemExit(f"Error: No saved discussion state found in '{path}'.")
    return Session(path=path, state=state, consensus=consensus, turn=turn)


def find_latest_session(output_dir: Path) -> Path:
    """Return the most recently updated roundtable transcript in output_dir."""
    candidates = output_dir.glob("*.md") if output_dir.is_dir() else []
    for path in sorted(candidates, key=lambda p: p.stat().st_mtime, reverse=True):
        try:
            with path.open(encoding="utf-8-sig", errors="replace") as handle:
                if handle.readline().startswith(REPORT_TITLE_PREFIX):
                    return path
        except OSError:
            continue
    raise SystemExit(f"Error: No saved sessions found in '{output_dir}'.")


def resolve_session_path(value: str, output_dir: Path) -> Path:
    """Accept a path, or a bare file name inside output_dir."""
    for path in (Path(value), output_dir / value):
        if path.is_file():
            return path
    raise SystemExit(f"Error: Session file not found: {value}")


def build_fallback_synthesis(moderator_errors: list[str]) -> str:
    error_bullets = "\n".join(f"- {err}" for err in moderator_errors)
    return (
        "## 1. Agreed Best Route (Consensus Blueprint)\n\n"
        "_Automated synthesis could not be generated because all moderator CLIs failed._\n\n"
        f"{error_bullets}\n\n"
        "Review the raw proposals and critiques in the transcript below to pick the final route.\n\n"
        "## 2. Scrapped Ideas & Why\n\n"
        "_Pending manual review of the raw transcript below._\n\n"
        "## 3. Human Intervention Needed\n\n"
        "- Restore access to `claude` or `agy`, or synthesize the raw transcript manually.\n\n"
        "## 4. Next Actionable Prompt\n\n"
        "```text\n"
        "Summarize the raw roundtable transcript above into: (1) agreed best route, "
        "(2) scrapped ideas and why, (3) open human decisions, and (4) a starter build prompt.\n"
        "```"
    )


def synthesize_report(
    context: str,
    stage1_ok: list[ModelResult],
    stage2_ok: list[ModelResult],
    fast_mode: bool,
    timeout: int,
) -> tuple[str, str, bool]:
    """Run moderator synthesis (claude -p, fallback to agy -p).

    Returns (markdown_body, moderator_label, succeeded).
    """
    prompt = build_stage3_prompt(context, stage1_ok, stage2_ok, fast_mode)
    errors: list[str] = []

    for index, mod_key in enumerate(MODERATOR_ORDER):
        spec = MODEL_BY_KEY[mod_key]
        if index == 0:
            log(f"[3/3] Synthesizing consensus report with {spec.display_name}...")
        else:
            log(f"  ! Falling back to {spec.display_name} for synthesis...")

        res = run_model_cli(spec, prompt, timeout)
        if res.ok:
            log(f"  + {spec.display_name} synthesized report ({res.elapsed_s:.1f}s)")
            return res.output, f"{spec.display_name} ({spec.binary})", True

        err_msg = f"{spec.display_name}: {res.error}"
        errors.append(err_msg)
        log(f"  ! {spec.display_name} synthesis failed: {res.error}")

    return build_fallback_synthesis(errors), "None (fallback transcript saved)", False


def load_request(args: argparse.Namespace) -> str:
    """Resolve the idea or follow-up text from the positional argument or --file."""
    if args.file:
        path = Path(args.file)
        if not path.is_file():
            raise SystemExit(f"Error: File not found: {path}")
        try:
            content = path.read_text(encoding="utf-8-sig").strip()
        except OSError as exc:
            raise SystemExit(f"Error: Could not read file '{path}': {exc}") from exc
        if not content:
            raise SystemExit(f"Error: File '{path}' is empty.")
        return content

    idea = (args.idea or "").strip()
    if not idea:
        raise SystemExit("Error: Idea text cannot be empty.")
    return idea


def run_dry_run(request: str, args: argparse.Namespace, session: Session) -> int:
    """Validate CLI discovery, prompts, and session file without running any model."""
    log("[dry-run] Validating roundtable configuration (no AI CLIs will be invoked)...")
    log(f"  Mode: {'fast (Stage 1 + Synthesis)' if args.fast else 'full (3-stage debate)'}")
    log(f"  Timeout per CLI call: {args.timeout}s")
    log(f"  Session file: {format_report_path_for_display(session.path)}")
    if session.turn:
        log(f"  Resuming: {session.turn} turn(s) saved, next is turn {session.turn + 1}")
        log(f"  Agreed state: {len(session.state)} chars")
    if request:
        log(f"  Prompt length: {len(request)} chars ({len(request.split())} words)")
    else:
        log("  Prompt: none given; would ask for a follow-up interactively")
    log("  Model CLIs:")
    for spec in MODELS:
        found = shutil.which(spec.binary)
        status = f"found ({found})" if found else "NOT FOUND on PATH"
        log(f"    - {spec.display_name}: `{spec.display_command()}` -> {status}")

    mod_chain = " -> ".join(MODEL_BY_KEY[k].display_name for k in MODERATOR_ORDER)
    log(f"  Moderator fallback chain: {mod_chain}")
    stage1_prompt = build_stage1_prompt(build_context(request, session))
    log(f"  Stage 1 prompt size: {len(stage1_prompt)} chars")
    log("[dry-run] OK — ready to run.")
    return 0


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="roundtable.py",
        description=(
            "Orchestrate a parallel 3-AI brainstorming debate using locally installed "
            "terminal CLIs (claude, codex, and agy)."
        ),
        epilog=(
            "Examples:\n"
            '  python3 roundtable.py "Build a local-first habit tracker CLI"\n'
            "  python3 roundtable.py --file idea.md\n"
            '  python3 roundtable.py --fast "Weekend co-op puzzle game in Godot"\n'
            "  python3 roundtable.py --continue\n"
            '  python3 roundtable.py --continue "Now add cloud sync"\n'
            "  python3 roundtable.py --session debates/2026-01-31_09-30_habit-tracker.md\n"
            '  python3 roundtable.py --dry-run "Test idea"'
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    source = parser.add_mutually_exclusive_group()
    source.add_argument(
        "idea",
        nargs="?",
        help="Idea to debate, or the next follow-up when resuming (quote strings with spaces).",
    )
    source.add_argument(
        "-f",
        "--file",
        metavar="PATH",
        help="Path to a text or Markdown file containing the idea or follow-up.",
    )
    resume = parser.add_mutually_exclusive_group()
    resume.add_argument(
        "-c",
        "--continue",
        dest="continue_latest",
        action="store_true",
        help="Resume the most recently updated session in the output directory.",
    )
    resume.add_argument(
        "-s",
        "--session",
        metavar="FILE",
        help="Resume a specific session file (a path, or a name in the output directory).",
    )
    parser.add_argument(
        "--fast",
        action="store_true",
        help="Run Stage 1 + Final Synthesis only (skips Stage 2 cross-critique).",
    )
    parser.add_argument(
        "--timeout",
        type=int,
        default=DEFAULT_TIMEOUT_SECONDS,
        metavar="SECONDS",
        help=f"Per-CLI timeout in seconds (default: {DEFAULT_TIMEOUT_SECONDS}).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        metavar="DIR",
        help=f"Directory for saved Markdown reports (default: ./{DEFAULT_OUTPUT_DIR}).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Check installed CLIs, prompts, and output filename without calling any model.",
    )
    args = parser.parse_args(argv)
    if args.timeout <= 0:
        parser.error("--timeout must be a positive integer.")
    resuming = args.continue_latest or args.session is not None
    if not resuming and args.idea is None and args.file is None:
        parser.error("provide an idea or --file, or resume with --continue / --session.")
    return args


def run_turn(request: str, session: Session, args: argparse.Namespace) -> bool:
    """Run one full debate turn, then update memory and the session file."""
    now = datetime.now()
    context = build_context(request, session)

    # Stage 1: Parallel independent proposals
    names = ", ".join(spec.display_name for spec in MODELS)
    log(f"[1/3] Running initial proposals ({names})...")
    stage1_prompt = build_stage1_prompt(context)
    stage1_map = run_parallel(list(MODELS), lambda _spec: stage1_prompt, args.timeout)
    stage1_ok = [stage1_map[spec.key] for spec in MODELS if stage1_map[spec.key].ok]

    if not stage1_ok:
        log("Error: All 3 models failed in Stage 1. Nothing was saved for this turn.")
        return False

    # Stage 2: Parallel cross-critique (skipped in --fast mode)
    stage2_map: dict[str, ModelResult] = {}
    stage2_ok: list[ModelResult] = []
    if args.fast:
        log("[2/3] Skipping cross-critique (--fast mode).")
    elif len(stage1_ok) < 2:
        log("[2/3] Skipping cross-critique (only 1 proposal succeeded).")
    else:
        available_specs = [
            spec for spec in MODELS if not stage1_map[spec.key].missing
        ]
        log(f"[2/3] Cross-critiquing {len(stage1_ok)} proposals...")
        stage2_prompt = build_stage2_prompt(context, stage1_ok)
        stage2_map = run_parallel(
            available_specs, lambda _spec: stage2_prompt, args.timeout
        )
        stage2_ok = [
            stage2_map[spec.key]
            for spec in available_specs
            if stage2_map[spec.key].ok
        ]

    # Stage 3: Moderator synthesis -> consensus + compressed state
    synthesis, moderator_label, synthesis_ok = synthesize_report(
        context=context,
        stage1_ok=stage1_ok,
        stage2_ok=stage2_ok,
        fast_mode=args.fast,
        timeout=args.timeout,
    )
    consensus, state = split_state(synthesis)
    if synthesis_ok:
        session.consensus = consensus
    session.state = state or merge_state_without_moderator(
        session.state, request, consensus if synthesis_ok else ""
    )
    session.turn += 1
    session.unsaved.append(
        render_turn(
            turn=session.turn,
            request=request,
            consensus=consensus,
            stage1_map=stage1_map,
            stage2_map=stage2_map,
            moderator_label=moderator_label,
            synthesis_ok=synthesis_ok,
            fast_mode=args.fast,
            created_at=now,
        )
    )

    # Consensus, scrapped ideas, and human-intervention flags; the rest is in the file.
    log(f"\n{consensus_sections(consensus, 1, 4)}\n")
    saved = save_session(session)
    if saved:
        display_path = format_report_path_for_display(session.path)
        log(f"[3/3] Saved turn {session.turn} to {display_path}")
    return synthesis_ok and saved


def read_follow_up() -> str | None:
    """Ask for the next prompt. Returns None on exit, Ctrl+C, or end of input."""
    while True:
        try:
            text = input(f"\n{FOLLOW_UP_PROMPT}").strip()
        except (EOFError, KeyboardInterrupt):
            log("")
            return None
        if text.lower() in EXIT_WORDS:
            return None
        if text:
            return text


def main(argv: list[str] | None = None) -> int:
    # Model output may hold characters a redirected Windows stdout can't encode.
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="replace")

    args = parse_args(argv)
    has_request = args.idea is not None or args.file is not None
    request = load_request(args) if has_request else ""

    if args.continue_latest:
        session = load_session(find_latest_session(args.output_dir))
    elif args.session is not None:
        session = load_session(resolve_session_path(args.session, args.output_dir))
    else:
        session = Session(path=build_report_path(args.output_dir, request))

    if args.dry_run:
        return run_dry_run(request, args, session)

    display_path = format_report_path_for_display(session.path)
    if session.turn:
        log(f"Resuming {display_path} ({session.turn} turn(s) so far)")
        if not request:
            log(f"\n{STATE_HEADING}\n\n{session.state}")

    ok = True
    next_request = request or read_follow_up()
    while next_request is not None:
        try:
            ok = run_turn(next_request, session, args)
        except KeyboardInterrupt:
            ok = False
            log("\nTurn cancelled.")
        if session.turn == 0:  # The opening debate failed, so there is nothing to follow up.
            return 1
        next_request = read_follow_up()

    if session.unsaved and not save_session(session):
        log(f"Error: {len(session.unsaved)} turn(s) could not be saved.")
        return 1
    log(f"Session saved to {display_path}. Resume it with --session, or --continue if latest.")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
