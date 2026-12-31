#!/usr/bin/env python3
"""Zero-dependency CLI that orchestrates a 3-AI brainstorming roundtable.

Runs Claude (`claude -p`), Codex (`codex exec`), and Antigravity (`agy -p`)
in parallel across a 3-stage debate:
  1. Independent proposals (parallel)
  2. Cross-critique & voting (parallel, skipped with --fast)
  3. Final consensus synthesis (claude -p, fallback to agy -p)

Saves the resulting Markdown report to ./debates/YYYY-MM-DD_HH-MM_topic.md.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from datetime import datetime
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

    def build_command(self, prompt: str, resolved_binary: str | None = None) -> list[str]:
        exe = resolved_binary or self.binary
        return [exe, *self.args_builder(prompt)]

    def display_command(self) -> str:
        return " ".join([self.binary, *self.args_builder("<prompt>")])


@dataclass
class ModelResult:
    """Outcome of a single CLI invocation."""

    spec: ModelSpec
    ok: bool
    output: str = ""
    error: str = ""
    elapsed_s: float = 0.0
    missing: bool = False


MODELS: tuple[ModelSpec, ...] = (
    ModelSpec(
        key="claude",
        display_name="Claude",
        binary="claude",
        args_builder=lambda prompt: ["-p", prompt],
    ),
    ModelSpec(
        key="codex",
        display_name="Codex",
        binary="codex",
        args_builder=lambda prompt: ["exec", prompt],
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

    cmd = spec.build_command(prompt, resolved_binary=resolved)
    start = time.monotonic()
    try:
        completed = subprocess.run(
            cmd,
            stdin=subprocess.DEVNULL,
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


def build_stage1_prompt(idea: str) -> str:
    return (
        "You are participating in Stage 1 of a 3-AI technical brainstorming roundtable.\n"
        "Respond directly with your analysis only. Do not create, modify, or inspect files, "
        "and do not run shell commands.\n\n"
        "Project / Idea:\n"
        f"{idea}\n\n"
        "Provide a concise proposal (strictly under 300 words) with these exact headings:\n"
        "### Best Architecture / Approach\n"
        "### Key Trade-offs\n"
        "### Potential Pitfalls\n"
    )


def build_stage2_prompt(idea: str, stage1_results: list[ModelResult]) -> str:
    proposals_block = "\n\n".join(
        f"## Proposal from {res.spec.display_name}\n{res.output}"
        for res in stage1_results
    )
    return (
        "You are participating in Stage 2 (Cross-Critique) of a 3-AI brainstorming roundtable.\n"
        "Respond directly with your critique only. Do not create, modify, or inspect files, "
        "and do not run shell commands.\n\n"
        "Project / Idea:\n"
        f"{idea}\n\n"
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
    idea: str,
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
        "Project / Idea:\n"
        f"{idea}\n\n"
        "## Stage 1 Proposals\n\n"
        f"{proposals_block}\n\n"
        "## Stage 2 Cross-Critiques\n\n"
        f"{critique_section}\n\n"
        "Synthesize the strongest consensus using EXACTLY these four numbered Markdown headings:\n\n"
        "## 1. Agreed Best Route (Consensus Blueprint)\n"
        "Concrete architecture, stack/approach, core components, and MVP scope.\n\n"
        "## 2. Scrapped Ideas & Why\n"
        "Ideas proposed or discussed that were rejected or cut, with concise reasoning.\n\n"
        "## 3. Human Intervention Needed\n"
        "Creative, budget, legal/policy, or product decisions only the user can make.\n\n"
        "## 4. Next Actionable Prompt\n"
        "One ready-to-paste starter prompt inside a fenced text/markdown block that the user "
        "can give to a coding agent to start building immediately.\n"
    )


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


def render_report(
    idea: str,
    synthesis_body: str,
    stage1_map: dict[str, ModelResult],
    stage2_map: dict[str, ModelResult],
    moderator_label: str,
    fast_mode: bool,
    created_at: datetime,
) -> str:
    mode_label = "Fast (Stage 1 + Synthesis)" if fast_mode else "Full (3-Stage Debate)"
    title = slugify_topic(idea, max_len=60).replace("-", " ").title()
    idea_block = "\n".join(f"> {line}" if line else ">" for line in idea.strip().splitlines())

    lines: list[str] = [
        f"# Roundtable Report: {title}",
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
            "## Idea",
            "",
            idea_block,
            "",
            synthesis_body.strip(),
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
        lines.append(res.output if res.ok else f"_Failed: {res.error}_")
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
            lines.append(res.output if res.ok else f"_Failed: {res.error}_")
            lines.append("")

    lines.extend(["</details>", ""])
    return "\n".join(lines)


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
    idea: str,
    stage1_ok: list[ModelResult],
    stage2_ok: list[ModelResult],
    fast_mode: bool,
    timeout: int,
) -> tuple[str, str, bool]:
    """Run moderator synthesis (claude -p, fallback to agy -p).

    Returns (markdown_body, moderator_label, succeeded).
    """
    prompt = build_stage3_prompt(idea, stage1_ok, stage2_ok, fast_mode)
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


def load_idea(args: argparse.Namespace) -> str:
    """Resolve the idea text from either the positional argument or --file."""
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


def run_dry_run(idea: str, args: argparse.Namespace, output_path: Path) -> int:
    """Validate CLI discovery, debate plan, prompts, and output path without running models."""
    log("[dry-run] Validating roundtable configuration (no AI CLIs will be invoked)...")
    log(f"  Mode: {'fast (Stage 1 + Synthesis)' if args.fast else 'full (3-stage debate)'}")
    log(f"  Timeout per CLI call: {args.timeout}s")
    log(f"  Idea length: {len(idea)} chars ({len(idea.split())} words)")
    log(f"  Report path: {format_report_path_for_display(output_path)}")
    log("  Model CLIs:")
    for spec in MODELS:
        found = shutil.which(spec.binary)
        status = f"found ({found})" if found else "NOT FOUND on PATH"
        log(f"    - {spec.display_name}: `{spec.display_command()}` -> {status}")

    mod_chain = " -> ".join(MODEL_BY_KEY[k].display_name for k in MODERATOR_ORDER)
    log(f"  Moderator fallback chain: {mod_chain}")
    log(f"  Stage 1 prompt size: {len(build_stage1_prompt(idea))} chars")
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
            '  python3 roundtable.py --dry-run "Test idea"'
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument(
        "idea",
        nargs="?",
        help="Idea or problem statement to debate (quote strings with spaces).",
    )
    source.add_argument(
        "-f",
        "--file",
        metavar="PATH",
        help="Path to a text or Markdown file containing the idea.",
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
    return args


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    idea = load_idea(args)
    now = datetime.now()
    report_path = build_report_path(args.output_dir, idea, now=now)

    if args.dry_run:
        return run_dry_run(idea, args, report_path)

    # Stage 1: Parallel independent proposals
    names = ", ".join(spec.display_name for spec in MODELS)
    log(f"[1/3] Running initial proposals ({names})...")
    stage1_prompt = build_stage1_prompt(idea)
    stage1_map = run_parallel(list(MODELS), lambda _spec: stage1_prompt, args.timeout)
    stage1_ok = [stage1_map[spec.key] for spec in MODELS if stage1_map[spec.key].ok]

    if not stage1_ok:
        log("Error: All 3 models failed in Stage 1. Aborting debate.")
        return 1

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
        stage2_prompt = build_stage2_prompt(idea, stage1_ok)
        stage2_map = run_parallel(
            available_specs, lambda _spec: stage2_prompt, args.timeout
        )
        stage2_ok = [
            stage2_map[spec.key]
            for spec in available_specs
            if stage2_map[spec.key].ok
        ]

    # Stage 3: Moderator synthesis -> Markdown report
    synthesis_body, moderator_label, synthesis_ok = synthesize_report(
        idea=idea,
        stage1_ok=stage1_ok,
        stage2_ok=stage2_ok,
        fast_mode=args.fast,
        timeout=args.timeout,
    )

    report_content = render_report(
        idea=idea,
        synthesis_body=synthesis_body,
        stage1_map=stage1_map,
        stage2_map=stage2_map,
        moderator_label=moderator_label,
        fast_mode=args.fast,
        created_at=now,
    )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    report_path.write_text(report_content, encoding="utf-8")
    display_path = format_report_path_for_display(report_path)
    log(f"[3/3] Saved report to {display_path}")

    return 0 if synthesis_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
