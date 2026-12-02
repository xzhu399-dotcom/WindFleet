"""Ask the local Codex CLI for an independent read-only review of the shared project."""

import argparse
from datetime import datetime
from pathlib import Path
import shutil
import subprocess
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["design", "results"])
    parser.add_argument("--project", type=Path, default=Path.cwd(), help="Working root shared with Claude.")
    args = parser.parse_args()
    template_root = Path(__file__).resolve().parent
    root = args.project.resolve(strict=True)
    exe = shutil.which("codex")
    if not exe:
        parser.exit(2, "Codex CLI is not on PATH. Use the second-session prompt in prompts/CODEX_REVIEW.md.\n")
    directory = root / "review"
    directory.mkdir(exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    report = directory / f"codex-{args.stage}-{stamp}.md"
    prompt = (template_root / "prompts" / "CODEX_REVIEW.md").read_text(encoding="utf-8")
    request = f"Selected review stage: {args.stage}. Shared project root: {root}\n\n{prompt}"
    command = [exe, "exec", "--sandbox", "read-only", "--skip-git-repo-check", "-o", str(report), "-"]
    result = subprocess.run(command, cwd=root, input=request.encode("utf-8"), check=False)
    if result.returncode or not report.is_file() or not report.read_text(encoding="utf-8").strip():
        if report.exists():
            report.rename(report.with_suffix(".partial"))
        print("Codex did not complete the review. See the CLI output or open a second Codex session.", file=sys.stderr)
        return result.returncode or 1
    print(f"Independent review saved to {report}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
