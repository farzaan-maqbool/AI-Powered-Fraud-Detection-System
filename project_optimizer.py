import subprocess
import time
import requests
from pathlib import Path
from datetime import datetime

# Configuration
PROJECT_DIR = Path(__file__).resolve().parent
MODEL = "qwen2.5-coder:7b"
BRANCH = "automated-improvements"
CHECK_INTERVAL = 60 * 60  # 1 hour

OLLAMA_URL = "http://localhost:11434/api/generate"
REPORT_DIR = PROJECT_DIR / "optimizer_reports"
MAX_FILES = 12
MAX_FILE_CHARS = 12000

IGNORE_DIRS = {
    ".git", ".venv", "venv", "__pycache__",
    "node_modules", ".idea", ".vscode","optimizer_reports"
}

IGNORE_FILES = {
    "project_optimizer.py",
    ".env",
    "counter.txt"
}


def git(*args):
    """Run a Git command in the project directory."""
    return subprocess.run(
        ["git", *args],
        cwd=PROJECT_DIR,
        capture_output=True,
        text=True,
        timeout=60
    )


def log(message):
    print(f"[{datetime.now():%Y-%m-%d %H:%M:%S}] {message}", flush=True)


def get_project_files():
    """Collect small text files for AI analysis."""
    files = []

    for path in PROJECT_DIR.rglob("*"):
        if not path.is_file():
            continue

        relative = path.relative_to(PROJECT_DIR)

        if any(part in IGNORE_DIRS for part in relative.parts):
            continue

        if path.name in IGNORE_FILES:
            continue

        if path.suffix.lower() not in {".py", ".md", ".txt"}:
            continue

        try:
            if path.stat().st_size > 100_000:
                continue

            content = path.read_text(encoding="utf-8")
            files.append((str(relative), content))
        except (OSError, UnicodeError):
            continue

    return files


def ollama(prompt):
    """Ask the local AI model for an improvement proposal."""
    response = requests.post(
        OLLAMA_URL,
        json={
            "model": MODEL,
            "prompt": prompt,
            "stream": False
        },
        timeout=300
    )
    response.raise_for_status()
    return response.json()["response"]


def check_project():
    log("Checking project...")

    status = git("status", "--porcelain")
    if status.returncode != 0:
        log("Could not inspect Git status.")
        return

    if status.stdout.strip():
        log("Uncommitted changes detected. Skipping to protect your work.")
        return

    branch = git("branch", "--show-current")
    if branch.returncode != 0:
        log("Could not determine the current branch.")
        return

    if branch.stdout.strip() != BRANCH:
        log(f"Switch to '{BRANCH}' before running the review.")
        return

    files = get_project_files()

    if not files:
        log("No eligible project files found.")
        return

    project_context = "\n\n".join(
        f"--- FILE: {name} ---\n{content[:MAX_FILE_CHARS]}"
        for name, content in files[:MAX_FILES]
    )

    prompt = f"""
You are a careful code reviewer for a student AI financial fraud
detection project.

Review only the supplied source files.

Identify up to three genuine improvements related to:
- correctness and reliability
- input validation and error handling
- machine-learning evaluation
- security
- testing or documentation

Do not invent project features or claim tests were run.
Avoid cosmetic changes and unnecessary refactoring.
Do not expose secrets or reproduce credentials.

For each finding, explain:
1. The issue and the evidence in the supplied code.
2. Why it matters.
3. The relevant relative file path.
4. A specific recommended improvement.
5. A suggested test or verification step.

If you cannot identify a meaningful improvement, say so.

PROJECT FILES:
{project_context}
"""

    try:
        proposal = ollama(prompt)

        REPORT_DIR.mkdir(parents=True, exist_ok=True)

        timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
        report_path = REPORT_DIR / f"review_{timestamp}.md"

        report = f"""# Project Code Review

- **Date:** {datetime.now():%Y-%m-%d %H:%M:%S}
- **Branch:** {branch.stdout.strip()}
- **Model:** {MODEL}

## AI Review

{proposal}

## Safety

This report contains recommendations only.
No application source files were modified.
No Git commit or push was performed automatically.
"""

        report_path.write_text(report, encoding="utf-8")

        log(f"Review report saved: {report_path.relative_to(PROJECT_DIR)}")
        log("AI review:")
        log(proposal)
        log("No application source files were changed.")

    except requests.RequestException as error:
        log(f"Ollama request failed: {error}")
    except OSError as error:
        log(f"Could not save the review report: {error}")


def main():
    log("Project Optimizer started.")
    log("This safe initial version only analyses and proposes improvements.")

    while True:
        check_project()
        log("Next check in one hour.")
        time.sleep(CHECK_INTERVAL)


if __name__ == "__main__":
    main()