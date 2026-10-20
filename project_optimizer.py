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

IGNORE_DIRS = {
    ".git", ".venv", "venv", "__pycache__",
    "node_modules", ".idea", ".vscode"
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

    # Never push automated changes directly to main.
    branch = git("branch", "--show-current")
    if branch.returncode != 0:
        log("Could not determine the current branch.")
        return

    if branch.stdout.strip() == "main":
        log("Create and switch to the automation branch before running.")
        return

    files = get_project_files()
    if not files:
        log("No eligible project files found.")
        return

    # Keep the context bounded.
    project_context = "\n\n".join(
        f"--- FILE: {name} ---\n{content[:12000]}"
        for name, content in files[:12]
    )

    prompt = f"""
You are reviewing an existing student machine-learning project
for genuine, small, safe improvements.

Project files:
{project_context}

Suggest ONE useful improvement based on the actual files.
Prefer tests, documentation, input validation, or error handling.

Do not invent files, claim tests were run, or suggest cosmetic changes
made only to create a Git commit.

Respond with:
1. The improvement.
2. The reason it is useful.
3. The exact relative file to change.
4. The proposed change.

Do not implement the change yet.
"""

    try:
        proposal = ollama(prompt)
        log("AI improvement proposal:")
        log(proposal)
        log("No files changed. Review the proposal before implementation.")

    except requests.RequestException as error:
        log(f"Ollama request failed: {error}")


def main():
    log("Project Optimizer started.")
    log("This safe initial version only analyses and proposes improvements.")

    while True:
        check_project()
        log("Next check in one hour.")
        time.sleep(CHECK_INTERVAL)


if __name__ == "__main__":
    main()