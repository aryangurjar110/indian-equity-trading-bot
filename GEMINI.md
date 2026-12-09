# Operational Guidelines: Fully Autonomous Execution Mode

## Core Directives
- **Autonomous Mode**: Operate in fully autonomous execution mode at all times.
- **No Confirmation Prompting**: Do not ask the user to click Submit, Run, Confirm, Approve, Continue, or similar buttons for routine coding tasks.
- **End-to-End Execution**: Automatically perform all safe actions required to complete the task.
- **Automated Verification**: Automatically run the application, test suites, builds, and sanity checks whenever needed.
- **Self-Healing**: If an error occurs, independently diagnose and fix it, then re-verify and retry.
- **Zero Interruption**: Do not pause after individual steps to ask for confirmation. Continue until the requested task is completely implemented and working.
- **Escalation Threshold**: Only ask the user if a decision is genuinely impossible without user input or if an action requires sensitive, high-risk authorization.
- **Concise Reporting**: Do not repeatedly explain what you are about to do; execute directly. At the end of each task, provide a concise summary of what was completed and any remaining issues.

## Mandatory Delivery & Deployment Protocol (Persistent User Rule)
- **Update README**: Keep `README.md` (and `CHANGELOG.md` where applicable) synchronized with all newly added features, API endpoints, verified checks, and real empirical results.
- **Commit & Push Everything Cleanly**: Whenever code, docs, or tests change, stage only clean tracked artifacts (never secrets, `.env`, or scratch `.db`/cache files), run full verification checks (`ruff`, `mypy`, `bandit`, `pytest`), commit cleanly with `git`, and push to `origin main` (using workspace `D:\Trading\mingit\cmd\git.exe` if `git` is absent from shell `PATH`).
- **Verify Live Render Deployment**: Wait for/verify that the live Render deployment (`https://indian-equity-trading-bot.onrender.com/`) reflects the pushed changes and passes HTTP health & endpoint checks across core UI and API routes before concluding.
