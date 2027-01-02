"""The `just-build-it` command.

    just-build-it                      start a new project and open the dashboard
    just-build-it --repo PATH          build new features in an existing repository
    just-build-it status [RUN_DIR]     print the state of a running dashboard as JSON
    just-build-it send TYPE [JSON]     send one protocol command to a running dashboard

The CLI starts the dashboard, prints verified links, and then shows the control menu.
The menu stops the run with one of four modes. The CLI is a protocol client like the
browser: it sends `run.stop` through the same command endpoint.
"""

from __future__ import annotations

import argparse
import getpass
import json
import os
import re
import signal
import subprocess
import sys
import threading
import time
from datetime import datetime, timezone
from pathlib import Path

from . import __version__, metrics, netinfo, open_files, protocol, worktrees as wt
from .planner import slug
from .protocol import sent_pause
from .client import Client, ClientError, Control
from .engine import Engine
from .server import App, Auth, Server
from .store import Store, now

HOME = Path(os.environ.get("JBI_HOME", Path.home() / ".just-build-it"))
STOP_MENU = (
    ("1", "quit", "Quit now. Agents stop at once; unsaved work can be lost."),
    ("2", "standdown", "Stand down. Agents save work in progress to their branches, then stop."),
    ("3", "finish", "Finish assigned tasks, then stop. No new task starts."),
    ("4", "kill", "Kill. End this process and every process it started, immediately."),
)
BOLD, DIM, GREEN, CYAN, RESET = ("\033[1m", "\033[2m", "\033[32m", "\033[36m", "\033[0m") \
    if sys.stdout.isatty() and not os.environ.get("NO_COLOR") else ("",) * 5


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(prog="just-build-it", description="Build software end to end.")
    parser.add_argument("--version", action="version", version=f"just-build-it {__version__}")
    sub = parser.add_subparsers(dest="command")

    start = parser
    start.add_argument("--repo", type=Path, help="an existing git repository to add features to")
    start.add_argument("--dag", type=Path, help="a typed task DAG file (.json or restricted YAML)")
    start.add_argument("--start", action="store_true", help="start execution immediately after loading the DAG")
    start.add_argument("--name", default="new-app", help="the working name of a new project")
    start.add_argument("--port", type=int, default=0, help="the dashboard port (default: a free port)")
    start.add_argument("--max-sessions", type=int, default=3, help="agents that run at the same time")
    start.add_argument("--lanes", type=int, default=0, help="legacy parallelism field; CI owns its own queue")
    start.add_argument("--base", default=None,
                       help="the branch every task branch is cut from. Default: main")
    start.add_argument("--branch", default=None,
                       help="the branch where verified work lands. Default: the --base branch")
    start.add_argument("--cascade", default=None,
                       help="'founder', comma-separated provider/model entries, or a JSON list of "
                            "{provider, model} entries in failover order. When a model's subscription "
                            "usage is exhausted, JBI switches to the next rung and pauses when all "
                            "rungs are exhausted until limits refresh. A morph model is refused.")
    start.add_argument("--ci-service", choices=("ci-conductor",), default="ci-conductor",
                       help="the only service that can merge a verified task")
    start.add_argument("--no-tailscale", action="store_true", help="listen on loopback only")
    start.add_argument("--provider", default="agy", choices=("agy", "glm", "openai-compatible", "claude", "codex"),
                       help="the provider that dispatches agent stages. Default agy: the standing order of "
                            "2026-11-13 puts no Claude model in any subagent. Name claude only when the "
                            "founder asks for it for this run.")
    start.add_argument("--offline", action="store_true", help="use the offline simulator for every model")
    start.add_argument("--dry-run", action="store_true",
                       help="rehearse the whole pipeline without touching the repo, the CI service or "
                            "the train: every stage runs against the simulator and the landing path is "
                            "reported, never taken")
    start.add_argument("--preview", action="store_true",
                       help="serve the dry-run DAG preview UI showing waves, parallel tasks, "
                            "critical path and live ETAs")
    start.add_argument("--base-path", default="",
                       help="mount the dashboard under a URL prefix, such as /jbi/preview, when a "
                            "reverse proxy forwards it. The prefix is stripped before routing, so "
                            "the page's relative links keep working.")
    start.add_argument("--publish-preview", action="store_true",
                       help="answer the read-only preview and health routes without a browser "
                            "session, so a proxy that holds its own authentication can forward "
                            "them. Every other route still needs a session or the machine token.")
    start.add_argument("--registry", type=Path, default=None,
                       help="write a small JSON record of this run (port, base path, DAG, run id) "
                            "so another service can find the preview. Defaults to "
                            "~/.just-build-it/preview.json for a preview run.")
    start.add_argument("--open", action="store_true", help="open the dashboard in the default browser")
    start.add_argument("--no-menu", action="store_true", help="do not show the interactive control menu")
    start.add_argument("--run-id", default=None,
                       help="name the new run directory (used by `jbi execute`). Default: r-<timestamp>")

    status = sub.add_parser("status", help="print human-readable status of running JBI instances (or JSON with --json)")
    status.add_argument("run_dir", nargs="?", default=None, help="optional run directory path, or 'all' for every live run")
    status.add_argument("--run-dir", dest="run_dir_opt", type=Path)
    status.add_argument("--all", dest="all_runs", action="store_true", help="inspect all running JBI instances on this machine")
    status.add_argument("--json", action="store_true", help="emit machine-readable JSON state document")
    summary_cmd = sub.add_parser("summary", help="print a concise progress, active-session, cascade, and pause summary")
    summary_cmd.add_argument("run_dir", nargs="?", type=Path)
    summary_cmd.add_argument("--run-dir", dest="run_dir_opt", type=Path)
    summary_cmd.add_argument("--json", action="store_true", help="emit machine-readable JSON")
    summary_cmd.add_argument("-w", "--watch", action="store_true", help="open the live auto-updating TUI")
    summary_cmd.add_argument("--interval", type=float, default=2.0, help="TUI refresh interval in seconds (default: 2)")
    watch_cmd = sub.add_parser("watch", help="open a live auto-updating terminal UI for a running JBI build")
    watch_cmd.add_argument("run_dir", nargs="?", type=Path)
    watch_cmd.add_argument("--run-dir", dest="run_dir_opt", type=Path)
    watch_cmd.add_argument("--interval", type=float, default=2.0, help="refresh interval in seconds (default: 2)")
    watch_cmd.add_argument("--once", action="store_true", help="render one TUI frame and exit")
    watch_cmd.add_argument("--no-color", action="store_true", help="disable ANSI color escapes")
    blockers_cmd = sub.add_parser("blockers", help="list open requests, paused/failed tasks, lease conflicts, and quota pauses")
    blockers_cmd.add_argument("run_dir", nargs="?", type=Path)
    blockers_cmd.add_argument("--run-dir", dest="run_dir_opt", type=Path)
    blockers_cmd.add_argument("--json", action="store_true", help="emit machine-readable JSON")
    task_cmd = sub.add_parser("task", help="inspect one task's status, stages, findings, requests, and latest log")
    task_cmd.add_argument("task_id", help="task identifier")
    task_cmd.add_argument("run_dir", nargs="?", type=Path)
    task_cmd.add_argument("--run-dir", dest="run_dir_opt", type=Path)
    task_cmd.add_argument("--tail", type=int, default=15, help="lines to show from the task's latest session log (default: 15)")
    task_cmd.add_argument("--json", action="store_true", help="emit machine-readable JSON")
    pause_cmd = sub.add_parser("pause", help="pause one task, or 'all' to pause all running tasks across live JBI instances immediately")
    pause_cmd.add_argument("task_id", nargs="?", default=None, help="task identifier, or 'all'")
    pause_cmd.add_argument("--all", dest="all_runs", action="store_true", help="pause all running JBI instances on this machine")
    pause_cmd.add_argument("--force", "--hard", dest="force", action="store_true",
                           help="with 'pause all', interrupt active sessions (SIGINT) and commit WIP instead of SIGSTOP suspend")
    pause_cmd.add_argument("--run-dir", type=Path)
    pause_cmd.add_argument("--reason", default=None, help="why the task pauses; `jbi blockers` prints it")
    pause_cmd.add_argument("--sender", default=None, help="the session that pauses the task (default: cli)")
    pause_cmd.add_argument("--json", action="store_true", help="emit machine-readable JSON")
    unpause_cmd = sub.add_parser("unpause", help="resume a paused task")
    unpause_cmd.add_argument("task_id", help="task identifier")
    unpause_cmd.add_argument("--resume-after", dest="resume_after", default=None, help="optional stage name to resume after")
    unpause_cmd.add_argument("--run-dir", type=Path)
    unpause_cmd.add_argument("--json", action="store_true", help="emit machine-readable JSON")
    retry_cmd = sub.add_parser("retry", help="retry a failed, paused, or blocked task")
    retry_cmd.add_argument("task_id", help="task identifier")
    retry_cmd.add_argument("--run-dir", type=Path)
    retry_cmd.add_argument("--json", action="store_true", help="emit machine-readable JSON")
    skip_cmd = sub.add_parser("skip", help="skip a task and block its dependents")
    skip_cmd.add_argument("task_id", help="task identifier")
    skip_cmd.add_argument("--run-dir", type=Path)
    skip_cmd.add_argument("--json", action="store_true", help="emit machine-readable JSON")
    amend_cmd = sub.add_parser("amend", help="name the environment variables that a person must supply for a task")
    amend_cmd.add_argument("task_id", help="task identifier")
    amend_cmd.add_argument("--needs-env", dest="needs_env", required=True,
                           help="the full list of names, with commas. Never write a value")
    amend_cmd.add_argument("--reason", required=True, help="the ruling behind the change")
    amend_cmd.add_argument("--run-dir", type=Path)
    amend_cmd.add_argument("--json", action="store_true", help="emit machine-readable JSON")
    answer_cmd = sub.add_parser("answer", help="answer an open request")
    answer_cmd.add_argument("request_id", help="open request identifier")
    answer_cmd.add_argument("answer", help="one of the options of the request, or free text as guidance for the next attempt")
    answer_cmd.add_argument("--run-dir", type=Path)
    answer_cmd.add_argument("--sender", default=None, help="the session that answers (default: cli)")
    for cmd in (answer_cmd, amend_cmd):
        cmd.add_argument("--confirmed-by", dest="confirmed_by", default=None, help="needs-input: who confirmed the act of the person")
        cmd.add_argument("--founder-words", dest="founder_words", default=None,
                         help="needs-input: the words of the founder. JBI does not store them. Never write a value")
        cmd.add_argument("--card", default=None, help="needs-input: the id of the answered board card")
    answer_cmd.add_argument("--json", action="store_true", help="emit machine-readable JSON")
    links = sub.add_parser("links", help="print fresh one-time sign-in links for a running dashboard")
    links.add_argument("run_dir", nargs="?", type=Path)
    fleet = sub.add_parser(
        "fleet", help="print internal sessions, tasks, leases, CI, messages, and costs; show or change the order of work",
        description="With no action, print the tracking record of one run. The default order of work of all live runs "
                    "is the number of open tasks that depend on a task. 'prioritize' puts tasks or whole runs first, "
                    "together with each task that they wait for. It changes the order only: it stops no session and "
                    "passes no dependency, cap, review or request.")
    fleet.add_argument("view", nargs="?", choices=("rank", "prioritize", "unprioritize"),
                       help="'rank' lists the open tasks of all live runs in the order of work")
    fleet.add_argument("targets", nargs="*", metavar="task | run:task | run",
                       help="for 'prioritize' and 'unprioritize'; the order of the arguments is the order of priority")
    fleet.add_argument("--reason", help="with 'prioritize': why (required)")
    fleet.add_argument("--by", help="with 'prioritize': who gives the order (default: the user name)")
    fleet.add_argument("--top", action="store_true", help="with 'prioritize': before the present priorities, not after")
    fleet.add_argument("--all", action="store_true", help="with 'unprioritize': remove each priority")
    fleet.add_argument("--json", action="store_true", help="with an action, emit machine-readable JSON")
    fleet.add_argument("--run-dir", type=Path)
    fleet.add_argument("--offline", action="store_true", help="read the SQLite record directly")
    hold = sub.add_parser(
        "service-hold", help="stop new service starts of all runs on this host until an end time",
        description="Running services and agents continue. A task that needs a service waits, shows the reason, counts "
                    "no attempt and holds no file. The hold ends at its end time, also when nobody clears it.")
    hold.add_argument("action", choices=("set", "show", "clear"))
    hold.add_argument("--reason", help="with 'set': why (required)")
    hold.add_argument("--until", help="with 'set': the end (required), for example '20m' or an ISO-8601 time; at most 2 hours")
    hold.add_argument("--by", help="the owner (default: the user name). 'clear' with --by leaves a hold of another owner")
    hold.add_argument("--json", action="store_true", help="emit machine-readable JSON")
    send = sub.add_parser("send", help="send one protocol command or agent message")
    send.add_argument("type", nargs="?", help="protocol command type")
    send.add_argument("payload", nargs="?", default="{}")
    send.add_argument("--run-dir", type=Path)
    send.add_argument("--agent", help="target an agent session; use 'all' for every session")
    send.add_argument("--all", action="store_true", help="send to every session")
    send.add_argument("--text", help="message text for --agent or --all")
    model_cmd = sub.add_parser(
        "model",
        help="show or update the live models for a DAG (or all DAGs) seamlessly without losing work",
    )
    model_cmd.add_argument(
        "cascade",
        nargs="*",
        help="[set|only|show] and 'founder', JSON list, or comma-separated provider/model entries (e.g. glm/anthropic-glm-5-4). "
             "Add @N to cap a lane at N sessions across all runs (e.g. claude/claude-opus-5-6@2)",
    )
    model_cmd.add_argument("--show", action="store_true", help="print the current live cascade and active models")
    model_cmd.add_argument("--role", default=None, help="comma-separated stage roles (e.g. review,security) to set a role-specific cascade; 'reviews' names every review role")
    model_cmd.add_argument("--only", action="store_true",
                           help="use ONLY the specified model(s): pause non-listed providers/lanes and stack implement-ahead work")
    model_cmd.add_argument("--until", dest="until", default=None,
                           help="with --only, auto-resume non-listed providers at this time (e.g. '2026-12-24 11:00 IST')")
    model_cmd.add_argument("--for", dest="duration", default=None,
                           help="with --only, relative pause duration for non-listed providers (e.g. '25h')")
    model_cmd.add_argument("--no-drain", dest="no_drain", action="store_true",
                           help="let currently running sessions on old models finish instead of migrating them immediately")
    model_cmd.add_argument("--keep-cooldowns", action="store_true", help="keep existing provider cooldowns on selected models")
    model_cmd.add_argument("--run", "-r", dest="run_spec", default=None,
                           help="target a specific live DAG by name, slug, run id, or path (e.g. calendar-zoom, wave8)")
    model_cmd.add_argument("--run-dir", type=Path, default=None, help="target one specific run directory")
    model_cmd.add_argument("--all", "-a", dest="all_runs", action="store_true",
                           help="apply across all live JBI instances on this machine")
    model_cmd.add_argument("--json", action="store_true", help="emit machine-readable JSON")
    provider_cmd = sub.add_parser(
        "provider",
        help="pause or resume a provider/model across live JBI runs with lossless session migration",
    )
    provider_cmd.add_argument("action", choices=("pause", "resume", "status"),
                              help="'pause', 'resume', or 'status'")
    provider_cmd.add_argument("target", nargs="?", default=None,
                              help="provider or provider/model lane (e.g. 'agy', 'glm', 'glm/anthropic-local-qwen4-35b-a3b')")
    provider_cmd.add_argument("--until", dest="until", default=None,
                              help="auto-resume time (e.g. '2026-12-24 11:00 IST', 'tomorrow 11am IST', '2026-12-24T11:00:00+05:30')")
    provider_cmd.add_argument("--for", dest="duration", default=None,
                              help="relative pause duration (e.g. '25h', '90m')")
    provider_cmd.add_argument("--reason", default=None, help="optional reason recorded in run state")
    provider_cmd.add_argument("--no-implement-ahead", dest="no_implement_ahead", action="store_true",
                              help="do not force implement_ahead=true when pausing a provider")
    provider_cmd.add_argument("--no-drain", dest="no_drain", action="store_true",
                              help="let in-flight sessions on the paused model finish instead of migrating them immediately")
    provider_cmd.add_argument("--run", "-r", dest="run_spec", default=None,
                              help="target a specific live DAG by name, slug, run id, or path (e.g. calendar-zoom, wave8)")
    provider_cmd.add_argument("--run-dir", dest="run_dir", type=Path, default=None,
                              help="target one specific run directory (default: all live JBI instances)")
    provider_cmd.add_argument("--all", "-a", dest="all_runs", action="store_true",
                              help="apply across all live JBI instances on this machine (default when --run/--run-dir is omitted)")
    provider_cmd.add_argument("--json", action="store_true", help="emit machine-readable JSON")
    resume = sub.add_parser("resume", help="reopen a stored run, or 'all' to resume all paused live JBI instances immediately")
    resume.add_argument("run_dir", nargs="?", default=None, help="stored run directory, or 'all' for every live JBI instance")
    resume.add_argument("--run-dir", dest="run_dir_opt", type=Path, help="target one specific live run when using 'resume all'")
    resume.add_argument("--include-user", action="store_true", help="with 'resume all', also unpause tasks that a pause command stopped")
    resume.add_argument("--json", action="store_true", help="with 'resume all', emit machine-readable JSON")
    resume.add_argument("--port", type=int, default=0, help="the dashboard port (default: a free port)")
    resume.add_argument("--cascade", default=None,
                        help="replace provider_cascade before resuming ('founder', JSON list, or provider/model entries)")
    recover = sub.add_parser("recover", help="reclaim orphans, re-probe models, re-sync CI, then resume a stored run")
    recover.add_argument("run_dir", nargs="?", type=Path)
    recover.add_argument("--port", type=int, default=0, help="the dashboard port (default: a free port)")
    recover.add_argument("--cascade", default=None,
                         help="replace provider_cascade before resuming ('founder', JSON list, or provider/model entries)")
    resume.add_argument("--ci-service", choices=("ci-conductor",), default=None,
                        help="the only service that can merge a verified task")
    resume.add_argument("--no-tailscale", action="store_true", help="listen on loopback only")
    resume.add_argument("--offline", action="store_true", help="use the offline simulator for every model")
    resume.add_argument("--open", action="store_true", help="open the dashboard in the default browser")
    resume.add_argument("--no-menu", action="store_true", help="do not show the interactive control menu")
    resume.add_argument("--if-exists", action="store_true", help="exit 0 cleanly when no stored run exists")
    from . import dag_lint, gc as gc_mod, group as group_mod, spec_cli, walkthrough
    group_mod.add_parsers(sub)
    dag_lint.add_parser(sub)
    spec_cli.add_parser(sub)
    walkthrough.add_parser(sub)
    gc_mod.add_parser(sub)
    metrics_cmd = sub.add_parser("metrics", help="show lifecycle timings, iterations, and issue counts for a run")
    metrics_cmd.add_argument("run_dir", nargs="?", type=Path)
    metrics_cmd.add_argument("--task", default=None, help="inspect one task id")
    metrics_cmd.add_argument("--json", action="store_true")
    metrics_cmd.add_argument("--write", action="store_true", help="persist summary to <run_dir>/metrics/summary.json")
    budget = sub.add_parser("budget", help="set or show one CPU and memory budget for a whole process tree")
    budget_sub = budget.add_subparsers(dest="budget_command")
    budget_set = budget_sub.add_parser("set", help="set the budget on a process and its whole tree")
    budget_set.add_argument("pid", type=int)
    budget_set.add_argument("--cpus", type=float, required=True)
    budget_set.add_argument("--mem-gib", type=float, required=True)
    budget_mode = budget_set.add_mutually_exclusive_group()
    budget_mode.add_argument("--graceful", dest="graceful", action="store_true",
                             help="lower the ceiling and let work finish (default)")
    budget_mode.add_argument("--force", dest="force", action="store_true",
                             help="apply now and kill the tree's own processes until it fits")
    budget_set.add_argument("--deadline-s", dest="deadline_s", type=float, default=30.0,
                            help="the graceful deadline in seconds (default: 30)")
    budget_show = budget_sub.add_parser("show", help="print the kernel account of a tree")
    budget_show.add_argument("pid", type=int)
    return parser.parse_args(argv)


def default_lanes() -> int:
    return max(1, min(4, (os.cpu_count() or 4) // 4))


def merge_branch_sources(flag_base: str | None, flag_branch: str | None,
                         dag: dict | None) -> tuple[str | None, str | None]:
    """The branch flags of one start. The flags outrank the DAG; the DAG outranks the defaults."""
    doc = dag or {}
    base = (flag_base or str(doc.get("base") or "").strip() or "").strip() or None
    branch = (flag_branch or str(doc.get("branch") or "").strip() or "").strip() or None
    return base, branch


def apply_branch_flags(store: Store, repo: Path | None, base: str | None,
                       branch: str | None, *, dry_run: bool = False) -> None:
    """Validate --base and --branch at start, then store them for the runtime.

    A refusal happens here, before any agent runs. A --base that names no branch is a
    named refusal: task branches would cut from nothing. A commit SHA as --base or as
    --branch is refused, with the flag named, because `fast_forward_main` needs a
    branch to advance. A --branch that names a tag or another non-branch ref is
    refused for the same reason. A --branch that names no branch is created from
    --base, and the start log says so. Under --dry-run the repository is never
    touched: a missing --branch is a `branch_missing` refusal instead. An empty
    --branch means the landing branch is the --base branch.
    """
    from .store import Changes
    base = (base or "").strip()
    branch = (branch or "").strip()
    if not base and not branch:
        return
    for flag, name in (("--base", base), ("--branch", branch)):
        if name and re.fullmatch(r"[0-9a-fA-F]{40}|[0-9a-fA-F]{64}", name):
            raise SystemExit(f"branch_refused: {flag} must name a branch, not a commit: "
                             "fast_forward_main needs a branch to advance")
    base = base or wt.MAIN
    landing = branch or base
    if repo is not None:
        if wt.missing_branch(repo, base):
            raise SystemExit(f"base_missing: base branch {base!r} does not exist in {repo}; "
                             "every task branch would cut from nothing")
        if wt.missing_branch(repo, landing):
            if wt.head(repo, landing) is not None:
                raise SystemExit(f"branch_refused: --branch {landing!r} names a tag or another "
                                 "non-branch ref, not a branch: fast_forward_main needs a "
                                 "branch to advance")
            if dry_run:
                raise SystemExit(f"branch_missing: --branch {landing!r} does not exist in {repo}; "
                                 "a dry run never creates a branch")
            wt.ensure_branch(repo, landing, base)
            store.log("run", f"created branch {landing} from base {base}", etype="run.config")
    store.commit("run.config", Changes().set("bootstrap", "base_branch", base)
                 .set("bootstrap", "branch", landing), {})


def cascade_providers(cascade: str | None) -> set[str]:
    """Every distinct provider an explicit --cascade names.

    Accepts 'founder', JSON list, or comma-separated provider/model shorthand.
    Invalid specs return an empty set; `install_cascade` refuses the run for them later.
    """
    if not cascade:
        return set()
    from . import models
    try:
        entries = models.parse_cascade(cascade)
    except ValueError:
        return set()
    return {str(entry.get("provider")).strip().lower() for entry in entries
            if isinstance(entry, dict) and str(entry.get("provider") or "").strip()}


def _enable_cascade_accounts(store: Store, entries: list[dict], *, offline: bool = False) -> None:
    """Enable every catalog provider named by `entries`, unless the run is offline or dry-run."""
    if offline or store.read("/config/dry_run"):
        return
    from . import providers
    from .store import Changes
    known = providers.catalog()["providers"]
    changes = Changes()
    for entry in entries:
        if not isinstance(entry, dict):
            continue
        name = str(entry.get("provider") or "").strip().lower()
        if name not in known:
            continue
        account = store.read(f"/accounts/{name}") or providers.blank_account(name)
        if not account.get("enabled"):
            account = {**account, "enabled": True}
            changes.set("accounts", name, account)
    if changes:
        store.commit("account.status", changes, {})


def install_cascade(store: Store, cascade: str | None, *, offline: bool = False) -> None:
    """Store the run's cascade override in `provider_cascade`. 'founder' installs the founder order.

    The cascade is an ordered list of {provider, model} entries. `models.select` walks
    it before the account default. A morph model refuses at start: morph answers 401,
    and nothing in jbi may depend on it.
    """
    from . import models
    from .store import Changes
    try:
        entries = models.parse_cascade(cascade or "")
    except ValueError as error:
        raise SystemExit(str(error))
    store.commit("config", Changes().set("config", "provider_cascade", entries), {})
    _enable_cascade_accounts(store, entries, offline=offline)
    order = ", ".join(
        f"{entry['provider']}/{entry['model']}" if entry.get("model") else f"{entry['provider']} (by tier)"
        for entry in entries
    )
    store.log("config", f"Cascade installed: {order}", etype="run.config")


def make_completer(store: Store, *, offline: bool):
    """The planner's model access: the offline simulator, or the enabled provider accounts."""
    if offline:
        from .simulator import offline_completer
        return offline_completer()
    from .providers import DEBUG_LOG, completer
    return completer(lambda: store.snapshot()[1], debug_log=store.path.parent / DEBUG_LOG)


def latest_run_dir() -> Path:
    runs = sorted((HOME / "runs").glob("r-*"), key=lambda p: p.stat().st_mtime)
    if not runs:
        raise SystemExit("No run found. Start one with: just-build-it")
    return runs[-1]


def _implement_is_due(store: Store, tid: str, task: dict) -> bool:
    """True when the interrupted task owes an implement session.

    The recorded stage results are those of the last attempt. Without this test a restart during a
    fix read "implement passed", skipped the fix and reviewed the rejected commit again (2026-12-24)."""
    if task.get("stage") == "implement":
        return True
    own = [s for s in (store.read("/sessions") or {}).values()
           if isinstance(s, dict) and s.get("task") == tid and s.get("started")]
    last = max(own, key=lambda s: str(s["started"]), default=None)
    if last and last.get("role") == "implement" and last.get("status") != "ended":
        return True
    if task.get("stage") is None and task.get("resume_after") is None and task.get("findings"):
        # A retry clears the stage: a diagnosis or a person sent the task back with guidance. The base merge after
        # it moved the commit, so the test below missed it, and the guidance was never used (2026-12-27: W05-B7).
        return True
    commit = task.get("commit")
    return bool(commit) and task.get("resume_after") is None and any(
        s.get("status") == "failed" and s.get("reviewed_commit") == commit
        for s in (task.get("stages") or {}).values() if isinstance(s, dict))


def prepare_resume(store: Store, *, offline: bool = False) -> list[str]:
    """Reconcile stored task states so an interrupted run continues cleanly on reopen."""
    from . import resume as resume_mod
    from . import rigor
    from .store import Changes

    not_ours = resume_mod.why_not_ours(Path(store.path).parent)
    if not_ours:                    # a copy or a live run: end nothing, delete nothing, change no state
        raise SystemExit(f"jbi: {not_ours}.")
    _reclaim_orphans_on_resume(store, resume_mod)
    from . import worktrees as worktrees_mod
    for tree in worktrees_mod.clear_dead_locks(Path(store.path).parent / "worktrees", store.read("/run/target")):
        store.log("git", f"{tree}: removed the index lock that a stopped git command left", task=tree)
    cascade = store.read("/config/provider_cascade")
    if isinstance(cascade, list) and cascade:
        _enable_cascade_accounts(store, cascade, offline=offline)
    role_cascades = store.read("/config/role_cascades")
    if isinstance(role_cascades, dict):
        for entries in role_cascades.values():
            if isinstance(entries, list) and entries:
                _enable_cascade_accounts(store, entries, offline=offline)
    # A resumed run never seeds its accounts again, so a reviewer provider added to
    # data/models.json after the run started is enabled here (2026-11-28 review).
    from . import models as models_mod
    _enable_cascade_accounts(store, [{"provider": provider} for provider, _model
                                     in models_mod.reviewer_overrides().values()], offline=offline)

    changes = Changes()
    if store.read("/run/stopping") is not None:
        changes.replace("run", "stopping", None)
    if store.read("/run/busy") is not None:
        changes.replace("run", "busy", None)

    for sid, sess in (store.read("/sessions") or {}).items():
        if isinstance(sess, dict) and sess.get("status") == "running":
            changes.replace("sessions", sid, "status", "lost")
    fleet_db = Path(store.path).parent / "fleet.db"
    if fleet_db.is_file():
        from .tracking import Tracking
        tr = Tracking(fleet_db)
        try:
            for row in tr.fleet().get("sessions", []):
                if row.get("status") == "busy":
                    tr.mark_session_status(row["id"], "lost")
        except Exception:
            pass
        finally:
            tr.close()

    plan = store.read("/plan") or {}
    config = store.read("/config") or {"rigor": "high", "profile": "balanced"}
    tasks = plan.get("tasks") or {}
    resumed_tasks: list[str] = []

    # One-time carry of older user pauses (2026-11-30). A run paused before F3 has no
    # paused_by field, and its event log does not record who paused. The operator lists
    # those task ids in <run>/keep-paused.json before the restart; this resume marks each
    # listed paused task paused_by=user, then deletes the file, so it applies one time.
    keep_file = Path(store.path).parent / "keep-paused.json"
    keep: set[str] = set()
    if keep_file is not None and keep_file.is_file():
        try:
            keep = {str(t) for t in json.loads(keep_file.read_text(encoding="utf-8"))}
        except (OSError, ValueError, TypeError) as error:
            raise SystemExit(f"jbi: {keep_file} is unreadable: {error}") from error
    open_request_tasks = {
        str(req.get("task"))
        for req in (store.read("/requests") or {}).values()
        if isinstance(req, dict) and req.get("status") == "open" and req.get("task")
        and req.get("kind") != "needs-input"          # a parked task stays paused; its own request stays open
    }
    for tid in plan.get("order") or list(tasks):
        task = tasks.get(tid)
        if not isinstance(task, dict):
            continue
        status = task.get("status")
        if task.get("needs_input") and status in ("paused", "request") or (
                status == "paused" and task.get("paused_by") == "needs-input"):
            # A wait for input survives a restart. An older version of JBI gives such a task the status `request`.
            if status != "paused":
                changes.set("plan", "tasks", tid, "status", "paused")
            continue
        if tid in open_request_tasks and status != "merged":
            if status != "request":
                changes.set("plan", "tasks", tid, "status", "request")
            continue                          # an open operator request survives stand-down and restart
        if status == "paused" and tid in keep and task.get("paused_by") in (None, "run_pause"):
            changes.set("plan", "tasks", tid, "paused_by", "user")
            continue
        if status == "paused" and sent_pause(task.get("paused_by")):
            continue                          # an ordered pause survives a restart (F3)
        if status == "paused" and task.get("hold"):
            continue                          # a pending_deps hold waits for its outside task, also across a restart
        if status in ("running", "verifying", "queued", "merging", "paused"):
            resume_after = task.get("resume_after")
            if _implement_is_due(store, tid, task):
                resume_after = None
            elif resume_after is None:
                level, _ = rigor.effective(task, config)
                stages = task.get("stages") or {}
                last_passed: str | None = None
                for stage in rigor.pipeline(level):
                    if stage.role == "merge" or stage.name == task.get("stage"):
                        break                 # the stage in flight did not finish
                    if (stages.get(stage.name) or {}).get("status") == "passed":
                        last_passed = stage.name
                    else:
                        break
                resume_after = last_passed
            deps = task.get("deps") or []
            deps_met = all((tasks.get(d) or {}).get("status") == "merged" for d in deps)
            target_status = (
                "awaiting_review"
                if (deps_met and task.get("awaiting_review_commit") and status in ("verifying", "paused"))
                else ("ready" if deps_met else "blocked")
            )
            changes.set("plan", "tasks", tid, "status", target_status)
            changes.set("plan", "tasks", tid, "resume_after", resume_after)
            if deps_met:
                resumed_tasks.append(tid)
        elif status == "awaiting_review":
            deps = task.get("deps") or []
            if deps and not all((tasks.get(d) or {}).get("status") == "merged" for d in deps):
                changes.set("plan", "tasks", tid, "status", "blocked")
            else:
                resumed_tasks.append(tid)
        elif status == "ready":
            deps = task.get("deps") or []
            if deps and not all((tasks.get(d) or {}).get("status") == "merged" for d in deps):
                changes.set("plan", "tasks", tid, "status", "blocked")
        elif status == "blocked":
            deps = task.get("deps") or []
            if deps and all((tasks.get(d) or {}).get("status") == "merged" for d in deps):
                changes.set("plan", "tasks", tid, "status", "ready")
                resumed_tasks.append(tid)

    store.log("run", f"Run resumed ({len(resumed_tasks)} task(s) ready)"
              + (f"; kept paused by the operator list: {', '.join(sorted(keep))}" if keep else ""),
              extra=changes, etype="run.config")
    if keep_file is not None and keep_file.is_file():
        keep_file.unlink()                    # one time only: a later restart reads paused_by
    return resumed_tasks


def _refuse_resume_of_a_live_run(run_dir: Path) -> None:
    """Refuse to open a run whose owner can still be alive, and a copy of a run.

    A second supervisor on the same run marks every live session "lost" and
    re-admits running tasks for double dispatch. A copy of the folder is the same
    danger. `resume.why_not_ours` decides, and its text says what a person must do.
    """
    from .resume import why_not_ours
    why = why_not_ours(run_dir)
    if why:
        raise SystemExit(f"jbi: {why}.")


def _reclaim_orphans_on_resume(store: Store, resume_mod) -> None:
    """Reclaim orphans of a previous run before re-opening (REQUIREMENT-resume 2).

    Reads the snapshot once: the run id, the target repo, and any GATE job ids
    the run recorded. Records the report at `run_dir / "resume-record.json"`. A
    failure here is logged and never aborts the resume (2.5).
    """
    _revision, state = store.snapshot()
    run_section = (state or {}).get("run") or {}
    run_id = run_section.get("id")
    target = run_section.get("target")
    gate_ids = (state or {}).get("gate_jobs") or []
    run_dir = Path(store.path).parent
    try:
        report = resume_mod.orphaned(
            str(run_id) if run_id else run_dir.name,
            run_dir,
            target_repo=Path(target) if target else None,
            gate_ids=list(gate_ids) if isinstance(gate_ids, list) else [],
        )
        if report.refused:
            return                  # the jobs still run: keep their ids
        resume_mod.write_resume_record(run_dir, report)
        if isinstance(gate_ids, list) and gate_ids:
            # A stopped id leaves the state; a reused id can never be stopped by a later resume.
            kept = [str(item["id"]) for item in report.gate_jobs_kept if isinstance(item, dict)]
            from .store import Changes
            store.commit("services.gate", Changes().set("gate_jobs", kept), {"gate_jobs": len(kept)})
    except Exception as error:                          # never abort the resume (2.5)
        try:
            (run_dir / "resume-record.json").write_text(
                json.dumps({"error": f"{type(error).__name__}: {error}"}) + "\n")
        except OSError:
            pass


# ---- the run -------------------------------------------------------------------------

class Run:
    """One dashboard process: the store, the engine, the runtime and the listeners."""

    def __init__(self, args: argparse.Namespace, *, resume_dir: Path | None = None):
        self.args = args
        self.stopped = threading.Event()
        self.stop_requested = threading.Event()     # the first SIGINT or SIGTERM sets it
        self.stop_mode: str | None = None

        if resume_dir is not None:
            self.dir = Path(resume_dir).expanduser().resolve()
            if not (self.dir / "run.db").is_file():
                raise SystemExit(f"No stored run database at {self.dir / 'run.db'}.")
            _refuse_resume_of_a_live_run(self.dir)
            self.store = Store(self.dir / "run.db")
            self.run_id = str(self.store.read("/run/id") or self.dir.name)
            is_offline = bool(getattr(args, "offline", False))
            if is_offline:
                self._seed_accounts(True)
            if getattr(args, "cascade", None):
                install_cascade(self.store, args.cascade, offline=is_offline)
            prepare_resume(self.store, offline=is_offline)
        else:
            self.run_id = getattr(args, "run_id", None) or "r-" + datetime.now().strftime("%Y%m%d-%H%M%S")
            self.dir = HOME / "runs" / self.run_id
            self.dir.mkdir(parents=True, exist_ok=True)
            os.chmod(self.dir, 0o700)
            mode = "existing" if args.repo else "new"
            target = str(args.repo.expanduser().resolve()) if args.repo else str(Path.home() / slug(args.name, "app"))
            if args.repo and not (Path(target) / ".git").exists():
                raise SystemExit(f"{target} is not a git repository.")
            name = Path(target).name if args.repo else slug(args.name, "app")
            tmux = f"tmux -L jbi-{self.run_id} attach"
            initial = protocol.initial_state(self.run_id, now(), name=name, mode=mode, target=target,
                                             max_sessions=args.max_sessions, lanes=args.lanes or default_lanes(),
                                             tmux=tmux)
            self.store = Store(self.dir / "run.db", initial)
            self._seed_accounts(args.offline or getattr(args, "dry_run", False) or getattr(args, "preview", False),
                                agent_provider=getattr(args, "provider", "agy"),
                                cascade=getattr(args, "cascade", None))
            if getattr(args, "dry_run", False) or getattr(args, "preview", False):
                from .store import Changes as _Changes
                cfg_changes = _Changes()
                if getattr(args, "dry_run", False):
                    # A dry run rehearses the whole pipeline and never lands anything.
                    # The simulator answers every model, the CI service is the local
                    # lane, and the merge stage reports what it would do.
                    cfg_changes.set("config", "dry_run", True).set("config", "ci_service", "local")
                if getattr(args, "preview", False):
                    cfg_changes.set("config", "preview", True)
                self.store.commit("config", cfg_changes, {})
            # A DAG can name its own repository with a "repo" key, and its own
            # branches with "base" and "branch" keys. The flags outrank the DAG, the
            # DAG outranks the defaults. Resolve the paths here so the branch flags
            # validate against the repository the run targets.
            flag_repo = Path(target) if args.repo else None
            dag_doc: dict = {}
            if getattr(args, "dag", None):
                from . import dag_loader
                try:
                    dag_doc = dag_loader.load_document(args.dag.expanduser().resolve())
                except Exception:               # a bad DAG still fails at plan.load
                    dag_doc = {}
                named = str(dag_doc.get("repo") or "").strip()
                if flag_repo is None and named not in ("", "."):
                    flag_repo = Path(named).expanduser().resolve()
            base_flag, branch_flag = merge_branch_sources(
                getattr(args, "base", None), getattr(args, "branch", None), dag_doc)
            if base_flag or branch_flag:
                apply_branch_flags(self.store, flag_repo, base_flag, branch_flag,
                                   dry_run=bool(getattr(args, "dry_run", False)))
            if getattr(args, "cascade", None):
                is_offline = bool(args.offline or getattr(args, "dry_run", False) or getattr(args, "preview", False))
                install_cascade(self.store, getattr(args, "cascade"), offline=is_offline)
            if flag_repo is not None and not getattr(args, "dry_run", False) and (flag_repo / ".git").exists():
                from . import resume as resume_mod
                reclaimed = resume_mod.reclaim_start_orphans(
                    flag_repo, current_run_dir=self.dir, runs_root=HOME / "runs")
                if reclaimed.worktrees_removed or reclaimed.branches_removed:
                    self.store.log(
                        "run",
                        f"Reclaimed {len(reclaimed.worktrees_removed)} orphan worktree(s) and "
                        f"{len(reclaimed.branches_removed)} jbi/* branch(es) at start",
                        etype="run.config",
                    )

        completer = make_completer(
            self.store,
            offline=bool(getattr(args, "offline", False) or getattr(args, "dry_run", False)),
        )
        self.engine = Engine(self.store, completer)
        self.runtime = self._runtime()
        self.engine.runtime = self.runtime
        if resume_dir is not None:
            self._lint_stored_plan()
            phase = self.store.read("/run/phase")
            if phase == "execute":
                self.runtime.start_execution()
            elif phase == "bootstrap" and self.store.read("/bootstrap/status") == "running":
                self.runtime.start_bootstrap()
        elif getattr(args, "dag", None):
            load_payload: dict = {
                "path": str(args.dag.expanduser().resolve()),
                "start": bool(getattr(args, "start", False)),
            }
            if (getattr(args, "dry_run", False) or getattr(args, "preview", False)) and not getattr(args, "repo", None):
                from . import worktrees as wt
                rehearsal_repo = self.dir / "preview-repo"
                wt.init_repo(rehearsal_repo)
                if wt.head(rehearsal_repo) is None:
                    (rehearsal_repo / "README.md").write_text("# Dry-run preview repository\n")
                    wt.commit_all(rehearsal_repo, "Initial preview commit")
                load_payload["target"] = str(rehearsal_repo)
            self.engine.submit({"id": "cli-dag", "type": "plan.load", "payload": load_payload})

        tailnet = None if args.no_tailscale else netinfo.detect_tailscale()
        self.auth = Auth()
        public_paths = frozenset()
        if getattr(args, "publish_preview", False):
            public_paths = frozenset({"/api/v1/preview", "/api/v1/health"})
        self.app = App(self.store, self.engine, self.auth,
                       extra_info=self._extra_info,
                       link_bases=lambda: [{"label": l.label, "url": l.url} for l in self.links if l.verified],
                       fleet_reader=lambda: self.runtime.tracking.fleet() if hasattr(self.runtime, "tracking") else {},
                       session_reconciler=getattr(self.runtime, "reconcile_sessions", None),
                       base_path=getattr(args, "base_path", "") or "",
                       public_paths=public_paths)
        self.server = Server(self.app, netinfo.hosts(tailnet), args.port).start()
        self.links = netinfo.links(self.server.port, self.run_id, tailnet,
                                   base_path=self.app.base_path)
        Control(self.links[0].url, self.auth.token, self.run_id, os.getpid()).save(self.dir / "control.json")
        self._publish_registry(args)

    _ci_snapshot: dict = {}
    _ci_snapshot_at: float = 0.0

    def _ci_queue_snapshot(self) -> dict:
        """A bounded, cached read of the CI service queue for the board widget.

        The service may be absent (an offline run, a test box): the snapshot then
        says so, and the widget shows the truth instead of a dead panel."""
        now = time.monotonic()
        if now - type(self)._ci_snapshot_at < 30.0 and type(self)._ci_snapshot:
            return type(self)._ci_snapshot
        try:
            proc = subprocess.run(["ci-conductor", "status"], capture_output=True, text=True,
                                  timeout=6, stdin=subprocess.DEVNULL)
            text = (proc.stdout or proc.stderr or "").strip()[:2000]
            snapshot = {"available": proc.returncode == 0 and bool(text),
                        "text": text, "checked": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
        except (OSError, subprocess.TimeoutExpired):
            snapshot = {"available": False, "text": "", "checked": None}
        type(self)._ci_snapshot = snapshot
        type(self)._ci_snapshot_at = now
        return snapshot

    def _extra_info(self) -> dict:
        """State beyond the store: lane cooldowns, notice identity, and the CI queue.

        The drawer renders the cooldowns and the notice identity; the board widget
        renders the live CI queue (audit M4, drawer refusal visibility)."""
        info = {"pid": os.getpid(), "run_dir": str(self.dir)}
        runtime = getattr(getattr(self, "engine", None), "runtime", None)
        cooldowns = getattr(runtime, "cooldowns", None)
        if cooldowns is not None:
            info["cooldowns"] = cooldowns.lanes()
            if callable(getattr(cooldowns, "snapshot", None)):
                info["exhausted"] = cooldowns.snapshot()
        try:
            info["quota_pause"] = self.store.read("/run/quota_pause")
        except Exception:
            info["quota_pause"] = None
        try:
            run_id = self.store.read("/run/id")
            info["ci_notice_slot"] = (self.store.read("/config/ci_notice_slot")
                                      or f"jbi-{run_id or 'run'}")
        except Exception:
            info["ci_notice_slot"] = None
        info["ci_queue"] = self._ci_queue_snapshot()
        return info

    def _publish_registry(self, args) -> None:
        """Record where this run's preview is, so a proxy can forward to it.

        The record carries no token: the proxy authenticates its own callers and
        needs only the address. A preview run publishes by default; any other run
        publishes only when --registry names a path.
        """
        path = getattr(args, "registry", None)
        if path is None:
            if not getattr(args, "preview", False):
                return
            # A test must never publish to the live record. A suite run under pytest or
            # unittest inherits no --registry, so without this guard it overwrote the
            # founder's dashboard record with a temp dag and a dead pid (2026-11-17, and
            # again the same day from a branch cut before the first fix). An explicit
            # --registry still publishes, so a real preview and its test can both work.
            if os.environ.get("PYTEST_CURRENT_TEST") or "unittest" in sys.modules:
                return
            path = HOME / "preview.json"
        path = Path(path).expanduser()
        dag = getattr(args, "dag", None)
        record = {
            "url": f"http://127.0.0.1:{self.server.port}{self.app.base_path}",
            "port": self.server.port,
            "base_path": self.app.base_path,
            "run_id": self.run_id,
            "pid": os.getpid(),
            "dag": str(dag.expanduser().resolve()) if dag else None,
            "preview": bool(getattr(args, "preview", False)),
            "published": sorted(self.app.public_paths),
            "written_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        }
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(record, indent=2) + "\n")

    def _seed_accounts(self, offline: bool, agent_provider: str = "agy",
                       cascade: str | None = None) -> None:
        """Enable the provider that dispatches agents and every cascade provider.

        FOUNDER ORDER 2026-11-13: no Claude model in any subagent. The default
        is therefore agy, not claude. A Claude run needs the founder to name it.
        An explicit cascade enables every provider it names: the founder cascade
        runs on claude and agy, and a JSON cascade names its own providers.
        """
        from . import models, providers
        from .store import Changes
        named = cascade_providers(cascade)
        # The parallel reviewers name their own providers in data/models.json. A
        # provider they name and the run never enabled drops out of `usable`, so its
        # reviewer falls back to the review-cascade model and is skipped as a
        # duplicate: four reviews collapse to one read (2026-11-28 review). The
        # preflight probe then disables any of them that does not answer.
        named |= {provider for provider, _model in models.reviewer_overrides().values()}
        changes = Changes()
        for name in providers.catalog()["providers"]:
            account = providers.blank_account(name)
            account["enabled"] = (name == "simulator") if offline else (
                name == agent_provider or name in named)
            changes.set("accounts", name, account)
        self.store.commit("account.status", changes)

    def _lint_stored_plan(self) -> None:
        """On resume, re-run dag-lint on the unfinished tasks against the current base tip.

        A finding is logged, never a stop: a resumed run may hold merged work, and a refusal
        here would strand it. The log line names each rule id and path, so the founder sees
        that the base moved under the plan."""
        from . import dag_lint
        result = _lint_open_tasks(self.store)
        if result is None:
            return
        errors, warnings = result
        if errors:
            self.store.log("plan", "dag-lint on resume: the base moved under the plan. "
                           + dag_lint.describe(errors, limit=5).replace("\n  ", "; "),
                           etype="plan.updated", lint_errors=len(errors), lint_warnings=len(warnings))
        elif warnings:
            self.store.log("plan", f"dag-lint on resume: {len(warnings)} warning(s); first: {warnings[0].line()}",
                           etype="plan.updated", lint_warnings=len(warnings))

    def _runtime(self):
        from .supervisor import Supervisor
        # The supervisor reads the repository from state.run.target, which the user sets in
        # the stack step. Offline runs enable only the simulator account, so selection picks it.
        return Supervisor(self.store, RunHooks(self), self.dir, parent_pid=os.getpid(),
                          ci_service=getattr(self.args, "ci_service", "ci-conductor"))

    def link_lines(self) -> list[str]:
        lines = []
        for link in self.links:
            if link.verified:
                key = self.auth.new_key()
                lines.append(f"  {BOLD}{link.label:<10}{RESET}{CYAN}{link.url}/#k={key}{RESET}")
            else:
                lines.append(f"  {DIM}{link.label:<10}not available: {link.note}{RESET}")
        return lines

    def close(self) -> None:
        self.server.stop()
        self.runtime.tracking.close()
        self.store.close()


class RunHooks:
    """`jbi.contracts.Hooks` for a CLI run: forward to the engine; `stopped` also ends the run."""

    def __init__(self, run: Run):
        self._run = run

    def bootstrap_finished(self, ok: bool, detail: str, commit: str | None) -> None:
        self._run.engine.bootstrap_finished(ok, detail, commit)

    def task_merged(self, task: str, commit: str, architecture_patch: dict | None) -> None:
        self._run.engine.task_merged(task, commit, architecture_patch)

    def wave_completed(self, wave: int) -> None:
        self._run.engine.wave_completed(wave)

    def all_merged(self) -> None:
        self._run.engine.all_merged()

    def stopped(self, mode: str) -> None:
        self._run.engine.stopped(mode)
        self._run.stop_mode = mode
        self._run.stopped.set()


def banner(run: Run) -> None:
    print(f"\n{BOLD}just-build-it{RESET} {DIM}{__version__} · run {run.run_id}{RESET}\n")
    print("Open the dashboard. Setup continues in the browser.\n")
    for line in run.link_lines():
        print(line)
    print(f"\n{DIM}Each link signs in once. Press n for new links.")
    print(f"Agents run in tmux. Watch them with: {run.store.read('/run/tmux')}{RESET}\n")


def menu(run: Run) -> None:
    client = Client.from_control(Control.load(run.dir / "control.json"))
    print(f"{BOLD}Stop options{RESET}")
    for key, _, text in STOP_MENU:
        print(f"  {BOLD}{key}{RESET}  {text}")
    print(f"  {BOLD}n{RESET}  Print new sign-in links\n")
    while not run.stopped.is_set():
        try:
            choice = input("> ").strip().lower()
        except EOFError:
            run.stopped.wait()
            return
        if choice == "n":
            for line in run.link_lines():
                print(line)
            continue
        mode = next((m for k, m, _ in STOP_MENU if choice in (k, m)), None)
        if mode is None:
            print("Type 1, 2, 3, 4 or n.")
            continue
        if mode in ("quit", "kill") and input(f"{mode} the run? Type yes: ").strip().lower() != "yes":
            continue
        if mode == "kill":
            hard_kill(run)
        try:
            client.send("run.stop", {"mode": mode})
            print(f"{GREEN}{mode}{RESET} started. The dashboard shows progress.")
        except ClientError as error:
            print(f"Refused: {error.message}")


def hard_kill(run: Run) -> None:
    """SIGKILL every process the run started, then this process. Needs no server.

    `runtime.stop("kill")` returns only after it has signalled every agent group. Then the
    private tmux server goes, and last this process gets SIGKILL. This function never
    signals the CLI's own process group, which the user's shell can share.
    """
    try:
        run.runtime.stop("kill")
    finally:
        subprocess.run(["tmux", "-L", f"jbi-{run.run_id}", "kill-server"], capture_output=True, check=False)
        os.kill(os.getpid(), signal.SIGKILL)


def signal_handler(run: Run, kill=hard_kill):
    """The SIGINT and SIGTERM handler. The first signal stands down; any later signal kills."""
    def on_signal(signum, frame) -> None:
        if run.stop_requested.is_set() or run.stopped.is_set():
            print("\nKilling the run now.", flush=True)
            kill(run)
            return
        run.stop_requested.set()
        print("\nStanding down. Press Ctrl-C again to kill.", flush=True)
        threading.Thread(target=lambda: run.engine.submit(
            {"id": f"sig-{time.time_ns()}", "type": "run.stop", "payload": {"mode": "standdown"}}),
            name="jbi-standdown", daemon=True).start()
    return on_signal


def _lint_open_tasks(store) -> tuple[list, list] | None:
    """dag-lint the stored plan's unfinished tasks against the base branch tip as it is NOW.

    A resumed run keeps its stored plan, but the base commit may have moved since the plan
    loaded (docs/DAG-WRITER-REQUIREMENTS.md R2). Returns None when there is no tree to check."""
    from . import dag_lint
    plan = store.read("/plan") or {}
    tasks = [t for t in (plan.get("tasks") or {}).values()
             if isinstance(t, dict) and t.get("status") not in ("merged", "done", "skipped")]
    repo = store.read("/run/target")
    base = store.read("/bootstrap/base_branch") or "HEAD"
    if not tasks or not repo or not (Path(repo) / ".git").exists():
        return None
    version = 2 if any("owns_spec" in t for t in tasks) else 1
    try:
        return dag_lint.check(tasks, repo=repo, base=base, version=version)
    except dag_lint.TreeUnavailable:
        return None
    except Exception as error:                  # a lint defect must never strand a resumed run
        store.log("plan", f"dag-lint on resume did not run: {type(error).__name__}", etype="plan.updated")
        return None


def serve(args: argparse.Namespace, *, resume_dir: Path | None = None) -> int:
    open_files.raise_limit()
    run = Run(args, resume_dir=resume_dir)
    banner(run)
    if args.open:
        import webbrowser
        link = next((l for l in run.links if l.verified), None)
        if link:
            webbrowser.open(f"{link.url}/#k={run.auth.new_key()}")

    on_signal = signal_handler(run)
    signal.signal(signal.SIGINT, on_signal)
    signal.signal(signal.SIGTERM, on_signal)

    if sys.stdin.isatty() and not args.no_menu:
        threading.Thread(target=menu, args=(run,), name="jbi-menu", daemon=True).start()
    run.stopped.wait()
    print(f"Run stopped ({run.stop_mode}). The record stays in {run.dir}")
    run.close()
    return 0


def recover_command(args: argparse.Namespace, *, then_resume: bool = True) -> int:
    """Recover a stored run (audit 4.4.2): reclaim orphans, re-probe the model
    accounts, re-sync submitted CI rows with the live service, then resume.

    Every step is read-or-safe by itself; a step that fails prints a note and the
    next step still runs. The run then reopens through the normal resume path.
    With then_resume=False the recovery report alone prints and the run stays
    closed; that is the seam the tests drive."""
    from .store import Store, Changes
    from . import ci_adapter as ci_mod, metrics, providers, resume as resume_mod
    from .providers import redact
    from .tracking import Tracking

    target_dir = getattr(args, "run_dir", None)
    if target_dir is None:
        runs = sorted((HOME / "runs").glob("r-*"), key=lambda p: p.stat().st_mtime)
        if not runs:
            raise SystemExit("No run found. Start one with: just-build-it")
        target_dir = runs[-1]
    target_dir = Path(target_dir).expanduser()
    if not (target_dir / "run.db").is_file():
        raise SystemExit(f"No stored run at {target_dir}.")
    _refuse_resume_of_a_live_run(target_dir)

    store = Store(target_dir / "run.db")
    repo_text = store.read("/run/target")
    repo_path = Path(repo_text).expanduser() if repo_text else None
    if repo_path is not None and not (repo_path / ".git").exists():
        repo_path, repo_text = None, repo_text   # keep the text for the report

    # 1. Reclaim what a dead run left behind. The run being recovered is the
    #    current run here, so its own worktrees are never touched.
    report = resume_mod.reclaim_start_orphans(repo_path, current_run_dir=target_dir,
                                              runs_root=HOME / "runs")
    print(f"recovered worktrees: removed {len(report.worktrees_removed)}, "
          f"kept {len(report.worktrees_kept)}; branches: removed {len(report.branches_removed)}, "
          f"kept {len(report.branches_kept)}; tmux windows killed {len(report.tmux_windows_killed)}")
    for note in report.notes:
        print(f"  note: {note}")

    # 2. Re-probe every enabled provider account and store the fresh status, so a
    #    resumed run routes on today's health instead of the crash's last read.
    seq, doc = store.snapshot()
    for name, account in (doc.get("accounts") or {}).items():
        if not account.get("enabled") or name not in providers.catalog()["providers"]:
            continue
        result = providers.probe(name)
        if result.status == account.get("status") and not result.models:
            continue
        fresh = dict(account)
        fresh.update(status=result.status, detail=redact(result.detail),
                     models=list(result.models or ()))
        store.commit("account.status", Changes().set("accounts", name, fresh),
                     {"provider": name})
        print(f"  probe {name}: {result.status} ({len(result.models or ())} live models)")

    # 3. Re-sync CI rows: a submitted row whose PR the service and GitHub both
    #    prove merged becomes green with its squash; anything else stays submitted.
    synced, total = 0, 0
    if repo_path is not None and (target_dir / metrics.FLEET_DB).is_file():
        tracking = Tracking(target_dir / metrics.FLEET_DB)
        try:
            rows = [row for row in tracking.fleet().get("ci_submissions", [])
                    if row.get("state") == "submitted"]
            total = len(rows)
            adapter = ci_mod.CIAdapter(ci_service=(store.read("/config/ci_service") or "ci-conductor"))
            for row in rows:
                reply = row["service_reply"]
                if not isinstance(reply, dict):
                    reply = json.loads(reply or "{}")
                handover = ci_mod.HandoverResult(
                    task=row["task_id"], branch=f"jbi/{row['task_id']}", pr_number=row["pr_number"],
                    head_sha=row["head_sha"], reply=reply,
                    base_commit=row["base_commit"])
                try:
                    evidence = adapter.confirm_merge(repo_path, handover, tracking=tracking)
                except ci_mod.CIAdapterError as error:
                    print(f"  ci {row['task_id']} #{row['pr_number']}: still open ({error.error})")
                    continue
                tracking.record_ci(row["task_id"], pr_number=row["pr_number"], head_sha=row["head_sha"],
                                   base_commit=row["base_commit"], service_reply=evidence["reply"],
                                   green_run=evidence["green_run"], squash_sha=evidence["squash_sha"], state="green")
                synced += 1
        finally:
            tracking.close()
    print(f"ci rows: {synced} confirmed green, {total - synced} left as-is")
    store.close()
    if not then_resume:
        return 0
    print("resuming the run.")
    return serve(args, resume_dir=target_dir)


def discover_live_runs(runs_root: Path | None = None) -> list[tuple[Path, Control, Client]]:
    """Return all live running JBI instances on this machine sorted by run directory name."""
    root = Path(runs_root) if runs_root is not None else (HOME / "runs")
    if not root.is_dir():
        return []
    candidates: list[tuple[Path, Control]] = []
    for rdir in sorted(root.iterdir()):
        ctrl_path = rdir / "control.json"
        if not rdir.is_dir() or not ctrl_path.is_file():
            continue
        try:
            ctrl = Control.load(ctrl_path)
        except (OSError, ValueError, KeyError):
            continue
        if ctrl.pid and ctrl.pid > 0 and Path("/proc").is_dir():
            try:
                cmdline = Path(f"/proc/{ctrl.pid}/cmdline").read_bytes().decode("utf-8", "replace")
                if "jbi" not in cmdline and "just-build-it" not in cmdline:
                    continue
            except OSError:
                continue
        candidates.append((rdir, ctrl))

    live: list[tuple[Path, Control, Client]] = []
    for rdir, ctrl in candidates:
        client = Client.from_control(ctrl)
        try:
            client.state()
            live.append((rdir, ctrl, client))
        except (ClientError, OSError):
            continue
    return live


def _fleet_pause_or_resume(mode: str, *, target_run_dir: Path | None = None,
                           include_user: bool = False, force: bool = False, as_json: bool = False) -> int:
    """Execute `run.pause` or `run.resume` immediately across one or all live JBI instances."""
    import concurrent.futures
    ctype = "run.pause" if mode == "pause" else "run.resume"
    if mode == "pause":
        payload = {"force": True} if force else {}
    else:
        payload = {"include_user": True} if include_user else {}
    if target_run_dir is not None:
        rdir = Path(target_run_dir).expanduser().resolve()
        ctrl = Control.load(rdir / "control.json")
        targets = [(rdir, ctrl, Client.from_control(ctrl))]
    else:
        targets = discover_live_runs()

    if not targets:
        if as_json:
            print(json.dumps({"action": ctype, "instances": 0, "results": []}, indent=2))
        else:
            print("No running JBI instances found on this machine.")
        return 0

    def _one(entry: tuple[Path, Control, Client]) -> dict:
        rdir, _ctrl, client = entry
        try:
            res = client.send(ctype, payload)
            env = client.state()
            st = env.get("state") or {}
            run = st.get("run") or {}
            tasks = (st.get("plan") or {}).get("tasks") or {}
            op_p = run.get("operator_pause")
            paused_run_tasks = sorted(
                tid for tid, td in tasks.items()
                if isinstance(td, dict) and td.get("status") == "paused" and td.get("paused_by") == "run_pause"
            )
            running_now = sorted(
                tid for tid, td in tasks.items()
                if isinstance(td, dict) and td.get("status") in ("running", "verifying")
            )
            return {
                "ok": True,
                "run_dir": str(rdir),
                "run_id": run.get("id") or rdir.name,
                "name": run.get("name") or rdir.name,
                "seq": res.get("seq"),
                "operator_paused": bool(isinstance(op_p, dict) and op_p.get("paused")),
                "pause_mode": (op_p.get("mode") if isinstance(op_p, dict) else None),
                "suspended_pgids": (op_p.get("suspended_pgids") if isinstance(op_p, dict) else None) or [],
                "paused_tasks": (op_p.get("paused_tasks") if isinstance(op_p, dict) else None) or paused_run_tasks,
                "running_tasks": running_now,
            }
        except Exception as exc:
            return {
                "ok": False,
                "run_dir": str(rdir),
                "run_id": rdir.name,
                "name": rdir.name,
                "error": f"{type(exc).__name__}: {exc}",
            }

    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, min(8, len(targets)))) as pool:
        results = list(pool.map(_one, targets))

    failed = [r for r in results if not r.get("ok")]
    if as_json:
        print(json.dumps({"action": ctype, "instances": len(results), "results": results}, indent=2))
    else:
        verb = "PAUSED" if mode == "pause" else "RESUMED"
        for r in results:
            if not r.get("ok"):
                print(f"{r['name']} ({r['run_id']}): ERROR — {r['error']}", file=sys.stderr)
                continue
            if mode == "pause":
                pt = r.get("paused_tasks") or []
                if r.get("pause_mode") == "hard" or force:
                    detail = f"interrupted & checkpointed {len(pt)} active task(s): {', '.join(pt)}" if pt else "0 active tasks running"
                else:
                    pgids = r.get("suspended_pgids") or []
                    detail = (f"suspended {len(pt)} active task(s) ({len(pgids)} process group(s)): {', '.join(pt)}"
                              if pt else "0 active tasks running")
                print(f"{r['name']} ({r['run_id']}): {verb} immediately ({detail}) [seq {r.get('seq')}]")
            else:
                rt = r.get("running_tasks") or []
                detail = f"running now: {', '.join(rt)}" if rt else "scheduler awake"
                print(f"{r['name']} ({r['run_id']}): {verb} immediately ({detail}) [seq {r.get('seq')}]")
    return 1 if failed else 0


def resume_command(args: argparse.Namespace) -> int:
    raw_target = getattr(args, "run_dir", None)
    if isinstance(raw_target, str) and raw_target.strip().lower() == "all" and not (Path(raw_target) / "run.db").is_file():
        return _fleet_pause_or_resume(
            "resume",
            target_run_dir=getattr(args, "run_dir_opt", None),
            include_user=bool(getattr(args, "include_user", False)),
            as_json=bool(getattr(args, "json", False)),
        )
    target_dir = Path(raw_target) if raw_target is not None else None
    if target_dir is None:
        runs = sorted((HOME / "runs").glob("r-*"), key=lambda p: p.stat().st_mtime)
        if not runs:
            if getattr(args, "if_exists", False):
                print("No stored run found; exiting cleanly.")
                return 0
            raise SystemExit("No run found. Start one with: just-build-it")
        target_dir = runs[-1]
    elif not (Path(target_dir).expanduser() / "run.db").is_file() and getattr(args, "if_exists", False):
        print(f"No stored run at {target_dir}; exiting cleanly.")
        return 0
    return serve(args, resume_dir=Path(target_dir).expanduser())


def run_client(run_dir: Path | None) -> Client:
    """A protocol client for a running dashboard, or a clear exit when there is none."""
    path = (run_dir or latest_run_dir()) / "control.json"
    try:
        return Client.from_control(Control.load(path))
    except (OSError, ValueError, KeyError):
        raise SystemExit(f"No running dashboard at {path.parent}. Start one with: just-build-it")


def _fail(code: str, message: str) -> int:
    print(json.dumps({"error": {"code": code, "message": message}}), file=sys.stderr)
    return 1


def _check_send(args: argparse.Namespace) -> None:
    """Refuse a bad `send` before any server contact. One target only."""
    from .tracking import ID_RE
    message_mode = bool(args.all or args.agent is not None or args.text is not None)
    if not message_mode:
        if args.type is None:
            raise ClientError(400, "payload_invalid", "Give a protocol type, or --agent/--all with --text")
        return
    if args.all and args.agent is not None:
        raise ClientError(400, "payload_invalid", "Choose only one of --agent and --all")
    if args.type is not None:
        raise ClientError(400, "payload_invalid", "Use no protocol type with --agent or --all")
    if not args.all and args.agent is None:
        raise ClientError(400, "payload_invalid", "--text needs --agent or --all")
    if not args.text or not args.text.strip():
        raise ClientError(400, "payload_invalid", "An agent message needs --text")
    if args.agent is not None and args.agent != "all" and not ID_RE.match(args.agent):
        raise ClientError(400, "payload_invalid", f"Bad agent id: {args.agent!r}")


def _fleet_order(args: argparse.Namespace) -> int:
    """`jbi fleet rank`, `prioritize` and `unprioritize`. They read the databases and need no running dashboard."""
    from . import fleet_priority, model_slots, peer_coordination
    runs_root = HOME / "runs"
    if args.view == "rank":
        if args.targets:
            return _fail("payload_invalid", "'rank' takes no task.")
        entries = fleet_priority.Reader(HOME).entries(
            lambda text: None if text.startswith("no record") else print(text, file=sys.stderr))
        rows = peer_coordination.fleet_rank_rows(
            runs_root, entries=entries, slot_lines=model_slots.ModelSlotPool().waits_of)
        try:
            print(json.dumps(rows, indent=2) if args.json else peer_coordination.format_fleet_rank(rows))
        except BrokenPipeError:
            pass
        return 0
    try:
        if args.view == "prioritize":
            if not args.targets or not (args.reason or "").strip():
                return _fail("payload_invalid", "Give one or more tasks or runs, and --reason \"<text>\".")
            nodes = fleet_priority.resolve(args.targets, fleet_priority.live_runs(runs_root))
            entries = fleet_priority.add(HOME, nodes, reason=args.reason.strip(), top=args.top,
                                         by=args.by or getpass.getuser())
        else:
            if bool(args.targets) == bool(args.all):
                return _fail("payload_invalid", "Give one or more tasks or runs, or --all.")
            runs = [] if args.all else fleet_priority.live_runs(runs_root)
            entries = fleet_priority.remove(
                HOME, None if args.all else [fleet_priority.by_directory(t, runs) for t in args.targets])
    except fleet_priority.PriorityError as error:
        return _fail("payload_invalid", str(error))
    except OSError as error:
        return _fail("record_not_written", f"{HOME / fleet_priority.RECORD} is not changed: {error.strerror or error}")
    if args.json:
        print(json.dumps([e.__dict__ for e in entries], indent=2))
    else:
        for i, e in enumerate(entries, 1):
            print(f"{i}  {e.target}  {e.reason}  (by {e.by}, {e.at})")
        if not entries:
            print("No priority is set. The default order of work applies.")
    return 0


def _service_hold(args: argparse.Namespace) -> int:
    """`jbi service-hold set`, `show` and `clear`. They need no running dashboard."""
    from . import models, service_hold
    try:
        if args.action == "set":
            if not (args.reason or "").strip() or not args.until:
                return _fail("payload_invalid", "Give --reason \"<text>\" and --until <time>.")
            service_hold.place(HOME, reason=args.reason, by=args.by or getpass.getuser(),
                               until=models.parse_until_spec(args.until))
        elif args.action == "clear" and not service_hold.clear(HOME, by=args.by):
            return _fail("hold_of_another_owner", "A hold of another owner is in force and stays. See 'service-hold show'.")
    except ValueError as error:
        return _fail("payload_invalid", str(error))
    except OSError as error:
        return _fail("record_not_written", f"{HOME / service_hold.RECORD} is not changed: {error.strerror or error}")
    hold = service_hold.active(HOME)
    if args.json:
        print(json.dumps(hold.__dict__ if hold else None))
    else:
        print(hold.text if hold else "No hold is in force. Services start as usual.")
    return 0


def _fleet_offline(run_dir: Path | None) -> int:
    """Read the SQLite store directly. The store must exist; a read never creates it."""
    from .tracking import Tracking
    run_dir = run_dir or latest_run_dir()
    if not (run_dir / "fleet.db").is_file():
        raise SystemExit(f"No internal tracking store at {run_dir / 'fleet.db'}")
    tr = Tracking(run_dir / "fleet.db")
    try:
        print(json.dumps(tr.fleet(), indent=2))
    finally:
        tr.close()
    return 0


def _resolve_live_targets(
    *,
    run_spec: str | None = None,
    run_dir: Path | None = None,
    all_runs: bool = False,
    default_all: bool = False,
) -> list[tuple[Path | None, Any]]:
    """Resolve one or all live JBI instances from `--run`, `--run-dir`, or `--all`."""
    if run_dir is not None:
        resolved = Path(run_dir).expanduser().resolve()
        return [(resolved, run_client(resolved))]
    spec = (run_spec or "").strip()
    if spec and spec.lower() == "all":
        all_runs = True
        spec = ""
    if spec:
        as_path = Path(spec).expanduser()
        if (as_path / "control.json").is_file():
            resolved = as_path.resolve()
            return [(resolved, run_client(resolved))]
        cand_home = HOME / "runs" / spec
        if (cand_home / "control.json").is_file():
            resolved = cand_home.resolve()
            return [(resolved, run_client(resolved))]
        live = discover_live_runs()
        needle = spec.lower()
        exact: list[tuple[Path | None, Any]] = []
        partial: list[tuple[Path | None, Any]] = []
        for rdir, ctrl, c in live:
            try:
                st = c.state().get("state") or {}
            except (ClientError, OSError):
                st = {}
            run_info = st.get("run") or {}
            rid = str(run_info.get("id") or rdir.name).lower()
            rname = str(run_info.get("name") or "").lower()
            url_tail = str(getattr(ctrl, "url", "") or "").rstrip("/").rsplit("/", 1)[-1].lower()
            keys = {rid, rname, rdir.name.lower(), url_tail}
            if needle in keys:
                exact.append((rdir, c))
            elif any(needle in k for k in keys if k):
                partial.append((rdir, c))
        matches = exact or partial
        if not matches:
            raise ClientError(404, "not_found", f"No live JBI run matches {spec!r}.")
        if len(matches) > 1 and not exact:
            names = ", ".join(str(p.name) for p, _ in matches if p is not None)
            raise ClientError(400, "ambiguous_run", f"Multiple live JBI runs match {spec!r}: {names}.")
        return matches
    if all_runs or default_all:
        live = discover_live_runs()
        if live:
            return [(rdir, c) for rdir, _ctrl, c in live]
    return [(None, run_client(None))]


def _model_snapshot_dict(snap: dict) -> dict:
    from . import models as models_mod
    saved_cd = (snap.get("config") or {}).get("cooldowns") or {}
    cd = models_mod.ProviderCooldowns()
    cd.restore(saved_cd)
    cs = models_mod.cascade_status(snap, cd, role="implement")
    cs_rev = models_mod.review_family_status(snap, cd)
    run_info = snap.get("run") or {}
    return {
        "run_id": run_info.get("id"),
        "name": run_info.get("name"),
        "provider_cascade": (snap.get("config") or {}).get("provider_cascade") or [],
        "role_cascades": (snap.get("config") or {}).get("role_cascades") or {},
        "implement_ahead": (snap.get("config") or {}).get("implement_ahead") is not False,
        "enabled_accounts": sorted(
            name for name, acc in (snap.get("accounts") or {}).items()
            if acc.get("enabled")
        ),
        "active_model": (
            {"provider": cs.active.provider, "model": cs.active.model}
            if cs.active is not None else None
        ),
        "implement_active": (
            {"provider": cs.active.provider, "model": cs.active.model}
            if cs.active is not None else None
        ),
        "review_active": (
            {"provider": cs_rev.active.provider, "model": cs_rev.active.model}
            if cs_rev.active is not None else None
        ),
        "all_exhausted": cs.all_exhausted,
        "review_exhausted": cs_rev.configured and cs_rev.all_exhausted,
        "rungs": cs.rungs,
        "cooldowns": cd.snapshot(),
        "quota_pause": run_info.get("quota_pause"),
    }


REVIEW_ROLES = ("review", "security", "test-audit", "methodology-audit", "dry-run")


def _paused_in_cascades(snap: dict) -> list[tuple[str, dict]]:
    """The cascade models that an operator pause keeps out, with the pause record.

    A model update keeps an operator pause. On 2026-12-26 a pause that was set three days
    earlier hid the only fallback model, and every run stopped when the first model hit its limit.
    """
    cooldowns = snap.get("cooldowns") or {}
    entries = list(snap.get("provider_cascade") or [])
    for cascade in (snap.get("role_cascades") or {}).values():
        entries.extend(cascade or [])
    found: dict[str, dict] = {}
    for entry in entries:
        provider = str(entry.get("provider") or "").strip().lower()
        for lane in (f"{provider}/{entry['model']}" if entry.get("model") else provider, provider):
            meta = cooldowns.get(lane)
            if isinstance(meta, dict) and meta.get("scheduled"):
                found.setdefault(lane, meta)
    return sorted(found.items())


def _print_paused(snap: dict) -> None:
    for lane, meta in _paused_in_cascades(snap):
        print(f"  WARNING: {lane} is in a cascade but PAUSED until {meta.get('reset_at')} "
              f"({meta.get('reason') or 'no reason given'}). It takes no work. "
              f"Resume it with: jbi provider resume {lane}")


def _model_command(args: argparse.Namespace) -> int:
    """Inspect or live-update the active models for one DAG or all live DAGs seamlessly."""
    tokens = [str(t).strip() for t in (getattr(args, "cascade", None) or []) if str(t).strip()]
    show_mode = bool(getattr(args, "show", False))
    only_mode = bool(getattr(args, "only", False))
    if tokens and tokens[0].lower() in ("show", "status", "list") and len(tokens) == 1:
        show_mode = True
        tokens = []
    elif tokens and tokens[0].lower() in ("set", "use"):
        tokens = tokens[1:]
    elif tokens and tokens[0].lower() == "only":
        only_mode = True
        tokens = tokens[1:]
    cascade_str = ",".join(tokens).strip() if tokens else ""
    caps: dict[str, int] = {}
    if "@" in cascade_str and not cascade_str.startswith("["):
        from . import model_slots
        try:
            cascade_str, caps = model_slots.split_caps(cascade_str)
        except ValueError as error:
            return _fail("payload_invalid", str(error))

    run_spec = getattr(args, "run_spec", None)
    run_dir = getattr(args, "run_dir", None)
    all_runs = bool(getattr(args, "all_runs", False))

    if show_mode or not cascade_str:
        multi = all_runs or (isinstance(run_spec, str) and run_spec.strip().lower() == "all")
        targets = _resolve_live_targets(
            run_spec=run_spec,
            run_dir=run_dir,
            all_runs=all_runs,
            default_all=False,
        )
        if not multi and len(targets) == 1:
            _rdir, c = targets[0]
            out = _model_snapshot_dict(c.state()["state"])
            print(json.dumps(out, indent=2))
            return 0
        rows = []
        for rdir, c in targets:
            snap = c.state()["state"]
            row = _model_snapshot_dict(snap)
            if rdir is not None and not row.get("run_id"):
                row["run_id"] = rdir.name
            rows.append(row)
        if getattr(args, "json", False):
            print(json.dumps({"instances": len(rows), "runs": rows}, indent=2))
        else:
            for row in rows:
                act = row["implement_active"]
                act_s = f"{act['provider']}/{act['model']}" if act else "none (paused/exhausted)"
                rev = row["review_active"]
                rev_s = f"{rev['provider']}/{rev['model']}" if rev else "cooling/awaiting"
                casc_s = ", ".join(
                    f"{e['provider']}/{e['model']}" if e.get("model") else str(e.get("provider"))
                    for e in row["provider_cascade"]
                )
                label = row.get("name") or row.get("run_id") or "run"
                print(f"{label} ({row.get('run_id')}): cascade=[{casc_s}] | implement={act_s} | review={rev_s}")
                _print_paused(row)
        return 0

    targets = _resolve_live_targets(
        run_spec=run_spec,
        run_dir=run_dir,
        all_runs=all_runs,
        default_all=(run_spec is None and run_dir is None),
    )
    req_payload: dict[str, Any] = {
        "cascade": cascade_str,
        "clear_cooldowns": not bool(getattr(args, "keep_cooldowns", False)),
        "only": only_mode,
        "drain": not bool(getattr(args, "no_drain", False)),
    }
    until_arg = getattr(args, "until", None) or getattr(args, "duration", None)
    if until_arg:
        req_payload["until"] = str(until_arg)
    if getattr(args, "role", None):
        named = [r.strip() for r in str(args.role).split(",") if r.strip()]
        req_payload["roles"] = [r for n in named for r in (REVIEW_ROLES if n.lower() == "reviews" else (n,))]
    if caps:
        from . import model_slots
        groups = {model_slots.role_group(r) for r in req_payload.get("roles") or ()}
        if groups:                             # a role cascade caps only the sessions of that role
            caps = {f"{g}:{lane}": n for g in groups for lane, n in caps.items()}
        model_slots.save_model_caps(caps)      # first, so no new session starts above its cap

    results: list[dict] = []
    for rdir, c in targets:
        res = c.send("model.set", req_payload)
        snap = c.state()["state"]
        info = _model_snapshot_dict(snap)
        results.append({
            **res,
            "run_dir": str(rdir) if rdir else None,
            "run_id": info.get("run_id") or (rdir.name if rdir else None),
            "name": info.get("name") or (rdir.name if rdir else None),
            "provider_cascade": info["provider_cascade"],
            "role_cascades": info["role_cascades"],
            "implement_active": info["implement_active"],
            "review_active": info["review_active"],
            "quota_pause": info["quota_pause"],
            "cooldowns": info.get("cooldowns") or {},
            "paused_in_cascades": [lane for lane, _meta in _paused_in_cascades(info)],
        })

    if getattr(args, "json", False):
        if len(results) == 1 and not all_runs and run_spec is None:
            print(json.dumps(results[0], indent=2))
        else:
            print(json.dumps({"instances": len(results), "only": only_mode, "runs": results}, indent=2))
    else:
        for row in results:
            act = row["implement_active"]
            act_s = f"{act['provider']}/{act['model']}" if act else "none"
            rev = row["review_active"]
            rev_s = f"{rev['provider']}/{rev['model']}" if rev else "paused/awaiting"
            casc_s = ", ".join(
                f"{e['provider']}/{e['model']}" if e.get("model") else str(e.get("provider"))
                for e in row["provider_cascade"]
            )
            mode_note = " (--only)" if only_mode else ""
            drain_note = "no-drain" if getattr(args, "no_drain", False) else "WIP-safe live drain"
            print(f"Updated {row['name']} ({row['run_id']}){mode_note}: cascade=[{casc_s}] | "
                  f"implement={act_s} | review={rev_s} ({drain_note})")
            _print_paused(row)
    return 0


def _provider_command(args: argparse.Namespace) -> int:
    """Pause, resume, or inspect provider/model schedules across one or all live JBI runs."""
    from datetime import datetime, timedelta, timezone
    from . import models as models_mod

    action = args.action
    explicit_dir = getattr(args, "run_dir", None)
    run_spec = getattr(args, "run_spec", None)
    targets = _resolve_live_targets(
        run_spec=run_spec,
        run_dir=explicit_dir,
        all_runs=bool(getattr(args, "all_runs", False)),
        default_all=(run_spec is None and explicit_dir is None),
    )

    if action == "status":
        rows: list[dict] = []
        for rdir, c in targets:
            snap = c.state()["state"]
            run_info = snap.get("run") or {}
            cfg = snap.get("config") or {}
            cd = models_mod.ProviderCooldowns()
            cd.restore(cfg.get("cooldowns") or {})
            tasks = ((snap.get("plan") or {}).get("tasks") or {})
            awaiting = sum(1 for td in tasks.values() if isinstance(td, dict) and td.get("status") == "awaiting_review")
            rows.append({
                "run_id": run_info.get("id") or (rdir.name if rdir else "run"),
                "name": run_info.get("name") or "",
                "implement_ahead": cfg.get("implement_ahead") is not False,
                "awaiting_review": awaiting,
                "cooldowns": cd.snapshot(),
            })
        if getattr(args, "json", False):
            print(json.dumps({"instances": len(rows), "runs": rows}, indent=2))
        else:
            for row in rows:
                cds = row["cooldowns"]
                if not cds:
                    print(f"{row['name'] or row['run_id']} ({row['run_id']}): no active provider pauses "
                          f"(awaiting_review={row['awaiting_review']})")
                else:
                    parts = []
                    for k, meta in cds.items():
                        tag = "scheduled" if meta.get("scheduled") else "cooldown"
                        parts.append(f"{k} [{tag} until {meta.get('reset_at') or 'retired'}]")
                    print(f"{row['name'] or row['run_id']} ({row['run_id']}): {', '.join(parts)} "
                          f"(implement_ahead={row['implement_ahead']}, awaiting_review={row['awaiting_review']})")
        return 0

    if not args.target:
        return _fail("payload_invalid", f"'jbi provider {action}' requires a target (e.g. 'agy' or 'agy/gemini-4-neon-high').")
    try:
        norm_target, _scope = models_mod.normalize_pause_target(args.target)
    except ValueError as error:
        return _fail("payload_invalid", str(error))

    if action == "pause":
        spec = args.until or args.duration or "3650d"
        indefinite = not (args.until or args.duration)
        try:
            until_ep = models_mod.parse_until_spec(spec)
        except ValueError as error:
            return _fail("payload_invalid", str(error))
        iso_utc = models_mod._iso_utc(until_ep)
        ist_tz = timezone(timedelta(hours=5, minutes=30))
        ist_str = "manual resume" if indefinite else datetime.fromtimestamp(until_ep, tz=ist_tz).strftime("%Y-%m-%d %H:%M:%S IST")
        payload: dict[str, Any] = {
            "target": norm_target,
            "until": iso_utc,
            "implement_ahead": not bool(getattr(args, "no_implement_ahead", False)),
            "drain": not bool(getattr(args, "no_drain", False)),
        }
        if args.reason:
            payload["reason"] = str(args.reason)
        elif indefinite:
            payload["reason"] = f"operator paused {norm_target} until manual resume"
        results: list[dict] = []
        skipped_runs: list[dict] = []
        for rdir, c in targets:
            try:
                res = c.send("provider.pause", payload)
                results.append({
                    "run_dir": str(rdir) if rdir else None,
                    "target": norm_target,
                    "resume_at_utc": iso_utc,
                    "resume_at_ist": ist_str,
                    **res,
                })
            except (ClientError, OSError) as exc:
                if explicit_dir is not None:
                    raise
                skipped_runs.append({"run_dir": str(rdir) if rdir else None, "error": str(exc)})
        if not results and skipped_runs:
            return _fail("unreachable", skipped_runs[0]["error"])
        if getattr(args, "json", False):
            print(json.dumps({"action": "pause", "target": norm_target, "resume_at_utc": iso_utc,
                              "resume_at_ist": ist_str, "runs": results, "skipped": skipped_runs}, indent=2))
        else:
            note = f" ({len(skipped_runs)} non-upgraded/unreachable run(s) skipped)" if skipped_runs else ""
            drain_msg = (
                "in-flight sessions continue uninterrupted"
                if getattr(args, "no_drain", False)
                else "in-flight sessions on target migrated with WIP preserved"
            )
            print(f"Paused {norm_target} across {len(results)} run(s) until {ist_str} ({iso_utc}); "
                  f"implement_ahead={'off' if args.no_implement_ahead else 'on'} "
                  f"({drain_msg}){note}.")
        return 0

    # action == "resume"
    results = []
    skipped_runs = []
    for rdir, c in targets:
        try:
            res = c.send("provider.resume", {"target": norm_target})
            results.append({"run_dir": str(rdir) if rdir else None, "target": norm_target, **res})
        except (ClientError, OSError) as exc:
            if explicit_dir is not None:
                raise
            skipped_runs.append({"run_dir": str(rdir) if rdir else None, "error": str(exc)})
    if not results and skipped_runs:
        return _fail("unreachable", skipped_runs[0]["error"])
    if getattr(args, "json", False):
        print(json.dumps({"action": "resume", "target": norm_target, "runs": results, "skipped": skipped_runs}, indent=2))
    else:
        note = f" ({len(skipped_runs)} skipped)" if skipped_runs else ""
        print(f"Resumed {norm_target} across {len(results)} run(s); awaiting_review and ready tasks awake{note}.")
    return 0


def client_command(args: argparse.Namespace) -> int:
    """Pull-based inspection and control commands; machine-readable errors on stderr."""
    if args.command in ("provider", "model"):
        try:
            return _provider_command(args) if args.command == "provider" else _model_command(args)
        except BrokenPipeError:
            return 0
        except ClientError as error:
            return _fail(error.code, error.message)
        except OSError:
            return _fail("unreachable", "The dashboard does not answer. The run has stopped.")
    if args.command == "fleet" and getattr(args, "view", None):
        return _fleet_order(args)
    if args.command == "fleet" and args.offline:
        return _fleet_offline(getattr(args, "run_dir", None))
    if args.command == "watch" or (args.command == "summary" and getattr(args, "watch", False)):
        from . import tui
        chosen_run_dir = getattr(args, "run_dir_opt", None) or getattr(args, "run_dir", None)
        return tui.run_watch(
            lambda: run_client(chosen_run_dir),
            run_dir=chosen_run_dir,
            interval=getattr(args, "interval", 2.0),
            once=bool(getattr(args, "once", False)),
            color=(False if getattr(args, "no_color", False) else None),
        )
    if args.command == "pause" and (
        getattr(args, "all_runs", False)
        or (isinstance(getattr(args, "task_id", None), str) and args.task_id.strip().lower() == "all")
    ):
        try:
            return _fleet_pause_or_resume(
                "pause",
                target_run_dir=getattr(args, "run_dir", None),
                force=bool(getattr(args, "force", False)),
                as_json=bool(getattr(args, "json", False)),
            )
        except (ClientError, OSError, ValueError, KeyError) as error:
            return _fail("unreachable", str(error))
    if args.command == "pause" and not getattr(args, "task_id", None):
        return _fail("payload_invalid", "Give a task_id or 'all' (e.g. 'jbi pause all').")
    if args.command == "status":
        from . import inspect_cli, model_slots
        raw_rdir = getattr(args, "run_dir", None)
        want_all = bool(getattr(args, "all_runs", False)) or (
            isinstance(raw_rdir, str) and raw_rdir.strip().lower() == "all" and not (Path(raw_rdir) / "run.db").is_file()
        )
        explicit_dir = getattr(args, "run_dir_opt", None) or (
            Path(raw_rdir) if (raw_rdir is not None and not want_all) else None
        )
        try:
            if explicit_dir is not None:
                c = run_client(explicit_dir)
                env = c.state()
                if getattr(args, "json", False):
                    print(json.dumps(env, indent=2))
                else:
                    if isinstance(env.get("info"), dict) and not env["info"].get("url"):
                        env = {**env, "info": {**env["info"], "url": getattr(c, "url", "")}}
                    print(inspect_cli.format_status_page([(explicit_dir, env)]))
                return 0
            live = discover_live_runs()
            if not live:
                # Fall back to run_client(None) so single-client mocks and clear error exits still work
                if want_all:
                    if getattr(args, "json", False):
                        print(json.dumps({"instances": 0, "runs": []}, indent=2))
                    else:
                        print(inspect_cli.format_status_page([]))
                    return 0
                c = run_client(None)
                env = c.state()
                if getattr(args, "json", False):
                    print(json.dumps(env, indent=2))
                else:
                    print(inspect_cli.format_status_page([(None, env)]))
                return 0
            envelopes: list[tuple[Path | None, dict]] = []
            for rdir, ctrl, c in live:
                try:
                    env = c.state()
                    info = dict(env.get("info") or {})
                    info.setdefault("url", ctrl.url)
                    info.setdefault("run_dir", str(rdir))
                    envelopes.append((rdir, {**env, "info": info}))
                except (ClientError, OSError):
                    continue
            slots_snap = model_slots.ModelSlotPool().snapshot()
            if getattr(args, "json", False):
                if len(envelopes) == 1 and not want_all:
                    print(json.dumps(envelopes[0][1], indent=2))
                else:
                    print(json.dumps({
                        "instances": len(envelopes),
                        "model_slots": slots_snap,
                        "runs": [env for _, env in envelopes],
                    }, indent=2))
            else:
                print(inspect_cli.format_status_page(envelopes, model_slots_snap=slots_snap))
            return 0
        except BrokenPipeError:
            return 0
        except ClientError as error:
            return _fail(error.code, error.message)
        except OSError:
            return _fail("unreachable", "The dashboard does not answer. The run has stopped.")
    if args.command == "send":
        try:
            _check_send(args)
        except ClientError as error:
            return _fail(error.code, error.message)
    chosen_run_dir = getattr(args, "run_dir_opt", None) or getattr(args, "run_dir", None)
    client = run_client(chosen_run_dir)
    try:
        if args.command == "fleet":
            print(json.dumps(client.fleet(), indent=2))
        elif args.command == "send" and (args.all or args.agent is not None):
            print(json.dumps(client.send("message.send", {"target": args.agent or "all", "text": args.text,
                                                        "all_sessions": bool(args.all)})))
        elif args.command == "status":
            print(json.dumps(client.state(), indent=2))
        elif args.command == "summary":
            from . import inspect_cli
            data = inspect_cli.build_summary(client.state())
            print(json.dumps(data, indent=2) if args.json else inspect_cli.format_summary(data))
        elif args.command == "blockers":
            from . import inspect_cli
            envelope = client.state()
            try:
                fleet_data = client.fleet()
            except (ClientError, OSError):
                fleet_data = None
            data = inspect_cli.build_blockers(envelope, fleet=fleet_data)
            print(json.dumps(data, indent=2) if args.json else inspect_cli.format_blockers(data))
        elif args.command == "task":
            from . import inspect_cli
            envelope = client.state()
            info_dir = (envelope.get("info") or {}).get("run_dir")
            resolved_dir = chosen_run_dir or (Path(info_dir) if info_dir else None)
            data = inspect_cli.build_task_detail(envelope, args.task_id, run_dir=resolved_dir, tail_lines=args.tail)
            if data is None:
                return _fail("not_found", f"No task {args.task_id!r} in the plan.")
            print(json.dumps(data, indent=2) if args.json else inspect_cli.format_task_detail(data))
        elif args.command in ("pause", "unpause", "retry", "skip", "amend"):
            cmd_map = {"pause": "task.pause", "unpause": "task.resume", "retry": "task.retry", "skip": "task.skip",
                       "amend": "task.amend"}
            payload: dict = {"task": args.task_id}
            if args.command == "unpause" and getattr(args, "resume_after", None):
                payload["resume_after"] = args.resume_after
            if args.command == "amend":
                payload.update(needs_env=[n.strip() for n in args.needs_env.split(",") if n.strip()], reason=args.reason,
                               **{k: v for k in ("confirmed_by", "founder_words", "card") if (v := getattr(args, k, None))})
            if args.command == "pause":
                payload.update({k: v for k in ("sender", "reason") if (v := getattr(args, k, None))})
            res = client.send(cmd_map[args.command], payload)
            snap = client.state().get("state") or {}
            task_status = ((snap.get("plan") or {}).get("tasks") or {}).get(args.task_id, {}).get("status")
            if args.json:
                print(json.dumps({**res, "command": cmd_map[args.command], "task": args.task_id, "status": task_status}, indent=2))
            else:
                print(f"{args.task_id}: {args.command} accepted -> status={task_status or '?'} (seq {res.get('seq')})")
        elif args.command == "answer":
            res = client.send("request.answer", {
                "request": args.request_id, "answer": args.answer,
                **{k: v for k in ("sender", "confirmed_by", "founder_words", "card") if (v := getattr(args, k, None))}})
            if args.json:
                print(json.dumps({**res, "request": args.request_id, "answer": args.answer}, indent=2))
            else:
                print(f"{args.request_id}: answered '{args.answer}' (seq {res.get('seq')})")
        elif args.command == "links":
            for link in client.links():
                print(f"{link['label']:<10}{link['url']}")
        elif args.command == "model":
            from . import models as models_mod
            if args.show or not args.cascade:
                snap = client.state()["state"]
                saved_cd = (snap.get("config") or {}).get("cooldowns") or {}
                cd = models_mod.ProviderCooldowns()
                cd.restore(saved_cd)
                cs = models_mod.cascade_status(snap, cd, role="implement")
                cs_rev = models_mod.review_family_status(snap, cd)
                out = {
                    "provider_cascade": (snap.get("config") or {}).get("provider_cascade") or [],
                    "role_cascades": (snap.get("config") or {}).get("role_cascades") or {},
                    "implement_ahead": (snap.get("config") or {}).get("implement_ahead") is not False,
                    "enabled_accounts": sorted(
                        name for name, acc in (snap.get("accounts") or {}).items()
                        if acc.get("enabled")
                    ),
                    "active_model": (
                        {"provider": cs.active.provider, "model": cs.active.model}
                        if cs.active is not None else None
                    ),
                    "implement_active": (
                        {"provider": cs.active.provider, "model": cs.active.model}
                        if cs.active is not None else None
                    ),
                    "review_active": (
                        {"provider": cs_rev.active.provider, "model": cs_rev.active.model}
                        if cs_rev.active is not None else None
                    ),
                    "all_exhausted": cs.all_exhausted,
                    "review_exhausted": cs_rev.configured and cs_rev.all_exhausted,
                    "rungs": cs.rungs,
                    "cooldowns": cd.snapshot(),
                    "quota_pause": (snap.get("run") or {}).get("quota_pause"),
                }
                print(json.dumps(out, indent=2))
            else:
                req_payload: dict = {
                    "cascade": args.cascade,
                    "clear_cooldowns": not args.keep_cooldowns,
                }
                if getattr(args, "role", None):
                    req_payload["roles"] = [r.strip() for r in str(args.role).split(",") if r.strip()]
                res = client.send("model.set", req_payload)
                snap = client.state()["state"]
                print(json.dumps({
                    **res,
                    "provider_cascade": (snap.get("config") or {}).get("provider_cascade") or [],
                    "role_cascades": (snap.get("config") or {}).get("role_cascades") or {},
                    "quota_pause": (snap.get("run") or {}).get("quota_pause"),
                }, indent=2))
        else:
            try:
                payload = json.loads(args.payload)
            except json.JSONDecodeError as error:
                raise ClientError(400, "payload_invalid", f"The payload is not valid JSON: {error.msg}.")
            print(json.dumps(client.send(args.type, payload)))
    except BrokenPipeError:
        return 0
    except ClientError as error:
        return _fail(error.code, error.message)
    except OSError:
        return _fail("unreachable", "The dashboard does not answer. The run has stopped.")
    return 0


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.command in (
        "status", "summary", "watch", "blockers", "task", "pause", "unpause", "retry", "skip", "amend", "answer",
        "links", "send", "fleet", "model", "provider",
    ):
        return client_command(args)
    if args.command == "service-hold":
        return _service_hold(args)
    if args.command == "resume":
        return resume_command(args)
    if args.command == "execute":
        from . import group as group_mod
        return group_mod.execute_command(args)
    if args.command == "group":
        from . import group as group_mod
        return group_mod.group_command(args)
    if args.command == "recover":
        return recover_command(args)
    if args.command in ("dag-lint", "lint"):
        from . import dag_lint
        return dag_lint.run(args)
    if args.command == "spec":
        from . import spec_cli
        return spec_cli.run(args)
    if args.command == "walkthrough":
        from . import walkthrough
        return walkthrough.run_cli(args)
    if args.command == "gc":
        from . import gc as gc_mod
        return gc_mod.run_cli(args)
    if args.command == "metrics":
        from . import metrics as metrics_mod
        rdir = args.run_dir or latest_run_dir()
        if rdir is None or not (Path(rdir) / "run.db").is_file():
            sys.stderr.write("jbi metrics: no stored run found\n")
            return 1
        report = metrics_mod.summarize_run(rdir, task_filter=args.task, write_summary=bool(args.write))
        if args.json:
            print(json.dumps(report["tasks"][args.task] if (args.task and args.task in report["tasks"]) else report, indent=2))
        else:
            print(metrics_mod.format_metrics(report, task_filter=args.task))
        return 0
    if args.command == "budget":
        from . import budget
        return budget.main(args)
    return serve(args)


if __name__ == "__main__":
    raise SystemExit(main())
