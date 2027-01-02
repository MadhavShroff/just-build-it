"""On-demand services for agent tasks: one configurable, repository-neutral mechanism.

A target repository declares its services in `.jbi/services.json`, beside
`.jbi/commands.json`. A DAG task may list `services: [names]`. The run process owns one
`ServiceManager`. The manager starts the services of one task from a SNAPSHOT of the
task's current files, and it stops them on `down`, on task end, on run stop and on resume.

Isolation (proven on this host 2026-11-29):

- GATE admits every service (`gatectl run <name> <cmd> <cap_gb> <cpus>`). A refusal goes
  back to the caller as an error. Nothing bypasses it.
- A `process` service runs inside its own bwrap fence: every namespace unshared, the
  network included, HOME default-deny, /run empty. It sees its snapshot, its data
  directory and the sockets of its dependencies.
- A `container` service runs with `--network none`, no new privileges, a small capability
  set, a memory, CPU, CPU-set and PID cap, no host mount except a read-only static busybox
  and relay, and the JBI labels. A Docker `--internal` network still reaches the host gateway
  address, so this module uses no Docker network at all.
- Each service is one unix socket in a per-lease directory. The host side holds the only
  bridges. A fence binds the lease directory read-only, and `jbi-svc-port` forwards
  127.0.0.1:<port> inside that fence to the socket.

Standard library only. No product is named here; a worked example is in docs/SERVICES.md.
"""

from __future__ import annotations

import hashlib
import contextlib
import fcntl
import json
import math
import os
import re
import select
import shlex
import shutil
import socket
import subprocess
import sys
import tempfile
import threading
import time
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Callable, Iterable

from . import policy_files, service_hold

SERVICES_FILE = ".jbi/services.json"
NAME_RE = re.compile(r"[a-z][a-z0-9-]{0,30}\Z")
ENV_NAME_RE = re.compile(r"[A-Z_][A-Z0-9_]{0,63}\Z")
REF_RE = re.compile(r"\{\{\s*([a-z][a-z0-9-]{0,30})\.(uri|host|port|name)\s*\}\}")
EXPORT_NAME_RE = re.compile(r"[A-Z][A-Z0-9_]*\Z")
EXPORT_RE = re.compile(r"\{([a-z]+)\}")
EXPORT_FIELDS = ("uri", "host", "port")
OWN_RE = re.compile(r"\{\{\s*(host|port|name|data)\s*\}\}")
IMAGE_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9._/:@-]{0,199}\Z")
KINDS = ("process", "container")
HEALTH_KINDS = ("tcp", "http", "cmd")
SERVICE_KEYS = {"kind", "build", "build_context", "start", "image", "args", "env", "port", "health", "ready_timeout_s",
                "memory_gb", "cpus", "depends_on", "uri", "data_dir", "export"}
ROOT_KEYS = {"version", "services", "sandbox", "idle_ttl_s"}
DEFAULT_IDLE_TTL = 1800.0
MAX_MEMORY_GB = 64.0
MAX_CPUS = 8.0
MAX_READY = 1800.0
LOG_TAIL = 6000
# The connections of one service at one time. A container has 512 processes and threads at most. A connection uses
# one for its relay. On 2026-12-31 one Redis had 144 in normal use.
MAX_CONNECTIONS = 400
CLIENT_GONE_S = 5.0                 # the relay of a client that went away gets this long to deliver its last bytes
LABEL_RUN, LABEL_TASK, LABEL_SERVICE, LABEL_LEASE = "ai.jbi.run", "ai.jbi.task", "ai.jbi.service", "ai.jbi.lease"
# The capabilities an official database image needs to drop to its own user. Nothing else.
CONTAINER_CAPS = ("CHOWN", "SETUID", "SETGID", "DAC_OVERRIDE", "FOWNER")
# A unix socket path has a 108-byte limit, and run directories are long. Lease sockets
# live under a short root; the run directory keeps logs, snapshots and data.
SOCKET_ROOT_ENV = "JBI_SERVICES_SOCKET_ROOT"
SVC_LISTEN = Path(__file__).resolve().parent / "data" / "svc_listen.py"
LISTEN_MOUNT = "/run/jbi-listen"
RELAY_SOURCE = SVC_LISTEN.with_name("tcp_relay.c")
RELAY_MOUNT = "/jbi/tcp-relay"


class ServicesConfigError(ValueError):
    """`.jbi/services.json` is malformed. The message names the field."""


class ServiceError(RuntimeError):
    """A service could not start, or GATE refused it. The message goes back to the agent."""


# ---- configuration -----------------------------------------------------------------------


@dataclass(frozen=True)
class Health:
    kind: str = "tcp"
    path: str = "/"
    command: str = ""
    interval_s: float = 0.5
    timeout_s: float = 15.0


@dataclass(frozen=True)
class ServiceSpec:
    name: str
    kind: str
    port: int
    start: str = ""
    build: tuple[str, ...] = ()
    build_context: str = ""
    image: str = ""
    args: tuple[str, ...] = ()
    env: tuple[tuple[str, str], ...] = ()
    health: Health = field(default_factory=Health)
    ready_timeout_s: float = 120.0
    memory_gb: float = 1.0
    cpus: float = 1.0
    depends_on: tuple[str, ...] = ()
    uri: str = "tcp://{{host}}:{{port}}"
    data_dir: str = ""
    # Suite env names set from this service's endpoint: name -> template of {uri} {host} {port}.
    export: tuple[tuple[str, str], ...] = ()


def _is_poolable(spec: ServiceSpec) -> bool:
    """Return True when `spec` is a standalone mongo or redis container eligible for warm pooling."""
    return (
        spec.kind == "container"
        and not spec.build_context
        and not spec.depends_on
        and spec.name in ("mongo", "redis")
    )


@dataclass(frozen=True)
class ServicesConfig:
    services: dict[str, ServiceSpec]
    home_allow: tuple[str, ...] = ()
    idle_ttl_s: float = DEFAULT_IDLE_TTL

    def order(self, names: Iterable[str]) -> list[str]:
        """The names and every dependency, dependencies first. An unknown name or a cycle fails."""
        out: list[str] = []

        def visit(name: str, trail: tuple[str, ...]) -> None:
            if name not in self.services:
                raise ServicesConfigError(f"unknown service {name!r}")
            if name in trail:
                raise ServicesConfigError("service dependency cycle: " + " -> ".join((*trail, name)))
            if name in out:
                return
            for dep in self.services[name].depends_on:
                visit(dep, (*trail, name))
            out.append(name)

        for name in names:
            visit(name, ())
        return out


def _number(value: Any, where: str, *, low: float, high: float) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not low < float(value) <= high:
        raise ServicesConfigError(f"{where} must be a number above {low:g} and at most {high:g}")
    return float(value)


def _strings(value: Any, where: str) -> tuple[str, ...]:
    if not isinstance(value, list) or not all(isinstance(v, str) and v.strip() for v in value):
        raise ServicesConfigError(f"{where} must be a list of non-empty strings")
    return tuple(value)


def _health(raw: Any, where: str, kind_of_service: str) -> Health:
    if raw is None:
        return Health()
    if not isinstance(raw, dict):
        raise ServicesConfigError(f"{where} must be an object")
    unknown = sorted(set(raw) - {"kind", "path", "command", "interval_s", "timeout_s"})
    if unknown:
        raise ServicesConfigError(f"{where} has unknown field {unknown[0]!r}")
    kind = raw.get("kind", "tcp")
    if kind not in HEALTH_KINDS:
        raise ServicesConfigError(f"{where}.kind must be one of {', '.join(HEALTH_KINDS)}")
    path = raw.get("path", "/")
    if not isinstance(path, str) or not path.startswith("/") or any(c in path for c in "\r\n "):
        raise ServicesConfigError(f"{where}.path must be one URL path that starts with /")
    command = raw.get("command", "")
    if kind == "cmd" and (not isinstance(command, str) or not command.strip()):
        raise ServicesConfigError(f"{where}.command is required for a cmd health check")
    interval = _number(raw.get("interval_s", 0.5), f"{where}.interval_s", low=0.0, high=60.0)
    timeout = _number(raw.get("timeout_s", 15.0), f"{where}.timeout_s", low=0.5, high=180.0)
    return Health(kind, path, str(command or ""), interval, timeout)


def _export(raw: Any, where: str) -> tuple[tuple[str, str], ...]:
    if raw is None:
        return ()
    if not isinstance(raw, dict):
        raise ServicesConfigError(f"{where} must map env names to templates")
    for key, template in raw.items():
        if not isinstance(key, str) or not EXPORT_NAME_RE.match(key):
            raise ServicesConfigError(f"{where} key {key!r} must match {EXPORT_NAME_RE.pattern}")
        if not isinstance(template, str) or not template:
            raise ServicesConfigError(f"{where}.{key} must be a non-empty string")
        for placeholder in EXPORT_RE.findall(template):
            if placeholder not in EXPORT_FIELDS:
                raise ServicesConfigError(f"{where}.{key} uses unknown placeholder {{{placeholder}}}; "
                                          f"use {', '.join('{' + f + '}' for f in EXPORT_FIELDS)}")
    return tuple(sorted(raw.items()))


def render_export(template: str, uri: str, host: str, port: int) -> str:
    values = {"uri": uri, "host": host, "port": str(port)}
    return EXPORT_RE.sub(lambda m: values[m.group(1)], template)


def _spec(name: str, raw: Any) -> ServiceSpec:
    where = f"services.{name}"
    if not isinstance(raw, dict):
        raise ServicesConfigError(f"{where} must be an object")
    unknown = sorted(set(raw) - SERVICE_KEYS)
    if unknown:
        raise ServicesConfigError(f"{where} has unknown field {unknown[0]!r}")
    kind = raw.get("kind")
    if kind not in KINDS:
        raise ServicesConfigError(f"{where}.kind must be one of {', '.join(KINDS)}")
    start, image = raw.get("start", ""), raw.get("image", "")
    build_context = raw.get("build_context", "")
    if not isinstance(build_context, str):
        raise ServicesConfigError(f"{where}.build_context must be a relative path string")
    build_context = build_context.strip()
    if build_context:
        bc_path = Path(build_context)
        if bc_path.is_absolute() or ".." in bc_path.parts:
            raise ServicesConfigError(f"{where}.build_context must be a relative path inside the repository")
    if kind == "process":
        if not isinstance(start, str) or not start.strip():
            raise ServicesConfigError(f"{where}.start is required for a process service")
        if image or build_context or raw.get("args") or raw.get("data_dir"):
            raise ServicesConfigError(f"{where}: image, build_context, args and data_dir are for container services")
    else:
        if not build_context and (not isinstance(image, str) or not IMAGE_RE.match(image)):
            raise ServicesConfigError(f"{where}.image must be a plain image reference")
        if image and (not isinstance(image, str) or not IMAGE_RE.match(image)):
            raise ServicesConfigError(f"{where}.image must be a plain image reference")
        if start or raw.get("build"):
            raise ServicesConfigError(f"{where}: start and build are for process services")
    port = raw.get("port")
    if isinstance(port, bool) or not isinstance(port, int) or not 0 < port < 65536:
        raise ServicesConfigError(f"{where}.port must be the TCP port that the service listens on")
    env = raw.get("env", {})
    if not isinstance(env, dict) or not all(isinstance(k, str) and ENV_NAME_RE.match(k)
                                            and isinstance(v, str) for k, v in env.items()):
        raise ServicesConfigError(f"{where}.env must map upper-case names to strings")
    uri = raw.get("uri", "tcp://{{host}}:{{port}}")
    if not isinstance(uri, str) or not uri.strip():
        raise ServicesConfigError(f"{where}.uri must be a non-empty string")
    data_dir = raw.get("data_dir", "")
    if not isinstance(data_dir, str) or (data_dir and (not data_dir.startswith("/") or ".." in data_dir)):
        raise ServicesConfigError(f"{where}.data_dir must be an absolute in-container path")
    memory = _number(raw.get("memory_gb", 1), f"{where}.memory_gb", low=0.0, high=MAX_MEMORY_GB)
    if kind == "container" and (memory < 1 or memory != int(memory)):
        raise ServicesConfigError(f"{where}.memory_gb must be a whole number of 1 or more for a container")
    health = _health(raw.get("health"), f"{where}.health", kind)
    if kind == "process" and health.kind == "cmd":
        raise ServicesConfigError(f"{where}.health: a cmd health check runs only inside a container; "
                                  "use tcp or http for a process service")
    return ServiceSpec(
        name=name, kind=kind, port=port, start=str(start or ""),
        build=_strings(raw["build"], f"{where}.build") if "build" in raw else (),
        build_context=build_context,
        image=str(image or ""), args=_strings(raw["args"], f"{where}.args") if "args" in raw else (),
        env=tuple(sorted(env.items())), health=health,
        ready_timeout_s=_number(raw.get("ready_timeout_s", 120), f"{where}.ready_timeout_s",
                                low=0.0, high=MAX_READY),
        memory_gb=memory, cpus=_number(raw.get("cpus", 1), f"{where}.cpus", low=0.0, high=MAX_CPUS),
        depends_on=_strings(raw["depends_on"], f"{where}.depends_on") if "depends_on" in raw else (),
        uri=uri, data_dir=data_dir, export=_export(raw.get("export"), f"{where}.export"))


def parse_config(doc: Any) -> ServicesConfig:
    """Validate one parsed services document. Every error names its field."""
    if not isinstance(doc, dict):
        raise ServicesConfigError("the services file must hold a JSON object")
    unknown = sorted(set(doc) - ROOT_KEYS)
    if unknown:
        raise ServicesConfigError(f"unknown root field {unknown[0]!r}")
    if doc.get("version", 1) != 1:
        raise ServicesConfigError("version must be 1")
    raw = doc.get("services")
    if not isinstance(raw, dict) or not raw:
        raise ServicesConfigError("services must be a non-empty object")
    specs: dict[str, ServiceSpec] = {}
    for name, body in raw.items():
        if not isinstance(name, str) or not NAME_RE.match(name):
            raise ServicesConfigError(f"service name {name!r} must match {NAME_RE.pattern}")
        specs[name] = _spec(name, body)
    for spec in specs.values():
        for dep in spec.depends_on:
            if dep not in specs:
                raise ServicesConfigError(f"services.{spec.name}.depends_on names unknown service {dep!r}")
        if spec.kind == "container" and spec.depends_on:
            if len(spec.depends_on) > 1:
                raise ServicesConfigError(
                    f"services.{spec.name}.depends_on: a container service can share a network with at most one container dependency"
                )
            dep_spec = specs[spec.depends_on[0]]
            if dep_spec.kind != "container":
                raise ServicesConfigError(
                    f"services.{spec.name}.depends_on: a container service cannot depend on process service {dep_spec.name!r}"
                )
            if dep_spec.port == spec.port:
                raise ServicesConfigError(
                    f"services.{spec.name}.port collides with shared-network dependency {dep_spec.name!r} on port {spec.port}"
                )
        text = " ".join([*(v for _, v in spec.env), spec.start, *spec.build, *spec.args, spec.uri])
        for ref, _attr in REF_RE.findall(text):
            if ref not in spec.depends_on:
                raise ServicesConfigError(
                    f"services.{spec.name} uses {{{{{ref}.*}}}} but does not list {ref!r} in depends_on")
    exported: dict[str, str] = {}
    for spec in specs.values():
        for key, _template in spec.export:
            if key in exported:
                raise ServicesConfigError(f"services.{spec.name}.export sets {key!r}, which "
                                          f"services.{exported[key]}.export also sets")
            exported[key] = spec.name
    ServicesConfig(specs).order(specs)           # raises on a cycle
    sandbox_doc = doc.get("sandbox", {})
    if not isinstance(sandbox_doc, dict) or sorted(set(sandbox_doc) - {"home_allow"}):
        raise ServicesConfigError("sandbox may hold only home_allow")
    allow = _strings(sandbox_doc["home_allow"], "sandbox.home_allow") if "home_allow" in sandbox_doc else ()
    for entry in allow:
        if entry.startswith("/") or ".." in entry.split("/"):
            raise ServicesConfigError(f"sandbox.home_allow entry {entry!r} must be HOME-relative")
    ttl = _number(doc.get("idle_ttl_s", DEFAULT_IDLE_TTL), "idle_ttl_s", low=0.0, high=86400.0)
    return ServicesConfig(specs, allow, ttl)


def _parse_services_text(text: str) -> ServicesConfig:
    try:
        doc = json.loads(text)
    except ValueError as error:
        raise ServicesConfigError(f"{SERVICES_FILE} is not valid JSON: {error}") from None
    try:
        return parse_config(doc)
    except ServicesConfigError as error:
        raise ServicesConfigError(f"{SERVICES_FILE}: {error}") from None


def load_config(repo: Path | str) -> ServicesConfig | None:
    """Read `.jbi/services.json` from `repo`. None when the file is absent; an error when bad."""
    path = Path(repo) / SERVICES_FILE
    if not path.is_file():
        policy_files.DEFAULT.clear(path)
        return None
    try:
        text = path.read_text(encoding="utf-8")
    except OSError as error:
        raise ServicesConfigError(f"{SERVICES_FILE} is not valid JSON: {error}") from None
    config = _parse_services_text(text)
    policy_files.DEFAULT.seed(path, config, key="services")
    return config


def reload_config(repo: Path | str, *, warn: Callable[[str], None] | None = None) -> ServicesConfig | None:
    """Reload `.jbi/services.json` when changed on disk; keep the last valid config on error."""
    path = Path(repo) / SERVICES_FILE
    return policy_files.DEFAULT.load(path, _parse_services_text, None, key="services", warn=warn)


OVERRIDE_FIELDS = {"env", "depends_on"}


def with_overrides(config: ServicesConfig, *overrides: dict | None, node: str = "") -> ServicesConfig:
    """`config` with per-run and per-task changes of `env` and `depends_on`; a later one wins.

    `{{task.node}}` in a value is the task's node in lower case. A task that tests a feature behind a
    flag needs that flag in its own services only: `.jbi/services.json` is shared by all tasks."""
    specs = dict(config.services)
    for block in overrides:
        if block is not None and not isinstance(block, dict):
            raise ServicesConfigError("service_overrides must map service names to objects")
        for name, change in (block or {}).items():
            if name not in specs:
                raise ServicesConfigError(f"service_overrides names unknown service {name!r}")
            if not isinstance(change, dict) or set(change) - OVERRIDE_FIELDS:
                raise ServicesConfigError(f"service_overrides.{name} accepts only {', '.join(sorted(OVERRIDE_FIELDS))}")
            env, deps = change.get("env") or {}, change.get("depends_on") or []
            if not isinstance(env, dict) or not all(isinstance(k, str) and EXPORT_NAME_RE.match(k)
                                                    and isinstance(v, str) for k, v in env.items()):
                raise ServicesConfigError(f"service_overrides.{name}.env must map env names to strings")
            if not isinstance(deps, list) or not all(isinstance(d, str) for d in deps):
                raise ServicesConfigError(f"service_overrides.{name}.depends_on must be a list of names")
            merged = {**dict(specs[name].env), **{k: v.replace("{{task.node}}", node.lower()) for k, v in env.items()}}
            specs[name] = replace(specs[name], env=tuple(merged.items()),
                                  depends_on=tuple(dict.fromkeys([*specs[name].depends_on, *deps])))
    out = ServicesConfig(specs, config.home_allow, config.idle_ttl_s)
    out.order(specs)
    return out


def port_clash(config: ServicesConfig, names: Iterable[str]) -> tuple[str, str] | None:
    """Two different services of `names`, dependencies included, that listen on one port, or None.

    A fence forwards 127.0.0.1:<port> to one socket, so the second service cannot bind and its health
    check reads the first one (2026-12-25: S01-B5b held `ui` and `ui-prod`)."""
    holder: dict[int, str] = {}
    pending, seen = list(names), set()
    while pending:
        name = pending.pop(0)
        spec = config.services.get(name)
        port = getattr(spec, "port", None)
        if name in seen or port is None:
            continue
        seen.add(name)
        pending.extend(spec.depends_on)
        if holder.setdefault(port, name) != name:
            return holder[port], name
    return None


def validate_task_services(config: ServicesConfig | None, tasks: dict) -> None:
    """Every name that a task lists must exist in the configuration."""
    for tid, task in (tasks or {}).items():
        names = (task or {}).get("services")
        if not names:
            continue
        if not isinstance(names, list) or not all(isinstance(n, str) and n for n in names):
            raise ServicesConfigError(f"task {tid!r} field 'services' must be a list of names")
        if config is None:
            raise ServicesConfigError(f"task {tid!r} lists services but {SERVICES_FILE} is absent")
        config.order(names)
        clash = port_clash(config, names)
        if clash:
            raise ServicesConfigError(f"task {tid!r} lists {clash[0]!r} and {clash[1]!r}, and both listen on "
                                      f"port {config.services[clash[1]].port}; keep one")


def missing_capabilities(config: ServicesConfig | None, names: Iterable[str]) -> list[str]:
    """The listed names that `.jbi/services.json` does not declare. All of them when the file
    is absent. A task with a missing capability cannot run, and a retry cannot help it."""
    listed = [str(n) for n in names or ()]
    if config is None:
        return listed
    return [n for n in listed if n not in config.services]


def env_names(config: ServicesConfig | None) -> set[str]:
    """Every variable name that a service exports or sets in its `env` map."""
    if config is None:
        return set()
    return {key for spec in config.services.values() for key, _ in (*spec.export, *spec.env)}


ECONNREFUSED_RE = re.compile(r"ECONNREFUSED 127\.0\.0\.1:(\d+)")
def environment_reason(output: str, names: Iterable[str] = (), *, acceptance_output: bool = True) -> str | None:
    """The environment reason of a failure output, or None when the failure is not one.

    A reason is one of three fixed texts: "capability missing" and "services did not start" (JBI's
    own phrases) and a refused connection to 127.0.0.1:<port>. The first matching line decides, and
    the reason text is stable across attempts, so two failures compare equal.

    No variable name is read from output (verifier findings F1, 2026-11-30): free agent prose, jest
    titles and code frames such as `throw new Error('X is required')` made every text rule give false
    reasons. A variable that a task reads and does not get is found BEFORE the task runs, from its
    files (`Supervisor._unlisted_service_preflight`, dag-lint L016). `names` and `acceptance_output`
    stay for callers and have no effect."""
    del names, acceptance_output
    for line in str(output or "").splitlines():
        lower = line.lower()
        if "capability missing" in lower:
            return "capability missing"
        if "services did not start" in lower:
            return "services did not start"
        refused = ECONNREFUSED_RE.search(line)
        if refused:
            return f"ECONNREFUSED 127.0.0.1:{refused.group(1)}"
    return None


GATE_WAIT_MAX_S = 900.0


TURN_AFTER_S = 600.0        # a start that waited so long gets the next room before all later starts
TURN_LIVE_S = 90.0          # a start that did not ask again in this time does not hold the line
TURN_KEEP_S = 3600.0        # but it keeps its place for this time (a wait for a model slot, a restart)


def gate_is_full(detail: str) -> bool:
    """True when GATE refused a job only because the machine has no room at this time."""
    if service_hold.is_hold(detail):        # the host holds each start for some minutes: wait for it in the same way
        return True
    low = str(detail or "").lower()
    if "gate refused" not in low:
        return False
    return any(tok in low for tok in (
        "held for a higher-priority",
        "insufficient",
        "not enough",
        "cpus: free",
        "memory: free",
        "free cpu",
        "free memory",
        "exceeds free",
        "committed ",
        "capacity",
        "memavailable",
        "ledger free",
        "margin ",
        "headroom",
    ))


def substitute(text: str, deps: dict[str, dict[str, str]], own: dict[str, str]) -> str:
    """Replace `{{svc.attr}}` with a dependency value and `{{attr}}` with an own value."""
    def ref(match: re.Match) -> str:
        if match.group(1) not in deps:
            raise ServiceError(f"no endpoint for service {match.group(1)!r}")
        return str(deps[match.group(1)][match.group(2)])
    return OWN_RE.sub(lambda m: str(own.get(m.group(1), m.group(0))), REF_RE.sub(ref, text))


# ---- host bridges ------------------------------------------------------------------------


def _close(*socks: socket.socket) -> None:
    for s in socks:
        try:
            s.close()
        except OSError:
            pass


def _pipe(a: socket.socket, b: socket.socket, stop: threading.Event) -> None:
    try:
        poller, by_fd = select.poll(), {a.fileno(): a, b.fileno(): b}      # `select` refuses a descriptor over 1023
        for fd in by_fd:
            poller.register(fd, select.POLLIN)
        while not stop.is_set():
            for fd, _event in poller.poll(1000):
                src = by_fd[fd]
                data = src.recv(65536)
                if not data:
                    return
                (b if src is a else a).sendall(data)
    except OSError:
        return
    finally:
        _close(a, b)


class Bridge:
    """A host unix listener. Each connection goes to `dial()`: a socket, or a pipe runner."""

    def __init__(self, path: Path, dial: Callable[[], Any], name: str):
        self.path, self.dial, self.name = Path(path), dial, name
        self.stop = threading.Event()
        self._count, self._count_lock = 0, threading.Lock()
        self._said: dict[str, float] = {}
        tmp = self.path.with_name(self.path.name + ".tmp")
        for stale in (tmp, self.path):
            try:
                stale.unlink()
            except FileNotFoundError:
                pass
        self.listener = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        self.listener.bind(str(tmp))
        os.chmod(tmp, 0o600)
        self.listener.listen(64)
        self.listener.settimeout(0.5)
        os.replace(tmp, self.path)
        self.thread = threading.Thread(target=self._serve, name=f"jbi-svc-bridge-{name}", daemon=True)
        self.thread.start()

    def _serve(self) -> None:
        while not self.stop.is_set():
            try:
                client, _ = self.listener.accept()
            except socket.timeout:
                continue
            except OSError as error:
                if self.stop.is_set() or self.listener.fileno() < 0:
                    return
                self._say("accept", f"cannot accept a connection, and tries again: {error}")
                self.stop.wait(0.2)         # no free descriptor (2026-12-31): the service must not end here
                continue
            if self._count >= MAX_CONNECTIONS:      # only this thread adds
                self._say("cap", f"{MAX_CONNECTIONS} connections are open, so the next one is refused. "
                                 "Look for a client that does not close its connections")
                _close(client)
                continue
            try:
                upstream = self.dial()
            except Exception as error:
                self._say("dial", f"a connection is refused: {type(error).__name__}: {error}")
                _close(client)
                continue
            with self._count_lock:
                self._count += 1
            threading.Thread(target=self._carry, args=(client, upstream), daemon=True).start()

    def _carry(self, client: socket.socket, upstream: Any) -> None:
        try:
            if isinstance(upstream, socket.socket):
                _pipe(client, upstream, self.stop)
            else:
                upstream(client, self.stop)
        finally:
            with self._count_lock:
                self._count -= 1

    def _say(self, kind: str, text: str) -> None:
        """One line a minute for each kind of fault."""
        now = time.monotonic()
        if now - self._said.get(kind, float("-inf")) >= 60:
            self._said[kind] = now
            print(f"[jbi.services] {self.name} ({self.path.parent.name}): {text}", file=sys.stderr, flush=True)

    def close(self) -> None:
        self.stop.set()
        _close(self.listener)
        try:
            self.path.unlink()
        except OSError:
            pass
        self.thread.join(timeout=2)


def unix_dialer(path: Path) -> Callable[[], socket.socket]:
    raw = str(path)
    if len(raw.encode("utf-8")) >= 108:
        raise ValueError(f"AF_UNIX socket path exceeds 107 bytes ({len(raw.encode('utf-8'))}): {raw}")

    def dial() -> socket.socket:
        s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        s.settimeout(10)
        s.connect(raw)
        s.settimeout(None)
        return s
    return dial


def exec_dialer(container: str, port: int, docker: str, relay: tuple[str, ...] = ("/jbi/busybox", "nc")
                ) -> Callable[[], Callable]:
    """Each connection runs `docker exec -i <c> <relay> 127.0.0.1 <port>`.

    The container has a loopback interface only, so this exec is the one path into it."""
    def dial() -> Callable:
        proc = subprocess.Popen([docker, "exec", "-i", container, *relay, "127.0.0.1", str(port)],
                                stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)

        def run(client: socket.socket, stop: threading.Event) -> None:
            def upward() -> None:
                try:
                    while not stop.is_set():
                        data = client.recv(65536)
                        if not data:
                            break
                        proc.stdin.write(data)
                        proc.stdin.flush()
                except (OSError, ValueError):
                    pass
                finally:
                    try:
                        proc.stdin.close()
                    except OSError:
                        pass
            reader = threading.Thread(target=upward, daemon=True)
            reader.start()
            try:
                # A client can end its input and still read the answer. POLLHUP comes only when it is gone. A
                # server that ignores the end of the input then held the relay and its descriptors for ever.
                poller, out = select.poll(), proc.stdout.fileno()
                poller.register(out, select.POLLIN)
                poller.register(client, 0)
                while not stop.is_set():
                    ready = dict(poller.poll(1000))
                    if out in ready:
                        data = os.read(out, 65536)
                        if not data:
                            break
                        client.sendall(data)
                    elif ready:
                        proc.wait(CLIENT_GONE_S)
                        break
            except (OSError, ValueError, subprocess.TimeoutExpired):
                pass
            finally:
                proc.kill()
                proc.wait()
                # A close alone does not reach the client while `upward` waits on the same socket.
                with contextlib.suppress(OSError):
                    client.shutdown(socket.SHUT_RDWR)
                reader.join()
                _close(client)
        return run
    return dial


# ---- snapshots ---------------------------------------------------------------------------


def _git_env(index: Path | None = None) -> dict[str, str]:
    env = {k: v for k, v in os.environ.items() if k in ("PATH", "HOME", "LANG", "TZ")}
    env.update(GIT_CONFIG_NOSYSTEM="1", GIT_TERMINAL_PROMPT="0", GIT_OPTIONAL_LOCKS="0",
               GIT_CONFIG_GLOBAL=os.devnull)
    if index is not None:
        env["GIT_INDEX_FILE"] = str(index)
    return env


def snapshot_tree(worktree: Path, dest: Path, *, commit: str | None = None) -> Path:
    """Copy a task's files into `dest`. The worktree, its index and every ref stay unchanged.

    `commit=None` copies the CURRENT files: each tracked path and each untracked path that
    is not ignored, read through a temporary COPY of the index, so the real index never
    changes and no object, ref or stash is written. `commit=<sha>` exports that commit.
    Directories that `link_ignored_deps` linked (`.jbi-linked-deps`) are copied as links."""
    from .worktrees import inside, registered_git
    source = Path(os.path.realpath(worktree))
    dest = Path(dest)
    dest.mkdir(parents=True, exist_ok=True)
    own = registered_git(source)
    if own is None:
        raise ServiceError("the .git entry of the worktree does not lead to its registered Git folder")
    git_dir, common = own
    base = ["git", "--no-optional-locks", "-c", "core.hooksPath=/dev/null", "-c", "core.fsmonitor=false",
            "-c", "core.untrackedCache=false", f"--git-dir={git_dir}", f"--work-tree={source}"]
    if commit is not None:
        if not re.fullmatch(r"[0-9a-f]{7,64}", commit):
            raise ServiceError("source commit must be a hex sha")
        env = _git_env()
        env["GIT_COMMON_DIR"] = str(common)
        archive = subprocess.run(base + ["archive", "--format=tar", commit], capture_output=True, env=env,
                                 stdin=subprocess.DEVNULL, timeout=300)
        if archive.returncode != 0:
            raise ServiceError(f"cannot export commit {commit}: {archive.stderr.decode(errors='replace')[-300:]}")
        untar = subprocess.run(["tar", "-x", "--no-same-owner", "-C", str(dest)], input=archive.stdout,
                               capture_output=True, timeout=300)
        if untar.returncode != 0:
            raise ServiceError("cannot unpack the source commit")
    else:
        with tempfile.TemporaryDirectory(prefix="jbi-svc-index-") as tmp:
            index = Path(tmp) / "index"
            if (git_dir / "index").is_file():
                shutil.copyfile(git_dir / "index", index)
            env = _git_env(index)
            env["GIT_COMMON_DIR"] = str(common)
            listed = subprocess.run(base + ["ls-files", "-z", "--cached", "--others", "--exclude-standard"],
                                    capture_output=True, env=env, stdin=subprocess.DEVNULL, timeout=300)
        if listed.returncode != 0:
            raise ServiceError("cannot list the worktree files: " + listed.stderr.decode(errors="replace")[-300:])
        for raw in sorted(set(listed.stdout.split(b"\0"))):
            rel = raw.decode("utf-8", "surrogateescape")
            if not rel or rel.startswith("/") or ".." in rel.split("/"):
                continue
            src, dst = source / rel, dest / rel
            if not os.path.lexists(src) or not inside(source, src.parent):
                continue                         # deleted in the worktree: not in the snapshot
            dst.parent.mkdir(parents=True, exist_ok=True)
            if os.path.islink(src):
                target = os.readlink(src)
                resolved = Path(os.path.normpath(src.parent / target))
                if not os.path.isabs(target) and (resolved == source or source in resolved.parents):
                    os.symlink(target, dst)      # an escaping symlink never enters a snapshot
            elif src.is_file():
                shutil.copy2(src, dst, follow_symlinks=False)
    # Only the dependency dirs that the HOST linked (its record, never a worktree marker)
    # enter the snapshot (fix1 F8). The process fence binds their targets from that record.
    from claude_mux_lite.sandbox import read_deps_record
    record = read_deps_record(source) or {}
    for rel in record.get("marker_dirs") or []:
        if not isinstance(rel, str) or rel.startswith("/") or ".." in rel.split("/"):
            continue
        current, target_dir = source / rel, dest / rel
        if current.is_dir() and not current.is_symlink() and inside(source, current) and not os.path.lexists(target_dir):
            target_dir.parent.mkdir(parents=True, exist_ok=True)
            shutil.copytree(current, target_dir, symlinks=True)
    return dest


# ---- GATE --------------------------------------------------------------------------------


class Gate:
    """The admission seam. `run` returns a job id, or raises ServiceError with GATE's refusal."""

    def __init__(self, binary: str | None = None):
        self.binary = binary or shutil.which("gatectl") or "gatectl"

    def run(self, name: str, command: str, cap_gb: float, cpus: float) -> str:
        try:
            proc = subprocess.run([self.binary, "run", name, command, f"{cap_gb:g}", f"{cpus:g}"],
                                  capture_output=True, text=True, stdin=subprocess.DEVNULL, timeout=120)
        except (OSError, subprocess.TimeoutExpired) as error:
            raise ServiceError(f"GATE is unreachable for {name}: {error}") from None
        try:
            doc = json.loads(proc.stdout or "{}")
        except ValueError:
            doc = {}
        jid = doc.get("id") if isinstance(doc, dict) else None
        if proc.returncode != 0 or not jid:
            reason = (doc.get("message") if isinstance(doc, dict) else None) \
                or ((proc.stdout or "") + (proc.stderr or "")).strip() or f"rc {proc.returncode}"
            raise ServiceError(f"GATE refused {name}: {reason}"[:800])
        return str(jid)

    def memory_killed(self, jobs: Iterable[str]) -> set[str]:
        """The jobs that the kernel stopped at their memory limit. Empty when GATE does not answer."""
        try:
            proc = subprocess.run([self.binary, "status", "--json"], capture_output=True, text=True,
                                  stdin=subprocess.DEVNULL, timeout=30)
            finished = json.loads(proc.stdout or "{}").get("finished") or []
        except (OSError, subprocess.TimeoutExpired, ValueError, AttributeError):
            return set()
        wanted = {str(j) for j in jobs}
        return {str(row.get("id")) for row in finished if isinstance(row, dict)
                and str(row.get("id")) in wanted and "oom-kill" in str(row.get("verdict") or "")}

    def container_killed(self, jobs: Iterable[str]) -> set[str]:
        """The container jobs that ended by SIGKILL (exit code 137). JBI asks only for services that it did not stop.

        The kernel counts a container apart from its GATE unit, so GATE reports "exit-code, rc 137" and never
        "oom-kill". GATE also lists its last ten jobs only and clears the unit, so the journal answers here
        (2026-12-26: 83 test databases killed at 1 GB in one day, and no fault was reported)."""
        killed = set()
        for job in {str(j) for j in jobs}:
            try:
                proc = subprocess.run(["journalctl", "--user", "--unit", f"gate-job-{job}.service", "--output", "cat",
                                       "--no-pager", "--lines", "50"], capture_output=True, text=True,
                                      stdin=subprocess.DEVNULL, timeout=20)
            except (OSError, subprocess.TimeoutExpired):
                continue
            if "status=137" in (proc.stdout or ""):
                killed.add(job)
        return killed

    def free(self) -> tuple[float, float] | None:
        """The free memory (GB) and CPUs of the GATE budget; no room while a CI job waits. None: GATE is unreadable."""
        try:
            proc = subprocess.run([self.binary, "status", "--json"], capture_output=True, text=True,
                                  stdin=subprocess.DEVNULL, timeout=20)
            doc = json.loads(proc.stdout or "{}")
            waiting = doc.get("waiting") or []
            rows = waiting.values() if isinstance(waiting, dict) else waiting
            if any(isinstance(row, dict) and str(row.get("name") or "").startswith("ci-train") for row in rows):
                return 0.0, 0.0
            return (float(doc["budget_gb"]) - float(doc["committed_gb"]),
                    float(doc["cpu_budget"]) - float(doc["committed_cpus"]))
        except (OSError, ValueError, KeyError, TypeError, AttributeError, subprocess.TimeoutExpired):
            return None

    def held_by_jbi(self) -> float:
        """The memory (GB) of all JBI services in GATE: what can become free without an end of CI or a model."""
        try:
            proc = subprocess.run([self.binary, "status", "--json"], capture_output=True, text=True,
                                  stdin=subprocess.DEVNULL, timeout=20)
            return sum(float(job.get("mem_cap_gb") or 0) for job in json.loads(proc.stdout or "{}").get("jobs") or []
                       if str(job.get("name") or "").startswith("jbi-svc-"))
        except (OSError, ValueError, TypeError, AttributeError, subprocess.TimeoutExpired):
            return 0.0

    def ci_waits(self) -> bool:
        """True when a CI job waits for capacity. An unreadable GATE says False: then nothing changes."""
        try:
            proc = subprocess.run([self.binary, "status", "--json"], capture_output=True, text=True,
                                  stdin=subprocess.DEVNULL, timeout=20)
            waiting = json.loads(proc.stdout or "{}").get("waiting") or []
        except (OSError, ValueError, AttributeError, subprocess.TimeoutExpired):
            return False
        rows = waiting.values() if isinstance(waiting, dict) else waiting
        return any(isinstance(row, dict) and str(row.get("name") or "").startswith("ci-train") for row in rows)

    def stop(self, job: str) -> tuple[bool, str]:
        try:
            proc = subprocess.run([self.binary, "stop", str(job)], capture_output=True, text=True,
                                  stdin=subprocess.DEVNULL, timeout=120)
        except (OSError, subprocess.TimeoutExpired) as error:
            return False, str(error)
        text = ((proc.stdout or "") + (proc.stderr or "")).strip()
        return proc.returncode == 0 or "no job id or name" in text, text


# ---- leases ------------------------------------------------------------------------------


@dataclass
class Running:
    spec: ServiceSpec
    gate_id: str
    log: Path
    socket: Path
    uri: str
    container: str | None = None
    built_image: str | None = None
    bridges: list[Bridge] = field(default_factory=list)
    listen_dir: Path | None = None
    snapshot: Path | None = None
    relay: tuple[str, ...] = ("/jbi/busybox", "nc")


def rmtree_force(path: Path) -> None:
    """Remove a directory tree without following symlinks, restoring write bits only on PermissionError."""
    target = Path(path)
    if not target.exists() and not target.is_symlink():
        return
    if target.is_symlink() or target.is_file():
        try:
            target.unlink()
        except OSError:
            pass
        return

    def _on_exc(func, failed_path: str, exc: BaseException) -> None:
        if isinstance(exc, FileNotFoundError):
            return
        parent = os.path.dirname(failed_path)
        if parent and not os.path.islink(parent):
            try:
                os.chmod(parent, 0o700)
            except OSError:
                pass
        chmod_ok = False
        if not os.path.islink(failed_path):
            try:
                os.chmod(failed_path, 0o700)
                chmod_ok = True
            except OSError:
                pass
        try:
            if func in (os.scandir, os.listdir):
                if chmod_ok:
                    rmtree_force(Path(failed_path))
            else:
                func(failed_path)
        except OSError:
            pass

    if sys.version_info >= (3, 12):
        shutil.rmtree(target, onexc=_on_exc)
    else:
        shutil.rmtree(target, onerror=lambda f, p, ei: _on_exc(f, p, ei[1]))


@dataclass
class Lease:
    task: str
    lease_id: str
    root: Path
    sock_dir: Path
    running: dict[str, Running] = field(default_factory=dict)
    # The worktree whose host deps record the process fences of this lease use.
    worktree: Path | None = None
    last_used: float = 0.0
    # A pinned lease keeps its socket directory after `down`: an agent fence already names
    # that path. Only `end_task` (or `stop_all`) removes a pinned lease.
    pinned: bool = False
    # An acceptance run holds the lease, also while it waits for a heavy-test slot. The idle reaper leaves it.
    in_use: bool = False

    def endpoints(self) -> dict[str, dict]:
        return {n: {"uri": r.uri, "host": "127.0.0.1", "port": r.spec.port, "gate_id": r.gate_id}
                for n, r in self.running.items()}

    def env(self) -> dict[str, str]:
        out: dict[str, str] = {}
        for name, r in self.running.items():
            key = name.upper().replace("-", "_")
            out[f"JBI_SVC_{key}_URI"] = r.uri
            out[f"JBI_SVC_{key}_PORT"] = str(r.spec.port)
            for env_name, template in r.spec.export:
                out[env_name] = render_export(template, r.uri, "127.0.0.1", r.spec.port)
        return out


def _busybox() -> Path:
    for candidate in ("/bin/busybox", "/usr/bin/busybox"):
        path = Path(candidate)
        try:
            data = path.read_bytes()[:4096]
        except OSError:
            continue
        if data[:4] == b"\x7fELF" and b"/lib/ld-" not in data and b"/lib64/ld-" not in data:
            return path
    raise ServiceError("a static busybox (package busybox-static) is required for container services")


def tcp_relay() -> Path | None:
    """The static relay for service containers, built one time from its source. None without a compiler:
    the bridge then uses `busybox nc`, which works and adds 41 ms to each message over 1 KB."""
    digest = hashlib.sha256(RELAY_SOURCE.read_bytes()).hexdigest()[:12]
    out = Path.home() / ".cache" / "jbi" / f"tcp-relay-{digest}"
    if out.is_file():
        return out
    tmp = out.with_name(f"{out.name}.{os.getpid()}.{threading.get_ident()}.tmp")
    try:
        out.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(["cc", "-static", "-O2", "-o", str(tmp), str(RELAY_SOURCE)],
                       check=True, capture_output=True, timeout=60)
        os.chmod(tmp, 0o755)
        os.replace(tmp, out)
    except (OSError, subprocess.SubprocessError):
        tmp.unlink(missing_ok=True)
        return None
    return out


def _tail(path: Path, lines: int) -> str:
    try:
        data = Path(path).read_text(encoding="utf-8", errors="replace")
    except OSError:
        return ""
    return "\n".join(data.splitlines()[-max(1, min(int(lines), 400)):])[-LOG_TAIL:]


def _connect(path: Path, payload: bytes | None = None, timeout: float = 2.0) -> bytes | None:
    s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    s.settimeout(timeout)
    try:
        s.connect(str(path))
        if payload is None:
            return b""
        s.sendall(payload)
        return s.recv(64)
    except OSError:
        return None
    finally:
        _close(s)


class ServiceManager:
    """One per run. Starts leases, records GATE ids, stops leases. Thread-safe."""

    def __init__(self, run_dir: Path, *, run_id: str, gate: Gate | None = None,
                 record: Callable[[list[dict]], None] | None = None,
                 clock: Callable[[], float] = time.monotonic, home_allow: Iterable[str] = (),
                 docker: str | None = None, socket_root: Path | None = None):
        self.run_dir = Path(run_dir)
        self.run_id = re.sub(r"[^A-Za-z0-9-]", "-", str(run_id))[-16:] or "run"
        self.gate = gate or Gate()
        self.record = record
        self.clock = clock
        self.home_allow = tuple(home_allow)
        self.docker = docker or shutil.which("docker") or "docker"
        self.socket_root = Path(socket_root or os.environ.get(SOCKET_ROOT_ENV) or "/tmp")
        self.leases: dict[str, Lease] = {}
        self._lock = threading.RLock()
        self._task_locks: dict[str, threading.Lock] = {}
        self._jobs: dict[str, dict] = {}
        self._warm_pool: dict[str, list[tuple[Running, float]]] = {}
        self._reaper: threading.Thread | None = None
        self._stopping = threading.Event()
        self.starts_dir = Path(os.environ.get("JBI_SERVICE_STARTS_DIR") or Path.home() / ".just-build-it" / "service-starts")
        self._starts: dict[str, dict] = {}      # task -> its open reservation

    @contextlib.contextmanager
    def room(self, task: str, names: Iterable[str], *, config: ServicesConfig, rebuild: bool = False):
        """Hold room in GATE for every service of one start, or refuse before the first service starts.

        2026-12-27: three tasks each started a part of their services, met a full GATE, stopped that part and
        began again. They took the memory from each other for 30 minutes, and none could start. The reservation
        is a locked file that every run reads. The kernel frees the lock when a run ends. GATE still decides.

        `rebuild`: the caller stops the code-backed services of the task inside this context and starts them
        again, so their memory stays reserved between the stop and the start. A start that GATE refuses half-way
        keeps its place in the line. 2026-12-28: D06-B4h waited a day for 24 GB, got it, stopped its servers for
        the acceptance, and other tasks took the 18 GB; it then waited two hours behind them."""
        with self._lock:
            lease = self.leases.get(task)
            holds = bool(lease and lease.running)
            again = [r.spec for r in lease.running.values() if r.spec.kind == "process" or r.spec.build_context] \
                if rebuild and lease else []
            have = (set(lease.running) if lease else set()) - {s.name for s in again}
            specs = [config.services[n] for n in config.order(list(names)) if n not in have]
            if specs:                           # also for a pooled container, and before a rebuild stops a server
                self._refuse_during_hold()
            specs = [s for s in specs if not (_is_poolable(s) and self._warm_pool.get(s.name))]
        free = self.gate.free() if specs else None
        if free is None or task in self._starts:
            yield
            return
        self.starts_dir.mkdir(parents=True, exist_ok=True)
        path = self.starts_dir / f"{self.run_id}-{re.sub(r'[^A-Za-z0-9-]', '-', task)}.json"
        with open(self.starts_dir / "lock", "a") as guard:
            fcntl.flock(guard, fcntl.LOCK_EX)
            gb, cpus = self.gate.free() or free
            for other in self.starts_dir.glob("*.json"):
                with contextlib.suppress(OSError, ValueError, KeyError), open(other, "r+") as held:
                    try:
                        fcntl.flock(held, fcntl.LOCK_EX | fcntl.LOCK_NB)
                        other.unlink()                      # its run ended
                    except BlockingIOError:
                        doc = json.loads(held.read())
                        gb, cpus = gb - doc["gb"], cpus - doc["cpus"]
            need = {"gb": sum(s.memory_gb for s in specs), "cpus": sum(s.cpus for s in specs)}
            turn = path.with_suffix(".wait")
            first = None if holds else self._first_in_line(turn, gb)
            if first:
                self._wait_in_line(turn, need["gb"])
                raise ServiceError(f"GATE refused {', '.join(s.name for s in specs)} together: {need['gb']:g}G exceeds free "
                                   f"budget 0G, because {gb:.1f}G is kept for {first}, which waits longer")
            own = {"gb": sum(s.memory_gb for s in again), "cpus": sum(s.cpus for s in again)}
            fits = need["gb"] <= max(gb, 0) + own["gb"] + 1e-6 and need["cpus"] <= max(cpus, 0) + own["cpus"] + 1e-6
            if not fits:
                self._wait_in_line(turn, need["gb"])
                raise ServiceError(f"GATE refused {', '.join(s.name for s in specs)} together: {need['gb']:g}G and "
                                   f"{need['cpus']:g} CPUs exceeds free budget {max(gb, 0):.1f}G and {max(cpus, 0):.1f} CPUs")
            handle = open(path, "w+")
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
            late = [s for s in specs if any(config.services[d].kind == "process" for d in s.depends_on)]
            self._starts[task] = {"handle": handle, **need, "late": late, "holds": {}}
            self._write_start(task)
        try:
            if not again:                       # a rebuild first stops its servers: see stop_code_backed
                self._take_holds(task)
            yield
        except ServiceError as error:
            if gate_is_full(str(error)):
                self._wait_in_line(turn, need["gb"])
            raise
        else:
            turn.unlink(missing_ok=True)
        finally:
            for name in list(self._starts[task]["holds"]):
                self._release_hold(task, name)
            with self._lock:
                self._starts.pop(task)
                path.unlink(missing_ok=True)
                handle.close()

    def _take_holds(self, task: str) -> None:
        """Hold the memory of each server that starts only after the build of another server, in GATE itself.

        CI does not read the reservations of JBI. 2026-12-29: D06-B4h had room for 24 GB, CI took 16 GB while its
        backend was built, and GATE then refused `ui-prod`: the whole start began again, four times in one day."""
        start = getattr(self, "_starts", {}).get(task)
        for spec in (start or {}).get("late", ()):
            if spec.name in start["holds"]:
                continue
            safe = re.sub(r"[^A-Za-z0-9-]", "-", task)[:20]
            gid = self._gate_run(f"jbi-svc-{self.run_id}-{safe}-{spec.name}-hold", "exec sleep 3600", spec.memory_gb, spec.cpus)
            with self._lock:
                start["holds"][spec.name] = (gid, spec)
                self._jobs[gid] = {"task": task, "service": f"{spec.name}-hold", "lease": None, "container": None}
                start["gb"], start["cpus"] = start["gb"] - spec.memory_gb, start["cpus"] - spec.cpus
                self._write_start(task)
                self._publish()

    def _release_hold(self, task: str, name: str) -> None:
        """Give the held memory back, directly before the server itself asks for it."""
        with self._lock:
            start = self._starts.get(task)
            gid, spec = (start or {}).get("holds", {}).pop(name, (None, None))
            if gid is None:
                return
            start["gb"], start["cpus"] = start["gb"] + spec.memory_gb, start["cpus"] + spec.cpus
            self._write_start(task)
        if self.gate.stop(gid)[0]:
            self._unregister(gid)

    def _wait_in_line(self, turn: Path, gb: float) -> None:
        """Record that this start waits. The first time stays while the task asks again. The caller holds the lock."""
        now, since = time.time(), None
        with contextlib.suppress(OSError, ValueError, KeyError, TypeError):
            if now - turn.stat().st_mtime < TURN_KEEP_S:
                since = float(json.loads(turn.read_text())["since"])
        turn.write_text(json.dumps({"since": since or now, "gb": gb}))

    def _first_in_line(self, mine: Path, free_gb: float) -> str | None:
        """The start that waited longest, when this one must leave the free room to it.

        2026-12-28: D06-B4h needed 24 GB and was refused about 240 times in one day, because smaller starts took
        each part that became free. A start keeps the room only after TURN_AFTER_S, while it still asks, and when
        the end of other JBI services can give it enough. A task that already holds a service never waits here:
        it could hold what the first one needs. The caller holds the lock."""
        now, rows = time.time(), []
        for path in self.starts_dir.glob("*.wait"):
            with contextlib.suppress(OSError, ValueError, KeyError, TypeError):
                doc, age = json.loads(path.read_text()), now - path.stat().st_mtime
                if age > TURN_KEEP_S:
                    path.unlink(missing_ok=True)
                elif path == mine or (age <= TURN_LIVE_S and not path.with_suffix(".json").exists()):
                    rows.append((float(doc["since"]), path, float(doc["gb"])))
        if not rows:
            return None
        reach = free_gb + self.gate.held_by_jbi()
        for since, path, gb in sorted(rows, key=lambda row: (row[0], row[1].name)):
            if path == mine or now - since < TURN_AFTER_S:
                return None
            if gb <= reach + 1e-6:
                return path.stem
        return None

    def _write_start(self, task: str) -> None:
        """Store what the start still needs. A shorter text is padded, so a reader never sees half a number."""
        start = self._starts[task]
        text = json.dumps({"gb": round(max(start["gb"], 0), 3), "cpus": round(max(start["cpus"], 0), 3)})
        os.pwrite(start["handle"].fileno(), text.ljust(80).encode(), 0)

    # -- bookkeeping --
    def gate_ids(self) -> list[str]:
        with self._lock:
            return sorted(self._jobs)

    def jobs(self) -> list[dict]:
        with self._lock:
            return [{"id": gid, **meta} for gid, meta in sorted(self._jobs.items())]

    def _publish(self) -> None:
        """Hand the live job list to the run's record. A record failure is loud: a GATE id that
        state does not hold is a job that a resume can never stop. The caller holds the lock,
        so a slow writer can never store an older list over a newer one (fix1 F2)."""
        if self.record is not None:
            self.record(self.jobs())

    def _register(self, gid: str, lease: Lease, spec: ServiceSpec, container: str | None) -> None:
        with self._lock:
            self._jobs[gid] = {"task": lease.task, "service": spec.name, "lease": lease.lease_id,
                               "container": container}
            if lease.task in self._starts:                  # GATE counts this service from now on
                self._starts[lease.task]["gb"] -= spec.memory_gb
                self._starts[lease.task]["cpus"] -= spec.cpus
                self._write_start(lease.task)
            self._publish()

    def _unregister(self, gid: str) -> None:
        with self._lock:
            self._jobs.pop(gid, None)
            self._publish()

    def _task_lock(self, task: str) -> threading.Lock:
        with self._lock:
            return self._task_locks.setdefault(task, threading.Lock())

    # -- public API --
    def up(self, task: str, names: Iterable[str], source: str, *, config: ServicesConfig,
           worktree: Path, beat: Callable[[str], None] | None = None) -> Lease:
        """Start `names` and their dependencies for `task`, in dependency order. Return the lease.

        `source` is "worktree" (the task's current files) or "commit:<sha>"."""
        if self._stopping.is_set():
            raise ServiceError("the run is stopping; no service starts")
        text = str(source or "worktree")
        commit = None
        if text.startswith("commit:"):
            commit = text.split(":", 1)[1].strip()
            if not re.fullmatch(r"[0-9a-f]{7,64}", commit):
                raise ServiceError("source commit must be a hex sha")
        elif text != "worktree":
            raise ServiceError("source must be 'worktree' or 'commit:<sha>'")
        wanted = config.order(list(names))
        beat = beat or (lambda _msg: None)
        with self._task_lock(task):
            with self._lock:
                lease = self.leases.get(task) or self._new_lease(task)
                self.leases[task] = lease
            lease.last_used = self.clock()
            lease.worktree = Path(worktree)
            snapshot: Path | None = None
            try:
                for name in wanted:
                    spec = config.services[name]
                    if name in lease.running and lease.running[name].container and not self._alive(lease.running[name]):
                        beat(f"{name} died; start it again")
                        self._stop_one(lease.running.pop(name))
                    if name in lease.running:
                        if _is_poolable(spec) and str(source).startswith("commit:"):
                            existing = lease.running[name]
                            if self._wipe_pooled_container(existing):
                                continue
                            lease.running.pop(name, None)
                            self._stop_one(existing)
                        else:
                            continue
                    if _is_poolable(spec):
                        pooled = self._checkout_pooled(lease, spec)
                        if pooled is not None:
                            lease.running[name] = pooled
                            self._write_manifest(lease)
                            continue
                    if (spec.kind == "process" or spec.build_context) and snapshot is None:
                        snapshot = lease.root / f"src-{os.urandom(3).hex()}"
                        beat(f"snapshot {task} from {text}")
                        snapshot_tree(worktree, snapshot, commit=commit)
                    source_version = commit[:9] if commit else "worktree"
                    lease.running[name] = self._start(lease, spec, snapshot, beat, source_version=source_version)
                    self._write_manifest(lease)
            finally:
                self._prune_unused_snapshots(lease)
                self._write_manifest(lease)
                lease.last_used = self.clock()
            self._ensure_reaper(config.idle_ttl_s)
            return lease

    def status(self, task: str) -> dict:
        with self._lock:
            lease = self.leases.get(task)
        if lease is None:
            return {"lease": None, "services": {}}
        lease.last_used = self.clock()
        return {"lease": lease.lease_id,
                "services": {n: {**lease.endpoints()[n], "alive": self._alive(r)} for n, r in lease.running.items()}}

    def logs(self, task: str, name: str, tail: int = 80) -> str:
        with self._lock:
            lease = self.leases.get(task)
        if lease is None or name not in lease.running:
            raise ServiceError(f"service {name!r} is not up for task {task!r}")
        lease.last_used = self.clock()
        return _tail(lease.running[name].log, tail)

    def down(self, task: str, names: Iterable[str] | None = None) -> list[str]:
        """Stop `names` (all when None) of `task`, dependents first. Return the stopped names."""
        with self._task_lock(task):
            with self._lock:
                lease = self.leases.get(task)
            if lease is None:
                return []
            order = list(lease.running)
            targets = set(order if names is None else [n for n in names if n in lease.running])
            changed = True
            while changed:                       # a dependent of a stopped service stops too
                changed = False
                for n in order:
                    if n not in targets and any(d in targets for d in lease.running[n].spec.depends_on):
                        targets.add(n)
                        changed = True
            stopped = []
            for name in reversed(order):
                if name in targets:
                    self._stop_one(lease.running.pop(name))
                    stopped.append(name)
            self._write_manifest(lease)
            if not lease.running and not lease.pinned:
                self._remove(lease)
            else:
                self._prune_unused_snapshots(lease)
            return stopped

    def pin(self, task: str) -> Path:
        """Create (or keep) the lease of `task` before its agent starts. Return its socket
        directory. The path stays fixed until `end_task`, so an agent fence can bind it."""
        with self._task_lock(task):
            with self._lock:
                lease = self.leases.get(task) or self._new_lease(task)
                self.leases[task] = lease
                lease.pinned = True
            return lease.sock_dir

    def stop_code_backed(self, task: str, *, config: ServicesConfig | None = None) -> list[str]:
        """Stop only code-backed services (process or build_context) for `task`.

        Image-only backing containers (mongo, redis, minio) stay up across implement -> acceptance
        so acceptance avoids GATE re-admission thrash while still rebuilding code-backed services
        fresh from `commit:<head>`.
        """
        stopped: list[str] = []
        with self._task_lock(task):
            with self._lock:
                lease = self.leases.get(task)
            if lease is None:
                return stopped
            for name in list(lease.running.keys()):
                running = lease.running[name]
                spec = (config.services.get(name) if config else None) or running.spec
                if spec.kind == "process" or bool(spec.build_context):
                    self._stop_one(lease.running.pop(name))
                    stopped.append(name)
            if stopped:
                self._write_manifest(lease)
                self._prune_unused_snapshots(lease)
        self._take_holds(task)
        return stopped

    def release_after_acceptance(self, task: str, *, config: ServicesConfig | None = None) -> list[str]:
        """Stop code-backed services and return poolable containers to the warm pool."""
        released = self.stop_code_backed(task, config=config)
        with self._task_lock(task):
            with self._lock:
                lease = self.leases.get(task)
                stopping = self._stopping.is_set()
            if lease is not None:
                if stopping:
                    to_stop: list[Running] = []
                    for name in list(lease.running):
                        running = lease.running[name]
                        spec = (config.services.get(name) if config else None) or running.spec
                        if _is_poolable(spec):
                            lease.running.pop(name)
                            to_stop.append(running)
                    for running in to_stop:
                        self._stop_one(running)
                    if to_stop:
                        self._write_manifest(lease)
                else:
                    released.extend(self._recycle_poolables(lease, config=config))
        return released

    def take_back(self, task: str, names: Iterable[str], *, config: ServicesConfig) -> Lease | None:
        """Give `task` warm containers for `names`. This starts nothing and asks GATE for nothing.

        `release_after_acceptance` puts the Mongo of a task into the warm pool. A later test step of the same task can
        use it from there. Return None when no container is left."""
        with self._task_lock(task):
            with self._lock:
                lease = self.leases.get(task)
            if lease is None:
                return None
            for name in names:
                spec = config.services.get(name)
                if spec is None or name in lease.running:
                    continue
                pooled = self._checkout_pooled(lease, spec)
                if pooled is not None:
                    lease.running[name] = pooled
                    self._write_manifest(lease)
            lease.last_used = self.clock()
            return lease if lease.running else None

    def end_task(self, task: str, *, recycle: bool = True) -> list[str]:
        """Stop every service of `task` and remove its lease, pinned or not."""
        stopped: list[str] = []
        with self._task_lock(task):
            with self._lock:
                lease = self.leases.get(task)
            if lease is not None:
                # Stop non-poolable services first (dependents before dependencies) so
                # running processes never lose a poolable backing container before shutdown.
                order = list(lease.running)
                non_poolable = [n for n in reversed(order) if not _is_poolable(lease.running[n].spec)]
                for name in non_poolable:
                    self._stop_one(lease.running.pop(name))
                    stopped.append(name)
                if recycle:
                    with self._lock:
                        can_recycle = not self._stopping.is_set()
                    if can_recycle:
                        stopped.extend(self._recycle_poolables(lease))
        stopped.extend(self.down(task, None))
        with self._task_lock(task):
            with self._lock:
                lease = self.leases.get(task)
            if lease is not None and not lease.running:
                self._remove(lease)
        return stopped

    def stop_all(self) -> None:
        self._stopping.set()
        for task, start in list(self._starts.items()):
            for name in list(start["holds"]):
                self._release_hold(task, name)
        for task in list(self.leases):
            try:
                self.end_task(task, recycle=False)
            except Exception:
                pass
        self._evict_warm_pool()

    def _prune_unused_snapshots(self, lease: Lease) -> None:
        lease_root = getattr(lease, "root", None)
        if not isinstance(lease_root, Path) or not lease_root.is_dir():
            return
        in_use = {r.snapshot for r in lease.running.values() if r.snapshot is not None}
        for child in list(lease_root.iterdir()):
            if child.is_dir() and child.name.startswith("src-") and child not in in_use:
                rmtree_force(child)

    def _remove(self, lease: Lease) -> None:
        with self._lock:
            if self.leases.get(lease.task) is lease:
                self.leases.pop(lease.task)
        rmtree_force(lease.root)
        rmtree_force(lease.sock_dir)

    def memory_killed(self, task: str) -> list[str]:
        """The services of `task` that ended at their memory limit since they started."""
        with self._lock:
            lease = self.leases.get(task)
            jobs = {str(r.gate_id): name for name, r in lease.running.items()} if lease else {}
            containers = [str(r.gate_id) for r in lease.running.values() if getattr(r, "container", None)] if lease else []
        if not jobs:
            return []
        killed = self.gate.memory_killed(jobs) | (self.gate.container_killed(containers) if containers else set())
        return sorted(jobs[j] for j in killed)

    def problem_lines(self, task: str, limit: int = 8) -> list[str]:
        """The last different WARN and ERROR lines of the servers that run the code of `task`.

        The logs go away with the services. A test then showed only "503 infrastructure_failure", and nobody
        could find the cause (2026-12-28: D09-B6)."""
        with self._lock:
            lease = self.leases.get(task)
            logs = [(n, getattr(r, "log", None)) for n, r in lease.running.items()
                    if not getattr(r, "container", None)] if lease else []
        found: dict[str, str] = {}
        for name, log in logs:
            try:
                with Path(log).open("rb") as f:
                    f.seek(max(0, f.seek(0, 2) - 2_000_000))
                    text = f.read().decode("utf-8", "replace")
            except (OSError, TypeError):
                continue
            for line in re.sub(r"\x1b\[[0-9;]*m", "", text).splitlines():
                hit = re.search(r"\b(?:WARN|ERROR|FATAL)\b.*", line)
                if hit:
                    said = f"{name}: {hit.group(0)[:300]}"
                    found.pop(said, None)
                    found[said] = said
        return list(found)[-limit:]

    def running(self) -> dict[str, list[str]]:
        """Each task that holds a running service, with the names that run, in start order."""
        with self._lock:
            return {t: list(lease.running) for t, lease in self.leases.items() if lease.running}

    def env_for(self, task: str) -> dict[str, str]:
        with self._lock:
            lease = self.leases.get(task)
        return lease.env() if lease else {}

    def sock_dir(self, task: str) -> Path | None:
        with self._lock:
            lease = self.leases.get(task)
        return lease.sock_dir if lease else None

    # -- internals --
    def _new_lease(self, task: str) -> Lease:
        safe = re.sub(r"[^A-Za-z0-9-]", "-", task)[:20]
        lease_id = f"{safe}-{os.urandom(4).hex()}"
        root = self.run_dir / "services" / lease_id
        root.mkdir(parents=True, exist_ok=True)
        os.chmod(root, 0o700)
        self.socket_root.mkdir(parents=True, exist_ok=True)
        sock_dir = Path(tempfile.mkdtemp(prefix="jbisvc-", dir=str(self.socket_root)))
        os.chmod(sock_dir, 0o711)
        lease = Lease(task, lease_id, root, sock_dir, last_used=self.clock())
        self._write_manifest(lease)
        return lease

    def _write_manifest(self, lease: Lease) -> None:
        doc = {"lease": lease.lease_id, "task": lease.task,
               "services": {n: {"port": r.spec.port, "socket": r.socket.name, "uri": r.uri}
                            for n, r in lease.running.items()},
               # The fence prelude exports these names, so agent bash sees what acceptance sees.
               "env": lease.env()}
        tmp = lease.sock_dir / ".manifest.tmp"
        try:
            tmp.write_text(json.dumps(doc), encoding="utf-8")
            os.replace(tmp, lease.sock_dir / "manifest.json")
        except OSError:
            pass

    def _alive(self, r: Running) -> bool:
        if r.container:
            proc = subprocess.run([self.docker, "inspect", "-f", "{{.State.Running}}", r.container],
                                  capture_output=True, text=True, timeout=30)
            return proc.stdout.strip() == "true"
        return _connect(r.socket) is not None

    def _deps(self, lease: Lease, spec: ServiceSpec) -> dict[str, dict[str, str]]:
        return {d: {"uri": lease.running[d].uri, "host": "127.0.0.1", "port": str(lease.running[d].spec.port),
                    "name": d} for d in spec.depends_on}

    def _wipe_pooled_container(self, r: Running) -> bool:
        """Verify container liveness, wipe all tenant data, and verify post-wipe health."""
        if not r.container:
            return False
        try:
            if not self._alive(r):
                return False
        except (OSError, subprocess.TimeoutExpired):
            return False
        if r.spec.name == "redis":
            cmd = [self.docker, "exec", r.container, "redis-cli", "-p", str(r.spec.port), "FLUSHALL"]
            timeout = 15
        elif r.spec.name == "mongo":
            cmd = [
                self.docker, "exec", r.container, "mongosh", "--quiet", "--port", str(r.spec.port),
                "--eval",
                'db.adminCommand({listDatabases:1}).databases.forEach(d => { if (!["admin","config","local"].includes(d.name)) db.getSiblingDB(d.name).dropDatabase(); })',
            ]
            timeout = 30
        else:
            return False
        try:
            proc = subprocess.run(cmd, capture_output=True, text=True, stdin=subprocess.DEVNULL, timeout=timeout)
        except (OSError, subprocess.TimeoutExpired):
            return False
        if proc.returncode != 0:
            return False
        try:
            return bool(self._healthy(r))
        except (OSError, subprocess.TimeoutExpired):
            return False

    def _checkout_pooled(self, lease: Lease, spec: ServiceSpec) -> Running | None:
        """Pop and wipe a warm container for `spec`, rebinding it to `lease` without GATE calls."""
        while True:
            with self._lock:
                if self._stopping.is_set():
                    raise ServiceError("the run is stopping")
                bucket = self._warm_pool.get(spec.name)
                if not bucket:
                    return None
                running, _pooled_at = bucket.pop()
                if not bucket:
                    self._warm_pool.pop(spec.name, None)
            if not self._wipe_pooled_container(running):
                self._stop_one(running)
                continue
            with self._lock:
                stopping = self._stopping.is_set()
            if stopping:
                self._stop_one(running)
                raise ServiceError("the run is stopping")
            public = lease.sock_dir / f"{spec.name}.sock"
            try:
                running.bridges.append(
                    Bridge(
                        public,
                        self._touching(lease, exec_dialer(running.container, spec.port, self.docker, running.relay)),
                        spec.name,
                    )
                )
            except BaseException:
                self._stop_one(running)
                raise
            with self._lock:
                if self._stopping.is_set():
                    stopping = True
                else:
                    stopping = False
                    running.socket = public
                    running.spec = spec
                    own = {"host": "127.0.0.1", "port": str(spec.port), "name": spec.name, "data": ""}
                    running.uri = substitute(spec.uri, {}, own)
                    self._jobs[running.gate_id] = {
                        "task": lease.task, "service": spec.name,
                        "lease": lease.lease_id, "container": running.container,
                    }
                    self._publish()
            if stopping:
                self._stop_one(running)
                raise ServiceError("the run is stopping")
            return running

    def _recycle_poolables(self, lease: Lease, *, config: ServicesConfig | None = None) -> list[str]:
        """Detach running poolable containers from `lease` and store them in `self._warm_pool`."""
        recycled: list[str] = []
        to_stop: list[Running] = []
        now = self.clock()
        for name in list(lease.running):
            running = lease.running[name]
            spec = (config.services.get(name) if config else None) or running.spec
            if not _is_poolable(spec):
                continue
            for bridge in running.bridges:
                bridge.close()
            running.bridges.clear()
            lease.running.pop(name)
            with self._lock:
                if self._stopping.is_set():
                    to_stop.append(running)
                else:
                    if running.gate_id in self._jobs:
                        self._jobs[running.gate_id]["task"] = "_pool"
                    self._warm_pool.setdefault(name, []).append((running, now))
                    recycled.append(name)
        for running in to_stop:
            self._stop_one(running)
        if recycled or to_stop:
            with self._lock:
                self._publish()
            self._write_manifest(lease)
        return recycled

    def evict_warm_pool(self) -> int:
        """Stop and clear all idle containers currently sitting in `self._warm_pool`."""
        return self._evict_warm_pool()

    def _evict_warm_pool(self) -> int:
        """Stop and clear all idle containers currently sitting in `self._warm_pool`."""
        pooled: list[Running] = []
        with self._lock:
            for bucket in self._warm_pool.values():
                pooled.extend(r for r, _ in bucket)
            self._warm_pool.clear()
        for r in pooled:
            try:
                self._stop_one(r)
            except Exception:
                pass
        return len(pooled)

    @staticmethod
    def _refuse_during_hold() -> None:
        hold = service_hold.active()
        if hold is not None:
            raise ServiceError(hold.text)

    def _gate_run(self, job: str, command: str, cap_gb: float, cpus: float) -> str:
        """Admit a service through GATE, evicting idle pooled containers and retrying once on refusal."""
        self._refuse_during_hold()
        try:
            return self.gate.run(job, command, cap_gb, cpus)
        except ServiceError:
            if not self._evict_warm_pool():
                raise
            return self.gate.run(job, command, cap_gb, cpus)

    def _start(self, lease: Lease, spec: ServiceSpec, snapshot: Path | None,
               beat: Callable[[str], None], *, source_version: str = "worktree") -> Running:
        work = lease.root / spec.name
        if work.exists():
            shutil.rmtree(work, ignore_errors=True)
        work.mkdir(parents=True)
        log = work / "service.log"
        if not _is_poolable(spec):
            log.write_text("", encoding="utf-8")
        deps = self._deps(lease, spec)
        own = {"host": "127.0.0.1", "port": str(spec.port), "name": spec.name, "data": str(work / "data")}
        uri = substitute(spec.uri, deps, own)
        public = lease.sock_dir / f"{spec.name}.sock"
        job = f"jbi-svc-{self.run_id}-{re.sub(r'[^A-Za-z0-9-]', '-', lease.task)[:20]}-{spec.name}"
        if spec.kind == "process":
            assert snapshot is not None
            return self._start_process(lease, spec, deps, own, snapshot, work, log, public, uri, job, beat)
        return self._start_container(lease, spec, deps, own, log, public, uri, job, beat,
                                     snapshot=snapshot, source_version=source_version)

    def _start_process(self, lease: Lease, spec: ServiceSpec, deps, own, snapshot: Path, work: Path,
                       log: Path, public: Path, uri: str, job: str, beat) -> Running:
        from claude_mux_lite import sandbox
        data = work / "data"
        data.mkdir()
        # Keep the host-side listen directory under socket_root (/tmp) so
        # Linux AF_UNIX sun_path (108-byte limit) never overflows on deep run_dir paths.
        self.socket_root.mkdir(parents=True, exist_ok=True)
        listen = Path(tempfile.mkdtemp(prefix="jbilis-", dir=str(self.socket_root)))
        os.chmod(listen, 0o700)
        exit_file = f"{LISTEN_MOUNT}/{spec.name}.exit"
        lines = ["set -e", f'trap \'jbi_rc=$?; printf "%s\\n" "$jbi_rc" > {shlex.quote(exit_file)}\' EXIT',
                 f"cd {shlex.quote(str(snapshot))}"]
        if spec.depends_on:
            lines.append(sandbox.SVC_PRELUDE.strip())
        for step in spec.build:
            command = substitute(step, deps, own)
            h = hashlib.sha256(command.encode()).hexdigest()[:16]
            stamp_abs = str(snapshot / f".jbi-build-stamp-{h}")
            lines.append(
                f"if [ ! -f {shlex.quote(stamp_abs)} ]; then\n"
                f"  echo {shlex.quote('[jbi] build: ' + command)}\n"
                f"  ( cd {shlex.quote(str(snapshot))} && set -e\n"
                f"    {command}\n"
                f"  )\n"
                f"  touch {shlex.quote(stamp_abs)}\n"
                f"fi"
            )
        lines.append(f"/usr/bin/python3 -I {shlex.quote(str(SVC_LISTEN))} {spec.port} "
                     f"{shlex.quote(LISTEN_MOUNT + '/' + spec.name + '.sock')} &")
        lines.append(f"echo {shlex.quote('[jbi] start: ' + substitute(spec.start, deps, own))}")
        lines.append("trap 'kill \"$jbi_child\" 2>/dev/null || true' TERM INT")
        lines.append(f"({substitute(spec.start, deps, own)}) &")
        lines.append("jbi_child=$!")
        lines.append('wait "$jbi_child"')
        script = work / "run.sh"
        script.write_text("\n".join(lines) + "\n", encoding="utf-8")
        node_heap_mb = max(1536, min(6144, int(spec.memory_gb * 1024) - 1024))
        env = {"PATH": os.environ.get("PATH", "/usr/bin:/bin"), "HOME": str(sandbox._home()),
               "USER": os.environ.get("USER", "jbi"), "LANG": os.environ.get("LANG", "C.UTF-8"),
               "TMPDIR": "/tmp", "JBI_SERVICE": spec.name, "JBI_SERVICE_DATA": str(data),
               "PORT": str(spec.port), "NODE_OPTIONS": f"--max-old-space-size={node_heap_mb}"}
        for key, value in spec.env:
            env[key] = substitute(value, deps, own)
        argv = [shutil.which("bwrap") or "bwrap", "--unshare-all", "--die-with-parent", "--new-session",
                "--clearenv", *[x for k, v in sorted(env.items()) for x in ("--setenv", k, v)],
                "--ro-bind", "/", "/", "--proc", "/proc", "--dev", "/dev", "--tmpfs", "/tmp",
                *sandbox.runtime_fence_args(),
                *sandbox.home_fence_args(allow=sandbox.home_allow_list(self.home_allow)),
                *sandbox.dependency_bind_args(snapshot, record_of=lease.worktree or snapshot),
                "--bind", str(snapshot), str(snapshot), "--bind", str(data), str(data),
                "--bind", str(listen), LISTEN_MOUNT,
                "--ro-bind", str(script), str(script), "--ro-bind", str(SVC_LISTEN), str(SVC_LISTEN)]
        if spec.depends_on:
            argv += sandbox.services_bind_args(lease.sock_dir)
        keep = [snapshot, data, listen, lease.sock_dir]
        argv += sandbox.socket_mask_args(keep, visible=[x for x in sandbox._bound_paths(argv)
                                                         if x not in {str(k) for k in keep}])
        argv += ["--chdir", str(snapshot), "--", "bash", str(script)]
        command = " ".join(shlex.quote(a) for a in argv) + f" > {shlex.quote(str(log))} 2>&1"
        beat(f"admit {spec.name}")
        self._release_hold(lease.task, spec.name)
        gid = self._gate_run(job, command, spec.memory_gb, spec.cpus)
        self._register(gid, lease, spec, None)
        running = Running(spec, gid, log, public, uri, listen_dir=listen, snapshot=snapshot)
        inner = listen / f"{spec.name}.sock"
        exited = listen / f"{spec.name}.exit"
        try:
            deadline = self.clock() + spec.ready_timeout_s
            while not inner.exists():
                if exited.exists():
                    rc = exited.read_text(encoding="utf-8", errors="replace").strip()
                    raise ServiceError(f"{spec.name}: exited before listening on port {spec.port} "
                                       f"(rc={rc})\n{_tail(log, 40)}")
                if self.clock() >= deadline:
                    raise ServiceError(f"{spec.name}: no listener on port {spec.port} after "
                                       f"{spec.ready_timeout_s:g}s\n{_tail(log, 40)}")
                beat(f"build {spec.name}")
                time.sleep(0.25)
            running.bridges.append(Bridge(public, self._touching(lease, unix_dialer(inner)), spec.name))
            self._wait_health(running, deadline, beat)
        except BaseException:
            self._stop_one(running)
            raise
        return running

    def _start_container(self, lease: Lease, spec: ServiceSpec, deps, own, log: Path, public: Path,
                         uri: str, job: str, beat, *, snapshot: Path | None = None,
                         source_version: str = "worktree") -> Running:
        net_arg = "none"
        if spec.depends_on:
            if len(spec.depends_on) != 1:
                raise ServiceError(f"{spec.name}: a container service can share a network with at most one container dependency")
            dep_running = lease.running.get(spec.depends_on[0])
            if dep_running is None or not dep_running.container:
                raise ServiceError(f"{spec.name}: container dependency {spec.depends_on[0]!r} has no running container")
            net_arg = f"container:{dep_running.container}"
        image = spec.image
        built_image: str | None = None
        if spec.build_context:
            if snapshot is None:
                raise ServiceError(f"{spec.name}: build_context requires a task snapshot")
            snap_root = snapshot.resolve()
            ctx = (snap_root / spec.build_context).resolve()
            if ctx != snap_root and snap_root not in ctx.parents:
                raise ServiceError(f"{spec.name}: build_context escapes snapshot")
            if not (ctx / "Dockerfile").is_file():
                raise ServiceError(f"{spec.name}: Dockerfile absent in build_context {spec.build_context!r}")
            safe_task = re.sub(r"[^a-z0-9_.-]", "-", lease.task.lower())[:24].strip("-.") or "task"
            safe_name = re.sub(r"[^a-z0-9_.-]", "-", spec.name.lower())[:24].strip("-.") or "svc"
            image = f"jbi-svc-build-{safe_task}-{safe_name}:latest"
            built_image = image
            beat(f"build {spec.name}")
            try:
                proc = subprocess.run(
                    [self.docker, "build", "--build-arg", f"VERSION={source_version}", "-t", image, str(ctx)],
                    capture_output=True, text=True, stdin=subprocess.DEVNULL,
                    timeout=max(300.0, spec.ready_timeout_s),
                )
            except subprocess.TimeoutExpired as error:
                raise ServiceError(f"{spec.name}: docker build timed out after {error.timeout:g}s") from None
            if proc.returncode != 0:
                combined = ((proc.stdout or "") + "\n" + (proc.stderr or "")).strip()
                log.write_text(combined + "\n", encoding="utf-8")
                tail = "\n".join(combined.splitlines()[-30:])
                raise ServiceError(f"{spec.name}: docker build failed (rc={proc.returncode})\n{tail}")
        container = f"jbi-svc-{os.urandom(5).hex()}"
        if _is_poolable(spec):
            pool_dir = self.run_dir / "services" / "_pool"
            pool_dir.mkdir(parents=True, exist_ok=True)
            log = pool_dir / f"{container}.log"
            log.write_text("", encoding="utf-8")
        mem, cpus = int(spec.memory_gb), spec.cpus
        cores = max(1, int(-(-cpus // 1)))
        argv = [self.docker, "run", "--rm", "--init", "--name", container, "--network", net_arg,
                "--memory", f"{mem}g", "--memory-swap", f"{mem}g", "--cpus", f"{cpus:g}",
                "--cpuset-cpus", "0-17", "--pids-limit", "512",
                "--cap-drop", "ALL", *[x for cap in CONTAINER_CAPS for x in ("--cap-add", cap)],
                "--security-opt", "no-new-privileges",
                "--label", f"{LABEL_RUN}={self.run_id}", "--label", f"{LABEL_TASK}={lease.task}",
                "--label", f"{LABEL_SERVICE}={spec.name}", "--label", f"{LABEL_LEASE}={lease.lease_id}",
                "--mount", f"type=bind,src={_busybox()},dst=/jbi/busybox,readonly"]
        relay = tcp_relay()
        if relay is not None:
            argv += ["--mount", f"type=bind,src={relay},dst={RELAY_MOUNT},readonly"]
        if spec.data_dir:
            argv.append(f"--tmpfs={spec.data_dir}:rw,size={mem}g")
        img_lower = (image or "").lower()
        if "mongo" in img_lower and spec.data_dir != "/data/configdb":
            argv.append("--tmpfs=/data/configdb:rw,size=64m")
        elif "redis" in img_lower and not spec.data_dir:
            argv.append("--tmpfs=/data:rw,size=256m")
        for key, value in spec.env:
            argv += ["-e", f"{key}={substitute(value, deps, own)}"]
        argv += ["--", image, *[substitute(a, deps, own) for a in spec.args]]
        command = " ".join(shlex.quote(a) for a in argv) + f" > {shlex.quote(str(log))} 2>&1"
        beat(f"admit {spec.name}")
        try:
            gid = self._gate_run(job, command, float(mem), cpus)
        except BaseException:
            if built_image:
                subprocess.run([self.docker, "rmi", "-f", built_image], capture_output=True, timeout=60)
            raise
        self._register(gid, lease, spec, container)
        running = Running(spec, gid, log, public, uri, container=container, built_image=built_image,
                          **({"relay": (RELAY_MOUNT,)} if relay is not None else {}))
        try:
            deadline = self.clock() + spec.ready_timeout_s
            while not self._alive(running):
                if self.clock() >= deadline:
                    raise ServiceError(f"{spec.name}: the container did not start\n{_tail(log, 40)}")
                beat(f"pull {spec.name}")
                time.sleep(0.5)
            running.bridges.append(Bridge(public, self._touching(
                lease, exec_dialer(container, spec.port, self.docker, running.relay)), spec.name))
            self._wait_health(running, deadline, beat)
        except BaseException:
            self._stop_one(running)
            raise
        return running

    def _touching(self, lease: Lease, dial: Callable[[], Any]) -> Callable[[], Any]:
        """Each connection through a bridge (bash, jbi-svc-port, acceptance) is a use: it
        moves the idle clock of the lease (fix1 L1)."""
        def dial_and_touch() -> Any:
            lease.last_used = self.clock()
            return dial()
        return dial_and_touch

    def _healthy(self, r: Running, deadline: float | None = None) -> bool:
        health = r.spec.health
        if health.kind == "cmd":
            # parse_config refuses a cmd check on a process service (fix1 L3).
            proc = subprocess.run([self.docker, "exec", r.container, "/bin/sh", "-c", health.command],
                                  capture_output=True, timeout=60)
            return proc.returncode == 0
        if r.container:
            # The exec bridge accepts before the inner connect, so probe inside the container.
            proc = subprocess.run([self.docker, "exec", "-i", r.container, "/jbi/busybox", "nc", "127.0.0.1",
                                   str(r.spec.port)], input=b"", capture_output=True, timeout=30)
            if proc.returncode != 0:
                return False
            if not r.bridges and health.kind == "tcp":
                return True
        if health.kind == "tcp":
            return _connect(r.socket) is not None
        probe_timeout = health.timeout_s
        if deadline is not None:
            probe_timeout = min(probe_timeout, max(1.0, deadline - self.clock()))
        head = _connect(r.socket, f"GET {health.path} HTTP/1.0\r\nHost: 127.0.0.1\r\n\r\n".encode(), probe_timeout)
        return bool(head) and bool(re.match(rb"HTTP/\d\.\d [23]\d\d", head))

    def _wait_health(self, running: Running, deadline: float, beat) -> None:
        while not self._healthy(running, deadline):
            if self.clock() >= deadline:
                raise ServiceError(f"{running.spec.name}: not healthy after {running.spec.ready_timeout_s:g}s"
                                   f"\n{_tail(running.log, 40)}")
            beat(f"health {running.spec.name}")
            time.sleep(running.spec.health.interval_s)

    def _stop_one(self, running: Running) -> None:
        for bridge in running.bridges:
            bridge.close()
        gone, _text = self.gate.stop(running.gate_id)
        if running.container:
            subprocess.run([self.docker, "rm", "-v", "-f", running.container], capture_output=True, timeout=60)
        if running.built_image:
            subprocess.run([self.docker, "rmi", "-f", running.built_image], capture_output=True, timeout=60)
        if running.listen_dir is not None:
            shutil.rmtree(running.listen_dir, ignore_errors=True)
        if gone:
            self._unregister(running.gate_id)

    def _ensure_reaper(self, ttl: float) -> None:
        with self._lock:
            if self._reaper is not None and self._reaper.is_alive():
                return

            def reap() -> None:
                while not self._stopping.wait(min(30.0, max(0.2, ttl / 4))):
                    now = self.clock()
                    # An idle pooled service keeps its CPU share in GATE, and CI waited for it (2026-12-25).
                    waits = getattr(self.gate, "ci_waits", None)
                    # During a hold on service starts nobody can use the pool, and the host wants to be quiet.
                    if self._warm_pool and (service_hold.active() or callable(waits) and waits() is True):
                        self._evict_warm_pool()
                    for task, lease in list(self.leases.items()):
                        if now - lease.last_used >= ttl and not lease.in_use:
                            try:
                                self.down(task, None)
                            except Exception:
                                pass
                    expired: list[Running] = []
                    with self._lock:
                        for name, bucket in list(self._warm_pool.items()):
                            kept: list[tuple[Running, float]] = []
                            for running, pooled_at in bucket:
                                if now - pooled_at >= ttl:
                                    expired.append(running)
                                else:
                                    kept.append((running, pooled_at))
                            if kept:
                                self._warm_pool[name] = kept
                            else:
                                self._warm_pool.pop(name, None)
                    for running in expired:
                        try:
                            self._stop_one(running)
                        except Exception:
                            pass

            self._reaper = threading.Thread(target=reap, name="jbi-svc-reaper", daemon=True)
            self._reaper.start()


# ---- the agent channel -------------------------------------------------------------------


class ControlServer:
    """The run process serves the agent's `services` tool on one unix socket per task.

    The agent child (claude_mux_lite) holds no Docker or GATE access. It sends one JSON
    line per request; the server answers with heartbeat lines and one final result line.
    Each socket is bound to one task, so a request can never act on another task."""

    gate_retry_s = 20.0

    def __init__(self, manager: ServiceManager, task: str, path: Path, *, config: ServicesConfig,
                 worktree: Path, allowed: Iterable[str] | None = None):
        self.manager, self.task, self.path = manager, task, Path(path)
        self.config, self.worktree = config, Path(worktree)
        self.allowed = set(allowed) if allowed is not None else set(config.services)
        self.stop = threading.Event()
        try:
            self.path.unlink()
        except FileNotFoundError:
            pass
        self.listener = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        self.listener.bind(str(self.path))
        os.chmod(self.path, 0o600)
        self.listener.listen(8)
        self.listener.settimeout(0.5)
        self.thread = threading.Thread(target=self._serve, name=f"jbi-svc-ctl-{task}", daemon=True)
        self.thread.start()

    def _serve(self) -> None:
        while not self.stop.is_set():
            try:
                conn, _ = self.listener.accept()
            except socket.timeout:
                continue
            except OSError:
                return
            threading.Thread(target=self._handle, args=(conn,), daemon=True).start()

    def _handle(self, conn: socket.socket) -> None:
        lock = threading.Lock()

        def send(doc: dict) -> None:
            with lock:
                try:
                    conn.sendall((json.dumps(doc) + "\n").encode())
                except OSError:
                    pass
        try:
            conn.settimeout(30)
            raw = b""
            while not raw.endswith(b"\n") and len(raw) < 65536:
                chunk = conn.recv(4096)
                if not chunk:
                    break
                raw += chunk
            conn.settimeout(None)
            request = json.loads(raw.decode() or "{}")
            send({"result": self.dispatch(request, lambda msg: send({"beat": msg}))})
        except Exception as error:
            send({"error": f"{type(error).__name__}: {error}"[:2000]})
        finally:
            _close(conn)

    def dispatch(self, request: dict, beat: Callable[[str], None]) -> dict:
        action = request.get("action")
        names = request.get("names") or []
        if not isinstance(names, list) or not all(isinstance(n, str) for n in names):
            raise ServiceError("names must be a list of service names")
        refused = [n for n in names if n not in self.allowed]
        if refused:
            raise ServiceError(f"service(s) {', '.join(refused)} are not granted to task {self.task}; "
                               f"granted: {', '.join(sorted(self.allowed)) or 'none'}")
        if action == "up":
            if not names:
                raise ServiceError("up needs at least one name")
            wait = request.get("gate_wait_s")
            until = time.monotonic() + (min(float(wait), GATE_WAIT_MAX_S) if isinstance(wait, (int, float)) else 0.0)
            held = False
            while True:
                try:
                    with self.manager.room(self.task, names, config=self.config):
                        lease = self.manager.up(self.task, names, str(request.get("source") or "worktree"),
                                                config=self.config, worktree=self.worktree, beat=beat)
                    break
                except ServiceError as error:
                    # GATE has no room now. The refusal stands, and the same request asks again later, as the
                    # host does at a stage start (2026-12-27: D06-B4h gave up its last attempt at one refusal).
                    if not gate_is_full(str(error)):
                        raise
                    held = held or service_hold.is_hold(str(error))
                    if time.monotonic() + self.gate_retry_s > until:
                        if not held:
                            raise
                        return _call_again(str(error))      # the hold used the wait, so this is no failed start
                    beat(f"{'waiting' if service_hold.is_hold(str(error)) else 'waiting for GATE capacity'} ({str(error)[:160]})")
                    self.manager.evict_warm_pool()
                    if self.stop.wait(self.gate_retry_s):
                        raise
            return {"lease": lease.lease_id, "endpoints": lease.endpoints()}
        if action == "status":
            return self.manager.status(self.task)
        if action == "logs":
            name = request.get("name")
            if not isinstance(name, str) or name not in self.allowed:
                raise ServiceError("logs needs one granted service name")
            tail = request.get("tail")
            return {"name": name, "log": self.manager.logs(self.task, name, tail if isinstance(tail, int) else 80)}
        if action == "down":
            return {"stopped": self.manager.down(self.task, names or None)}
        raise ServiceError("action must be up, status, logs or down")

    def close(self) -> None:
        self.stop.set()
        _close(self.listener)
        try:
            self.path.unlink()
        except OSError:
            pass


def _call_again(reason: str) -> dict:
    """The answer to a start that a hold delayed for longer than one call can wait."""
    hold = service_hold.active()
    wait_s = math.ceil(max(0.0, hold.until - time.time())) if hold is not None else 0
    return {"started": False, "reason": reason, "call_again_in_s": wait_s,
            "next": "No service started, and nothing failed. Do work that needs no service, then call `up` again with "
                    "the same names. The call itself waits, so you can also call it at once."}


def call_control(path: Path | str, request: dict, *, on_beat: Callable[[str], None] | None = None,
                 timeout: float = 1800.0) -> dict:
    """The agent-side call, re-exported for host callers. It raises ServiceError."""
    from claude_mux_lite.services_client import ServiceCallError, call_control as _call
    try:
        return _call(path, request, on_beat=on_beat, timeout=timeout)
    except ServiceCallError as error:
        raise ServiceError(str(error)) from None


__all__ = ["ServiceManager", "ServicesConfig", "ServiceSpec", "ServicesConfigError", "ServiceError",
           "ControlServer", "call_control", "load_config", "parse_config", "validate_task_services",
           "missing_capabilities", "env_names", "environment_reason",
           "snapshot_tree", "Gate", "Lease"]
