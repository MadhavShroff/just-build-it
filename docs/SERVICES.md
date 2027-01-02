# On-demand services for agent tasks

JBI can start the servers and databases that a task needs. The mechanism is general. A
target repository declares its services in `.jbi/services.json`, beside
`.jbi/commands.json`. JBI code names no product.

## The fence

Every agent shell and every acceptance command runs in the same bwrap fence:

- Every namespace is unshared, the network included. The host loopback is not reachable.
- HOME is default-deny. An empty tmpfs covers HOME. Only the toolchain allowlist comes
  back, read-only: `claude_mux_lite.sandbox.DEFAULT_HOME_ALLOW`, then the colon list in
  `JBI_SANDBOX_HOME_ALLOW`, then `sandbox.home_allow` in `.jbi/services.json`. The secret
  masks (`MASKED_HOME_DIRS`) still apply on top of an allowed directory.
- `/run` is an empty tmpfs. The Docker, containerd, user D-Bus, ssh-agent and tailscale
  sockets are all hidden. Each daemon socket is also masked by its real path. Every
  listening unix socket that a fence can still see (a re-exposed directory, or a path
  outside /run, /tmp and HOME, such as a snap CUPS socket) is masked too. The masks come
  AFTER every bind, so no later bind of a parent directory re-opens a socket.
- Linked dependencies: the host linker (`link_ignored_deps`) records each `node_modules`
  and `dist` link directory, and its bind targets, in `~/.just-build-it/deps-binds`
  (override `JBI_DEPS_RECORD_DIR`). A fence binds only what that record names. A marker
  file in a worktree grants nothing. Each bind target sits strictly under the deps source
  root (`JBI_DEPS_SOURCE` or the target repository) and holds no `.env*` file.
- The host never runs a file that an agent can write: the dist rebuild runs `tsc` only
  from the deps source root.
- The JBI process forwards no `*_MONGO_URI` or `*_REDIS_URL` variable. A task gets service
  endpoints only from its own services lease.

## `.jbi/services.json`

```json
{
  "version": 1,
  "idle_ttl_s": 1800,
  "sandbox": {"home_allow": [".deno"]},
  "services": {
    "mongo": {
      "kind": "container",
      "image": "mongo:7.0",
      "args": ["--replSet", "rs0", "--bind_ip", "127.0.0.1", "--port", "27017"],
      "port": 27017,
      "data_dir": "/data/db",
      "memory_gb": 2,
      "cpus": 1,
      "health": {"kind": "cmd", "command": "mongosh --quiet --eval 'try { rs.status().ok } catch (e) { rs.initiate({_id: \"rs0\", members: [{_id: 0, host: \"127.0.0.1:27017\"}]}).ok }' | grep -q 1"},
      "ready_timeout_s": 120,
      "uri": "mongodb://{{host}}:{{port}}/?replicaSet=rs0&directConnection=true"
    },
    "redis": {
      "kind": "container",
      "image": "redis:7-alpine",
      "args": ["redis-server", "--port", "6379", "--save", "", "--appendonly", "no"],
      "port": 6379,
      "memory_gb": 1,
      "cpus": 1,
      "uri": "redis://{{host}}:{{port}}"
    },
    "backend": {
      "kind": "process",
      "build": ["yarn --cwd tangram-backend/nest-backend build"],
      "start": "node tangram-backend/nest-backend/dist/main.js",
      "port": 4500,
      "env": {"MONGODB_URI": "{{mongo.uri}}", "REDIS_URL": "{{redis.uri}}", "PORT": "4500"},
      "depends_on": ["mongo", "redis"],
      "health": {"kind": "http", "path": "/health"},
      "ready_timeout_s": 600,
      "memory_gb": 6,
      "cpus": 2
    }
  }
}
```

This example is for the Tangram monorepo. It is documentation only.

Fields of one service:

| Field | Meaning |
|---|---|
| `kind` | `process` (runs the task's own code) or `container` (runs an image). |
| `build` | Process only. Shell steps that run in the snapshot before `start`. |
| `start` | Process only. The command that serves. It runs with `exec`. |
| `image`, `args` | Container only. A plain image reference and its arguments. |
| `port` | The TCP port that the service listens on inside its own fence. |
| `env` | Variables. `{{svc.uri}}`, `{{svc.host}}`, `{{svc.port}}` name a dependency; `{{host}}`, `{{port}}`, `{{name}}`, `{{data}}` name the service itself. |
| `health` | `tcp` (default), `http` with `path`, or `cmd` with `command` (container services only; refused at load for a process service). |
| `ready_timeout_s` | The build, start and health wait, in seconds. |
| `memory_gb`, `cpus` | The GATE caps. A container needs a whole number of GiB. |
| `depends_on` | Services that start first. A cycle fails validation. A container service has no network, so `depends_on` on a container fails at load. |
| `uri` | The endpoint that the agent and acceptance receive. |
| `data_dir` | Container only. An in-container path that gets a tmpfs of `memory_gb`. |

JBI validates the file at run start. A bad file fails the start with the field name.

A task that lists a service with no entry in the file, or that lists services when the file is
absent, has a missing capability. The run still starts and logs the name. When the task starts,
JBI pauses it at once with ONE request, `capability missing: <name>`, and counts no attempt.
A service that does not start (a GATE refusal, a health timeout) pauses the task the same way:
`capability missing: <name>: <first line of the error>`.

When two failed attempts in a row fail with the same environment reason, JBI pauses the task
with ONE request, `environment failure repeated: <reason>`, and does not retry. An environment
reason is a failure line that names an unset or empty variable from a service `export` or `env`
map, `ECONNREFUSED 127.0.0.1:<port>`, `services did not start` or `capability missing`
(`jbi.services.environment_reason`).

dag-lint rule L016 finds the cause before a run: a task whose acceptance command or named test
file reads a variable that a service exports, while the task does not list that service.

## A task that uses services

A DAG task lists its services:

```json
{"id": "W3-api", "title": "...", "goal": "...", "deps": [], "acceptance": "yarn test:e2e",
 "services": ["backend"]}
```

JBI starts every listed service before the first agent stage of the task, from the commit
that the task worktree is on, and passes the lease to each agent stage. Agent bash sees
`JBI_SVC_*` and each `export` name with no tool call. The timeline shows one line for each
start and stop: `<task>: services up: a, b` and `<task>: services down: a, b`. The services
stop when the task leaves the running state: before the merge, on a failure, on a skip, on a
pause by the user or by a request, and at run stop.

The brief tells the agent which services exist. To restart a service on its uncommitted
files, the agent uses a seventh tool:

- `services {"action": "up", "names": ["backend"]}` builds a snapshot of the agent's
  current files (the uncommitted work too), starts `mongo`, `redis` and `backend` in
  dependency order under GATE, waits for health, and returns the endpoints. The call
  prints heartbeats, so the agent shim never reads a long build as idle.
- `source: "commit:<sha>"` builds from a commit instead of the current files.
- `status`, `logs {"name", "tail"}` and `down {"names"}` act on the running services.

Inside bash the network stays off. `jbi-svc-port backend` starts a loopback forwarder and
prints the port, so `curl http://127.0.0.1:4500/health` and Playwright work. Every bash call
starts the forwarders for all running services first, so the env values are correct.

Acceptance starts the task's services from the committed head before the command runs and
passes only their endpoints: `JBI_SVC_<NAME>_URI` and `JBI_SVC_<NAME>_PORT`.
An optional per-service `export` map adds suite names, for example
`{"A01_MONGO_URI": "{uri}", "L01_CLAMD_PORT": "{port}"}`. The placeholders are `{uri}`, `{host}`
and `{port}`. A key must match `[A-Z][A-Z0-9_]*`, and two services cannot set the same key.
Acceptance and agent bash both see the mapped names.

## A quiet machine for some minutes

`jbi service-hold set --reason "<text>" --until 20m` stops new service starts of all runs on this host. It is for a
measurement that needs a quiet machine.

- Running services and agents continue. Idle pooled containers stop.
- A task that needs a service waits. It shows the reason, counts no attempt and holds no file and no model slot.
- An agent that asks for a service waits with heartbeats, as it does for a full GATE. One call waits at most 15 minutes.
  A longer hold gives the answer `started: false` with the reason and `call_again_in_s`. It is no error.
- The hold ends at its end time, also when nobody clears it. The longest hold is 2 hours.
- `jbi service-hold show` prints the hold. `jbi service-hold clear` removes it. `clear --by <owner>` leaves the hold of
  another owner, and `set` refuses to replace one.

## Isolation of the services themselves

- GATE admits every service with `gatectl run`. A refusal returns to the agent as a tool
  error. JBI never bypasses it.
- A process service runs in its own bwrap fence: no network, HOME default-deny, `/run`
  empty. It sees its snapshot, its data directory and its dependencies' sockets.
- A container runs with `--network none`, `no-new-privileges`, a small capability set,
  memory, CPU, CPU-set and PID caps, the JBI labels, and one read-only bind of a static
  busybox. It uses no Docker network: a Docker `--internal` network still reaches the
  host gateway address, and so the host's wildcard listeners.
- The host side holds the only bridges: a unix socket per service in a per-lease
  directory. A container bridge connects through `docker exec ... busybox nc`.

## Lifecycle

A lease belongs to one task. JBI opens it before the first agent stage. It stops on `down`,
after an idle TTL, at task end (merge, failure, skip, pause), at run stop and at resume. JBI records each GATE job id under `/gate_jobs` in the run state, and
resume stops each one through `gatectl stop`. Resume also removes any container with the
run's `ai.jbi.run` label, because `gatectl stop` stops a container's unit, not the
container that dockerd owns.

## MCP

The `claude` CLI branch adds `claude_mux_lite/mcp_tools.py`. It serves `TOOLS`, so the
seventh tool appears there with no extra wiring. Its executor must forward `services`
calls to the same channel (`services_channel` in the lite spec).
