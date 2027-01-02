# just-build-it wire protocol — version 1

This file is normative. `jbi/protocol.py` implements it. `GET /api/v1/schema` serves it as data.

## Principles

1. **One state document.** The server owns one JSON document per run. Every client renders that document.
2. **One change format.** Every change is an event that carries RFC 6902 JSON Patch operations on the document.
3. **One write path.** Every write is a command posted to one endpoint. A command handler emits events. Nothing else changes state.
4. **One channel for every client.** The browser, the CLI, and scripts use the same HTTP contract.
5. **Self-description.** `GET /api/v1/schema` lists every command, its payload fields, and every event type.

## Versioning

- Every response body carries `"protocol": 1`.
- A client sends `Accept-Protocol: 1`. The server returns `406` with error code `protocol_unsupported` if it cannot serve that version.
- A new optional field does not change the version. A removed or renamed field does.

## Authentication

- The CLI prints links of the form `http://127.0.0.1:<port>/#k=<key>`.
- The browser posts `{"key": "<key>"}` to `POST /api/v1/session`. The server sets the cookie `jbi_session` (HttpOnly, SameSite=Strict, Path=/).
- A key works once. The CLI menu (`n`), `just-build-it links`, and `POST /api/v1/links` print new links.
- Only the bearer token can create links. A browser session cannot, so a signed-in page cannot hand out access.
- A machine client sends `Authorization: Bearer <token>`. The token is in `<run-dir>/control.json`, file mode 0600.
- A state-changing request needs a valid session or bearer token, `Content-Type: application/json`, and, for cookie sessions, an `Origin` that equals the request `Host`.

## Endpoints

| Method | Path | Purpose |
|---|---|---|
| `POST` | `/api/v1/session` | Exchange a one-time key for a session cookie. |
| `GET` | `/api/v1/state` | Read the full state document. |
| `GET` | `/api/v1/events?after=<seq>` | Server-Sent Events stream of events after `seq`. |
| `GET` | `/api/v1/events.json?after=<seq>&limit=<n>` | The same events as a JSON page, for polling clients. |
| `POST` | `/api/v1/commands` | Submit a command. |
| `POST` | `/api/v1/links` | Bearer token only. Returns `{protocol, links: [{label, url}]}`: one fresh one-time sign-in link per verified listener. |
| `GET` | `/api/v1/schema` | Command and event catalog. |
| `GET` | `/api/v1/metrics` | Deterministic metrics snapshot (tokens, task ledger, merged PRs, CI train, board rows, window pool). No LLM call. |
| `GET` | `/api/v1/preview` | Deterministic DAG preview (waves, parallel task groups, critical path, per-task and per-wave ETAs, live statuses). No LLM call. |
| `GET` | `/api/v1/fleet` | Session or bearer token. Returns `{protocol, fleet}`. `fleet` holds `sessions`, `tasks`, `dispatches`, `leases`, `ci_submissions`, `merges`, `messages`, and `costs`, plus the cache totals and `cache_hit_rate`. |
| `GET` | `/api/v1/health` | Readiness. No authentication. Returns `{protocol, ok, run_id, version}`. `version` is the server's release string. |

## State read

```json
GET /api/v1/state
200 {"protocol": 1, "seq": 42, "state": { ...document... },
     "info": {"pid": 4711, "run_dir": "/home/u/.just-build-it/runs/r-20261104-1502"}}
```

`seq` is the sequence number of the last event applied to the document.
`info` describes the serving process: `pid` is the CLI process id, and `run_dir` holds the run record. `info` is not part of the state document and has no events. A server without a CLI can send `{}`.

## Events

An event is one JSON object:

```json
{"seq": 43, "ts": "2026-11-04T15:02:11.204Z", "type": "task.status",
 "ops": [{"op": "replace", "path": "/tasks/core/status", "value": "running"}],
 "meta": {"task": "core"}}
```

- `seq` increases by one for each event. There are no gaps.
- `ts` is UTC, ISO 8601, millisecond precision.
- `type` names the change. Clients use `type` and `meta` for notifications. Clients use `ops` to update state.
- `ops` uses `add`, `remove`, and `replace` only. Paths use RFC 6901 escaping.

### Stream rules

- The SSE `id` field equals `seq`. The SSE `event` field is `patch`. The SSE `data` field is the event JSON.
- A client reconnects with `Last-Event-ID` or `?after=<seq>`.
- If the server no longer holds the events after `seq`, it sends one SSE event of type `reset`. The client then reads `/api/v1/state` again.
- The server sends a comment line `: ping` every 15 seconds.
- A client applies an event only if `event.seq == local_seq + 1`. On a gap the client reads `/api/v1/state` again.

## Commands

```json
POST /api/v1/commands
{"id": "c-7f3a", "type": "stack.accept", "payload": {"target": "~/bookshelf"}}

202 {"protocol": 1, "accepted": true, "id": "c-7f3a", "seq": 57}
```

- `id` is a client-chosen string of 1 to 64 characters. A repeated `id` returns the first result and does nothing again.
- `seq` in the reply is the last event that the command produced. A client can wait for that `seq` on the stream.
- The server validates the payload against the schema before the handler runs.
- The server runs one command at a time. Two posts with the same `id` at the same time run the handler once.

### Request bodies

- `Content-Length` must be one integer from 0 to 262144. A missing header means an empty body.
- A value that is not a non-negative integer gives `400 payload_invalid`. A value above the limit gives `413 too_large`. The server closes the connection after it refuses a `POST`.

### Errors

```json
409 {"protocol": 1, "error": {"code": "phase_invalid",
     "message": "stack.accept needs phase 'stack'; the run is in phase 'intake'.",
     "details": {"expected": "stack", "actual": "intake"}}}
```

| HTTP | Code | Meaning |
|---|---|---|
| 400 | `payload_invalid` | The payload does not match the command schema. |
| 400 | `command_unknown` | The command type is not in the catalog. |
| 401 | `unauthenticated` | No valid session or token. |
| 403 | `origin_rejected` | The `Origin` header does not match. |
| 404 | `not_found` | No endpoint has this method and path, or the payload names a task that is not in the plan. |
| 406 | `protocol_unsupported` | The protocol version is not served. |
| 409 | `phase_invalid` | The command is not valid in the current phase. |
| 409 | `conflict` | The command conflicts with the current state, for example a cycle. |
| 413 | `too_large` | The body is larger than 262144 bytes. |
| 415 | `media_unsupported` | The body is not `application/json`. |
| 500 | `internal` | A server defect. The message never contains a secret. |

### CLI client errors

`just-build-it status`, `links`, `fleet` and `send` print an error object `{"error": {code, message}}` on stderr and exit 1. They use the server codes above, plus `unreachable` when the dashboard does not answer because the run has stopped.

## Command catalog

`payload` fields are required unless marked optional.

| Type | Phase | Payload |
|---|---|---|
| `plan.load` | intake, stack, bootstrap, configure | optional `path`: string, optional `text`: string, optional `target`: string, optional `start`: bool |
| `intake.import` | intake | `text`: string |
| `intake.say` | intake | `text`: string |
| `intake.detail` | intake | `level`: `user` \| `guided` \| `delegate` |
| `intake.finish` | intake | — |
| `stack.revise` | stack | `request`: string |
| `stack.accept` | stack | `target`: string, optional `name`: string |
| `stack.back` | stack, bootstrap | — From `stack`: back to `intake`. From `bootstrap`: only when `/bootstrap/status` is `failed`; back to `stack`. |
| `bootstrap.retry` | bootstrap | — Only when `/bootstrap/status` is `failed`. Runs bootstrap again at the same target. |
| `run.configure` | configure, execute | optional `rigor`: level, optional `profile`: profile, optional `branch`: string, optional `max_sessions`: int, optional `implement_ahead`: bool, optional `service_overrides` (service name to `env` and `depends_on`), optional `threat_model`: string |
| `model.set` | any | `cascade`: string, optional `clear_cooldowns`: bool, optional `roles`: list |
| `provider.pause` | any | `target`: string, `until`: string, optional `reason`: string, optional `implement_ahead`: bool |
| `provider.resume` | any | `target`: string |
| `run.start` | configure, execute | — |
| `task.override` | configure, execute | `task`: id, optional `rigor`, optional `profile`, optional `model`, optional `services` (list), optional `service_overrides` (service name to `env` and `depends_on`) |
| `task.amend` | configure, execute | `task`: id, `reason`: string, optional `goal`, optional `done_criteria` (list), optional `invariants` (list), optional `spec_details` (list), optional `acceptance`, optional `needs_env` (list of variable names, never a value), optional `confirmed_by`, `founder_words`, `card` (as in `request.answer`) |
| `task.add` | configure, execute | `spec`: object (one DAG task), `reason`: string, optional `dependents`: list of blocked task ids |
| `task.retry` | execute | `task`: id |
| `task.pause` | execute | `task`: id, optional `sender`: string (40 characters or fewer), optional `reason`: string (2000 characters or fewer), optional `stop`: bool. With `stop`, the live session ends now, its work is kept, and the lease is released. A merge or a CI handover goes on. |
| `task.resume` | execute | `task`: id |
| `task.skip` | execute | `task`: id |
| `ci.notice` | execute | all optional: `task`: id, `schema`: string, `job_id`: string, `pr_number`: int, `head_sha`: string, `develop_sha`: string, `verdict`: `red` \| `void` \| `merge-blocked` \| `green` \| `merged`, `failed_gates`: list of strings, `evidence_url`: string, `first_failure_excerpt`: string, `owner_slot`: string, `retry_allowed`: bool, `merge_sha`: string, `data`: object |
| `request.answer` | any | `request`: id (64 characters or fewer), `answer`: string (4000 characters or fewer), optional `sender`: string (40), optional `revision`: string (64), optional `confirmed_by`: string (40), optional `founder_words`: string (2000, secret), optional `card`: board card id (64) |
| `message.send` | any | `target`: session id (64 characters or fewer), `text`: string, optional `all_sessions`: bool |
| `account.set` | any | `provider`: id, `enabled`: bool, optional `api_key`: string |
| `account.probe` | any | `provider`: id |
| `architecture.refresh` | configure, execute, complete | — |
| `run.pause` | execute | — |
| `run.resume` | execute | optional `include_user`: bool |
| `run.stop` | any | `mode`: `quit` \| `standdown` \| `finish` \| `kill` |

### Input from a person

- A task that needs a credential or an act of a person has the status `paused` and `paused_by: needs-input`. One open request of the kind `needs-input` names each variable or act. `body` holds at most three short lines, and `details` holds the rest.
- `needs_env` holds names only. Each name means that a person or main must act. JBI gives no credential value to a command of a task. A variable in the JBI environment does not release the task and is not passed on.
- Main runs the live case outside JBI. Then main uses `task.amend` to change the acceptance command, and answers the request. The task continues from the kept commit.
- `task.retry`, `task.resume` and `request.answer` give `409 conflict` while an input is open. The answer `skip` is always possible.
- Only the answer `done` confirms. It needs `confirmed_by`, and `founder_words` or `card`. Each other answer gives `409 conflict`.
- `task.amend` needs the same confirmation when it drops a name of `needs_env` or the attended sentence and nobody confirmed that input. This is true in each status, except `merged`. A skipped task needs it too, because `task.retry` can start that task again. `task.skip` needs no confirmation, and it keeps what the task waits for. An amendment that keeps them is free.
- No other command changes these fields: `run.configure` and `task.override` take no confirmation, and a service setting releases nothing.
- A `task.pause` of a parked task keeps the park and its request. After the answer, the task stays paused until `task.resume`.
- When a later attempt asks for a confirmed name again, the task parks again after that attempt.
- From an agent that asks for a person, the task, its findings, its requests and the log hold only variable names that the task or its services declare, one act of the list `credential`, `consent`, `attended run`, `other`, and the path of the receipt. In a PASS receipt, the prose "needs-human" with no bracket, colon or value stays.
- Limit: the receipt file and the session records are not filtered. `usage.final_text` in `run.db` and the session history in `fleet.db` hold the raw text of the agent. An agent must never write a value.
- Limit: a hold of an older version (`needs env: A, B`, with no `needs_input` field) can be read as a wait for tasks with these names in another run.
- JBI stores who confirmed, the card id, and that words were given. It does not store the words. Words that hold `NAME=value` give `payload_invalid`, and the error does not repeat them.
- A sign-in link or the bearer token is open to each process of the host user. JBI cannot tell the founder from an agent, so the dashboard asks for the same fields.
- `jbi amend <task> --needs-env NAME_A,NAME_B --reason "<ruling>"` replaces the list of names.
- `sender` names the session that sends a pause or an answer. The default is `cli` or `dashboard`, else the sender is unknown. A name of the founder, `user` and `dashboard` are refused. JBI takes the names from the account of the host and from `<JBI home>/owner-names.json`, `{"names": ["..."]}`. `paused_by` stays `user`, and `pause_record` holds the sender.

An `api_key` goes to the keychain. The server never echoes the key, never stores the key in the event log, and never logs the key.

### The outlet for requests

`<JBI home>/request-command.json` names one command of the host: `{"command": ["/absolute/path", "argument"]}`. With no file, nothing runs. A change of the file needs no restart.

- JBI runs the command one time for each new, changed or ended request, with one JSON document on stdin. Exit 0 within 30 seconds means that the command stored the document. After a failure JBI tries again, and the request stays open.
- The command can get a document two times, for example after a restart. Use `run.id` and `request` as the key.
- Each document has `schema` (1), `event` (`open` or `closed`), `run` (`id`, `name`, `dir`), `task` (`id`, `title`, `goal`, or null), `request`, `revision`, `kind` and `seq` (the last event that it shows).
- An `open` document also has `audience`, `audience_reason`, `title`, `question`, `needs` (`name`, `how`), `sentences` (what the specification says that a person supplies), `receipt`, `waiting` (the tasks that wait for this one) and `choices`.
- `audience` is `person`, `operator` or `unclear`. A `person` question is a `needs-input` request with a known need, or a question of a diagnosis with the topic scope, legal, spend or outside action and two to four choices. Each technical stop is for the `operator`. The receiver must show an `unclear` question to the operator.
- A choice has `name`, `text`, `effect`, `recommended` and `answer`. Send `answer` with `request.answer`. A null `answer` means that the operator must act first, so send nothing.
- Send `revision` with the answer. `409 conflict` means that the request ended or changed. An answer `done` confirms only the names that the request held when JBI read it. A name that arrives in that moment gives the same error.
- A `closed` document has `status`, `answered_by` and `closed_reason`. It never has the text of the answer.

## Event catalog

| Type | Meaning |
|---|---|
| `run.created` | The run document exists. |
| `run.phase` | The phase changed. |
| `run.config` | Rigor, profile, or limits changed. |
| `run.stopping` | A stop mode started. |
| `chat.message` | A chat message was added. |
| `plan.updated` | The rough PRD, PRD, or plan changed. |
| `stack.proposed` | A stack proposal is ready. |
| `bootstrap.status` | The bootstrap step changed. |
| `task.status` | A task status changed. |
| `task.stage` | A task stage started, passed, or failed. |
| `task.override` | A per-task override changed. |
| `task.amend` | A task goal, done criteria, invariants or `needs_env` names changed by an owner ruling. |
| `session.status` | An agent session started, changed, or ended. |
| `lane.status` | A CI lane changed. |
| `request.opened` | The run needs an answer from the user. |
| `request.answered` | The user answered a request. |
| `architecture.updated` | The architecture graph changed. |
| `telemetry.sample` | A usage or timing sample was recorded. |
| `account.status` | A provider account or probe result changed. |
| `log.line` | An activity line for the timeline. |

## State document

```json
{
  "run": {"id": "r-20261104-1502", "name": "bookshelf", "phase": "execute",
          "mode": "new", "target": "/home/u/bookshelf", "created": "...",
          "stopping": null, "busy": {"label": "Writing the plan", "since": "..."},
          "tmux": "tmux -L jbi-r-20261104-1502 attach"},
  "config": {"rigor": "high", "profile": "balanced", "max_sessions": 3, "lanes": 4},
  "accounts": {"claude": {"enabled": true, "status": "ok", "checked": "...", "detail": "..."}},
  "intake": {"detail": "guided", "messages": [{"role": "user", "text": "...", "ts": "..."}]},
  "plan": {"revision": 3, "rough_prd": "...", "prd": {}, "tasks": {}, "order": [], "waves": []},
  "stack": {"layers": [{"layer": "backend", "choice": "...", "reason": "...", "cost": "free"}],
            "summary": "...", "accepted": false},
  "bootstrap": {"status": "running", "detail": "...", "commit": null},
  "sessions": {"s-core-1": {"task": "core", "role": "implement", "model": "...",
               "window": "core:implement", "status": "running", "started": "..."}},
  "lanes": {"lane-1": {"status": "testing", "task": "core", "base": "abc123", "head": "def456"}},
  "requests": {"q-1": {"title": "...", "body": "...", "options": ["..."], "status": "open"}},
  "architecture": {"revision": 2, "nodes": {}, "edges": {}},
  "telemetry": {"tokens_in": 0, "tokens_out": 0, "cost_usd": null, "samples": 0},
  "timeline": [{"seq": 41, "ts": "...", "kind": "task", "text": "core passed acceptance"}]
}
```

`timeline` keeps the last 200 lines. The event log keeps the full history.

`run.busy` is `null` when no model work runs. While the planner works on a model call, `run.busy` is `{label, since}`: `label` names the step for the user, and `since` is the start time. A `run.config` event sets and clears it. A second model command during this time gets `409 conflict`.

A task `status` `request` means the task waits for an answer to an open request. A task `status` is one of `blocked`, `ready`, `running`, `verifying`, `queued`, `merging`, `merged`, `failed`, `paused`, `request`, `skipped`, `waiting-model`, or `awaiting_review`. `skipped` means the user chose to skip the task. A skipped task has no merge commit, and its dependents stay `blocked`. `waiting-model` means the task pins a model that is not available. A waiting task starts no agent and is not failed. The scheduler offers it again on a later pump, and it starts when the pinned provider becomes usable. `awaiting_review` means the task completed `implement` and host `acceptance`, committed its edits to its task branch, holds its `owns` lease while consuming zero active session slots, and awaits an available review-gate model.

The runtime also writes these task fields:

| Field | Meaning |
|---|---|
| `stages` | Each stage name maps to `{status, detail, model, provider}`. |
| `attempts` | Failed attempts so far. Two failures move the implementer up one tier. |
| `attempt_history` | One entry for each attempt, kept across retries for escalation. |
| `resume_after` | The stage after which a paused task continues. |
| `blocked_reason` | Why a task cannot start, for example `dependency core was skipped`. |
| `waiting_reason` | Why a task waits for its model, for example `pinned to claude / claude-opus-5-5, which is not available`. |
| `awaiting_review_commit` | The commit SHA verified by host `acceptance` and parked for review. |
| `awaiting_review_since` | The UTC ISO 8601 timestamp when the task entered `awaiting_review`. |

`bootstrap.branch` names the repository branch that tasks merge into. A new repository uses `main`. An existing repository keeps its own current branch.

A timeline line or an event never holds provider output. A failed model call names the provider, the exit code, and a fixed sentence. The run directory keeps the details in `debug.log` (file mode 0600), with token-like strings removed.

## Standalone fleet and messages

`GET /api/v1/fleet` and `just-build-it fleet [--run-dir PATH]` read the internal tracking record. `just-build-it fleet --offline` reads the `fleet.db` file in the run directory without a server.

`message.send` sends one message to one session, or to every session when `all_sessions` is true. `just-build-it send --agent ID --text TEXT` and `just-build-it send --all --text TEXT` post this command. The fleet read shows delivery state. Delivery state does not prove that an agent acted.

The CI transport runs `ci-conductor ready PR --head SHA` directly. A merge counts only after a green run and a verified squash SHA for the same head.

All agent execution uses the neutral `claude-mux-lite` process. A new task starts a fresh history. A correction continues only the history of the same task.

The cache rate is `read / (read + write + uncached_input)`. The rate is null when the denominator is zero.
