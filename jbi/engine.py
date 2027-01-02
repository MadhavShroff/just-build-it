"""The engine: the phase machine and the command handlers.

`Engine.submit` is the only write path for clients. It validates a command, checks the
phase, de-duplicates by command id, and calls one handler. A handler commits events
and returns at once. Model calls run on a worker thread and show progress in
`run.busy`, so the HTTP request never waits for a model.
"""

from __future__ import annotations

import contextlib
import json
import os
import pwd
import re
import threading
import time
import traceback
from pathlib import Path
from typing import Any, Callable

from . import architecture, ci_adapter, dag_lint, dag_loader, outlet, planner, policy_files, providers, protocol, rigor, stack, waves, worktrees
from .contracts import Runtime
from .llm import Completer, CompletionError
from .protocol import ProtocolError
from .store import Changes, Store, now

# The dashboard sends a UUID as the command id (web/js/api.js). The command line sends `cli-<hex>`.
_DASHBOARD_ID = re.compile(r"^[0-9a-f]{8}(?:-[0-9a-f]{4}){3}-[0-9a-f]{12}$")
Handler = Callable[[str, dict], None]          # (command type, validated payload)


def _owner_names(text: str) -> list[str]:
    names = json.loads(text)["names"]
    if not (isinstance(names, list) and all(isinstance(n, str) for n in names)):
        raise ValueError('"names" must be a list of strings')
    return names


def _names_a_person(letters: str) -> bool:
    """True when the letters of a sender hold the name of the founder. The host gives the names: its account, and
    `<JBI home>/owner-names.json` (`{"names": ["..."]}`) for a name that the account does not show."""
    try:
        account = pwd.getpwuid(os.getuid())
        login, full = account.pw_name, account.pw_gecos.split(",")[0]
    except KeyError:                                    # a container can have no account for its user
        login, full = "", ""
    home = Path(os.environ.get("JBI_HOME", Path.home() / ".just-build-it"))
    given = policy_files.DEFAULT.load(home / "owner-names.json", _owner_names, [], key="owner-names")
    plain = [re.sub(r"[^a-z]", "", n.lower()) for n in (login, full, *full.split())]
    names = {"founder", *(n for n in plain if len(n) > 3), *filter(None, (re.sub(r"[^a-z]", "", n.lower()) for n in given))}
    # An account such as `annexample` holds two names, so its start and its end count too.
    return any(n in letters for n in names) or len(letters) > 3 and (plain[0].startswith(letters) or plain[0].endswith(letters))


class Engine:
    def __init__(self, store: Store, completer: Completer, runtime: Runtime | None = None):
        self.store, self.completer, self.runtime = store, completer, runtime
        self._work_lock = threading.Lock()
        # One lock around lookup, phase check, handler and record, so a repeated id runs once.
        self._lock = threading.RLock()
        self.debug_log = Path(store.path).parent / providers.DEBUG_LOG
        self._handlers: dict[str, Handler] = {
            "plan.load": self._plan_load,
            "intake.import": self._intake_import, "intake.say": self._intake_say,
            "intake.detail": self._intake_detail, "intake.finish": self._intake_finish,
            "stack.revise": self._stack_revise, "stack.accept": self._stack_accept,
            "stack.back": self._stack_back, "bootstrap.retry": self._bootstrap_retry,
            "run.configure": self._run_configure,
            "model.set": self._model_set,
            "provider.pause": self._provider_pause,
            "provider.resume": self._provider_resume,
            "run.start": self._run_start, "task.override": self._task_override, "task.amend": self._task_amend,
            "task.add": self._task_add,
            "task.retry": self._task_control, "task.pause": self._task_control,
            "task.resume": self._task_control, "task.skip": self._task_control, "ci.notice": self._ci_notice,
            "request.answer": self._request_answer,
            "account.set": self._account_set, "account.probe": self._account_probe,
            "architecture.refresh": self._architecture_refresh,
            "run.pause": self._run_pause, "run.resume": self._run_resume,
            "run.stop": self._run_stop,
            "message.send": self._message_send,
        }
        missing = set(protocol.COMMANDS) - set(self._handlers)
        assert not missing, f"commands without a handler: {missing}"

    # ---- the write path --------------------------------------------------------------

    def submit(self, body: Any) -> dict:
        cid, ctype, payload = protocol.validate_command(body)
        with self._lock:
            previous = self.store.command_result(cid)
            if previous is not None:
                return previous
            phase = self.store.read("/run/phase")
            if phase not in protocol.COMMANDS[ctype].phases:
                raise ProtocolError("phase_invalid",
                                    f"{ctype} needs phase {' or '.join(protocol.COMMANDS[ctype].phases)}; "
                                    f"the run is in phase '{phase}'.",
                                    expected=list(protocol.COMMANDS[ctype].phases), actual=phase)
            if "sender" in protocol.COMMANDS[ctype].fields:
                payload = self._with_sender(cid, payload)
            self._handlers[ctype](ctype, payload)
            result = {"protocol": protocol.PROTOCOL_VERSION, "accepted": True, "id": cid, "seq": self.store.seq}
            self.store.record_command(cid, ctype, protocol.redact(ctype, payload), result)
            return result

    # ---- helpers ---------------------------------------------------------------------

    @staticmethod
    def _with_sender(cid: str, payload: dict) -> dict:
        """Name the sender of a pause or an answer. 2026-12-31: main reported a pause of the founder that an agent sent.

        JBI cannot prove who runs a command, so no command can claim to be the founder or the old value "user"."""
        claimed = payload.get("sender")
        sender = claimed or ("cli" if cid.startswith("cli-") else "dashboard" if _DASHBOARD_ID.match(cid) else None)
        if sender is None:
            return payload
        letters = re.sub(r"[^a-z]", "", sender.lower())
        if (not protocol.SENDER.match(sender) or sender in protocol.HOST_PAUSES or letters == "user"
                or claimed == "dashboard" or _names_a_person(letters)):
            raise ProtocolError("payload_invalid", "sender must name the session that sends the command. Put an order of "
                                "the founder in the reason.", field="sender")
        return {**payload, "sender": sender}

    def _phase(self, phase: str, text: str) -> None:
        self.store.log("phase", text, extra=Changes().replace("run", "phase", phase),
                       etype="run.phase", phase=phase)

    def _background(self, label: str, work: Callable[[], None]) -> None:
        """Run model work on one worker thread. One job at a time; the UI shows `run.busy`."""
        if not self._work_lock.acquire(blocking=False):
            raise ProtocolError("conflict", "The planner is busy. Wait for the current step to finish.",
                                busy=self.store.read("/run/busy"))
        self.store.commit("run.config", Changes().replace("run", "busy", {"label": label, "since": now()}))

        def body() -> None:
            try:
                work()
            except Exception as error:  # a model or parse failure must reach the user, not vanish
                # The timeline gets a fixed sentence only. A CompletionError message is built
                # from fixed sentences in `providers`; other text stays in the 0600 debug log.
                providers.write_debug(self.debug_log, f"{label} failed", traceback.format_exc())
                text = (f"{label} failed: {error}" if isinstance(error, CompletionError)
                        else f"{label} failed ({type(error).__name__}). The details are in the run's debug log.")
                self.store.log("error", text, kind_detail=type(error).__name__)
            finally:
                self.store.commit("run.config", Changes().replace("run", "busy", None))
                self._work_lock.release()

        threading.Thread(target=body, name=f"jbi-{label}", daemon=True).start()

    def _say(self, role: str, text: str, **extra: Any) -> None:
        message = {"role": role, "text": text, "ts": now(), **extra}
        self.store.commit("chat.message", Changes().append("intake", "messages", message), {"role": role})

    def _require_runtime(self) -> Runtime:
        if self.runtime is None:
            raise ProtocolError("conflict", "No execution runtime is attached to this run.")
        return self.runtime

    # ---- intake ----------------------------------------------------------------------

    def _plan_load(self, ctype: str, payload: dict) -> None:
        if not payload.get("path") and not payload.get("text"):
            raise ProtocolError("payload_invalid", "plan.load needs 'path' or 'text'.")
        if payload.get("text"):
            text = payload["text"]
            is_json = (payload.get("path") or "").lower().endswith(".json") or text.lstrip().startswith(("{", "["))
            doc = dag_loader.parse_dag_json(text) if is_json else dag_loader.validate(dag_loader.parse(text))
        else:
            doc = dag_loader.load_document(Path(payload["path"]))
        self._lint_plan(doc, payload)
        revision = self.store.read("/plan/revision", 0) + 1
        plan = waves.compile_plan(doc, revision)
        name = doc.get("project") or self.store.read("/run/name")
        prd = {"name": name or "", "components": []}
        plan.update(rough_prd="", prd=prd)
        graph = architecture.initial(prd, plan)
        changes = (Changes().replace("plan", plan).replace("architecture", graph)
                   .replace("bootstrap", "status", "passed"))
        if name:
            changes.replace("run", "name", name)
        if payload.get("target"):
            changes.replace("run", "target", str(Path(payload["target"]).expanduser()))
        elif doc.get("repo") and not self.store.read("/run/target"):
            changes.replace("run", "target", str(Path(doc["repo"]).expanduser()))
        if doc.get("mode") in ("new", "existing"):
            changes.replace("run", "mode", doc["mode"])
        self.store.log("plan", f"Plan ready: {len(plan['order'])} tasks in {len(plan['waves'])} waves",
                       extra=changes, etype="plan.updated", revision=plan["revision"])
        self._phase("execute", "Plan loaded")
        if payload.get("start", True) and self.runtime is not None:
            self.runtime.start_execution()

    def _lint_plan(self, doc: dict, payload: dict) -> None:
        """dag-lint before a plan enters the store (docs/DAG-WRITER-REQUIREMENTS.md R2).

        An ERROR refuses the load with payload_invalid, naming each rule id and path. A
        WARNING is logged and the load continues. The repo is the payload target, else the
        DAG's repo; the base is the DAG's base."""
        repo = payload.get("target") or doc.get("repo")
        try:
            warnings = dag_loader.refuse_lint_errors(doc, repo=repo)
        except dag_loader.Invalid as exc:
            raise ProtocolError("payload_invalid", exc.message, **(exc.details or {})) from exc
        if warnings:
            self.store.log("plan", f"dag-lint: {len(warnings)} warning(s); first: {warnings[0].line()}",
                           etype="plan.updated", lint_warnings=len(warnings))

    def _intake_say(self, ctype: str, payload: dict) -> None:
        self._say("user", payload["text"])

        def reply() -> None:
            state = self.store.snapshot()[1]
            answer = planner.chat_reply(self.completer, state)
            self._say("assistant", answer.text, ready=answer.ready)
        self._background("Thinking", reply)

    def _intake_detail(self, ctype: str, payload: dict) -> None:
        self.store.log("intake", f"Detail level set to {payload['level']}",
                       extra=Changes().replace("intake", "detail", payload["level"]), etype="run.config")

    def _intake_import(self, ctype: str, payload: dict) -> None:
        self._say("user", payload["text"], imported=True)

        def convert() -> None:
            draft = planner.from_import(self.completer, payload["text"])
            self.store.log("plan", "Imported list converted to a rough PRD",
                           extra=Changes().replace("plan", "rough_prd", draft.rough_prd), etype="plan.updated")
            self._say("assistant", draft.summary, ready=True)
        self._background("Reading your list", convert)

    def _intake_finish(self, ctype: str, payload: dict) -> None:
        if not self.store.read("/intake/messages"):
            raise ProtocolError("conflict", "Describe the project or import a list before you stop questions.")

        def finish() -> None:
            state = self.store.snapshot()[1]
            result = planner.finish(self.completer, state)
            plan = waves.compile_plan(result.tasks, self.store.read("/plan/revision", 0) + 1)
            plan.update(rough_prd=result.rough_prd, prd=result.prd)
            graph = architecture.initial(result.prd, plan)
            proposal = stack.propose(self.completer, result.prd, state["intake"]["messages"])
            name = result.prd.get("name") or self.store.read("/run/name")
            changes = (Changes().replace("plan", plan).replace("architecture", graph)
                       .replace("run", "name", name))
            self.store.log("plan", f"Plan ready: {len(plan['order'])} tasks in {len(plan['waves'])} waves",
                           extra=changes, etype="plan.updated", revision=plan["revision"])
            self._propose(proposal)
            self._phase("stack", "Stack proposal ready")
        self._background("Writing the plan", finish)

    # ---- stack -----------------------------------------------------------------------

    def _propose(self, proposal: stack.Proposal) -> None:
        self.store.log("stack", f"Proposed tech stack: {proposal.summary}",
                       extra=Changes().replace("stack", proposal.as_state()), etype="stack.proposed")

    def _stack_revise(self, ctype: str, payload: dict) -> None:
        def revise() -> None:
            state = self.store.snapshot()[1]
            proposal = stack.propose(self.completer, state["plan"]["prd"], state["intake"]["messages"],
                                     request=payload["request"], current=state["stack"])
            self._propose(proposal)
        self._background("Revising the stack", revise)

    def _stack_back(self, ctype: str, payload: dict) -> None:
        if self.store.read("/run/phase") == "bootstrap":
            # Only a failed bootstrap may go back. The user then edits the stack or the target.
            if self.store.read("/bootstrap/status") != "failed":
                raise ProtocolError("conflict", "stack.back from bootstrap needs a failed bootstrap.",
                                    status=self.store.read("/bootstrap/status"))
            changes = Changes().replace("stack", "accepted", False).replace("bootstrap", "status", "pending")
            self.store.log("stack", "Back to the stack proposal after a failed bootstrap", extra=changes,
                           etype="bootstrap.status")
            self._phase("stack", "Back to the stack proposal")
            return
        self._phase("intake", "Back to planning questions")

    def _stack_accept(self, ctype: str, payload: dict) -> None:
        mode = self.store.read("/run/mode")
        target = Path(payload["target"]).expanduser()
        if not target.is_absolute():
            raise ProtocolError("payload_invalid", "The target must be an absolute path or start with ~.",
                                field="target")
        if mode == "new" and target.exists() and any(target.iterdir()):
            raise ProtocolError("conflict", f"{target} is not empty. Choose an empty or new folder.",
                                field="target")
        if mode == "existing" and not (target / ".git").exists():
            raise ProtocolError("conflict", f"{target} is not a git repository.", field="target")
        changes = (Changes().replace("stack", "accepted", True).replace("run", "target", str(target))
                   .replace("bootstrap", "status", "running"))
        if payload.get("name"):
            changes.replace("run", "name", payload["name"])
        self.store.log("stack", f"Stack accepted. Bootstrapping {target}", extra=changes, etype="bootstrap.status")
        self._phase("bootstrap", "Bootstrap started")
        self._require_runtime().start_bootstrap()

    def _bootstrap_retry(self, ctype: str, payload: dict) -> None:
        if self.store.read("/bootstrap/status") != "failed":
            raise ProtocolError("conflict", "bootstrap.retry needs a failed bootstrap.",
                                status=self.store.read("/bootstrap/status"))
        runtime = self._require_runtime()
        if not callable(getattr(runtime, "retry_bootstrap", None)):
            raise ProtocolError("conflict", "This runtime cannot retry bootstrap. Use stack.back instead.")
        self.store.log("bootstrap", "Bootstrap retry started",
                       extra=Changes().replace("bootstrap", "status", "running"), etype="bootstrap.status")
        runtime.retry_bootstrap()

    # ---- configure and execute -------------------------------------------------------

    def _run_configure(self, ctype: str, payload: dict) -> None:
        changes = Changes()
        parts: list[str] = []
        if payload.get("rigor"):
            changes.replace("config", "rigor", payload["rigor"])
            parts.append(f"Rigor {payload['rigor']}")
        if payload.get("profile"):
            changes.replace("config", "profile", payload["profile"])
            parts.append(f"models {payload['profile']}")
        if payload.get("branch"):
            changes.replace("bootstrap", "branch", payload["branch"])
            if self.runtime and callable(getattr(self.runtime, "set_branch", None)):
                self.runtime.set_branch(payload["branch"])
            parts.append(f"branch {payload['branch']}")
        if payload.get("max_sessions") is not None:
            ms = int(payload["max_sessions"])
            if ms < 1 or ms > 16:
                raise ProtocolError("payload_invalid", "max_sessions must be between 1 and 16.", field="max_sessions")
            changes.replace("config", "max_sessions", ms)
            parts.append(f"max_sessions {ms}")
        if payload.get("implement_ahead") is not None:
            ia = bool(payload["implement_ahead"])
            changes.set("config", "implement_ahead", ia)
            parts.append(f"implement_ahead {str(ia).lower()}")
        if payload.get("threat_model"):
            path = payload["threat_model"].strip()
            if not path or path.startswith(("/", "-")) or ".." in path.split("/"):
                raise ProtocolError("payload_invalid", "threat_model must be a path in the repository.", field="threat_model")
            changes.set("config", "threat_model", path)
            parts.append(f"threat model {path}")
        if payload.get("service_overrides") is not None:
            self._check_service_overrides(payload["service_overrides"])
            changes.set("config", "service_overrides", payload["service_overrides"])
            parts.append(f"service settings for {', '.join(sorted(payload['service_overrides'])) or 'none'}")
        self.store.log("config", ", ".join(parts) or "Configuration unchanged",
                       extra=changes, etype="run.config")
        if self.runtime and callable(getattr(self.runtime, "_reconcile_quota_pause", None)):
            self.runtime._reconcile_quota_pause()
        if self.runtime and self.store.read("/run/phase") == "execute":
            self.runtime.wake()

    def _model_set(self, ctype: str, payload: dict) -> None:
        from . import models as models_mod
        from . import rigor as rigor_mod
        try:
            entries = models_mod.parse_cascade(payload["cascade"])
        except ValueError as error:
            raise ProtocolError("payload_invalid", str(error), field="cascade") from error
        only_mode = bool(payload.get("only", False))
        drain_mode = True if payload.get("drain") is None else bool(payload.get("drain"))
        until_spec = str(payload.get("until") or "").strip() or "3650d"
        try:
            only_until_epoch = models_mod.parse_until_spec(until_spec) if only_mode else None
        except ValueError as error:
            raise ProtocolError("payload_invalid", str(error), field="until") from error

        raw_roles = payload.get("roles")
        roles = [str(r).strip().lower() for r in raw_roles if str(r).strip()] if isinstance(raw_roles, list) else []
        prev_cascade = list(self.store.read("/config/provider_cascade") or [])
        prev_rc = dict(self.store.read("/config/role_cascades") or {})
        if roles:
            existing_rc = dict(prev_rc)
            for r in roles:
                existing_rc[r] = entries
            changes = Changes().set("config", "role_cascades", existing_rc)
        else:
            changes = Changes().set("config", "provider_cascade", entries)
        if not self.store.read("/config/dry_run"):
            for entry in entries:
                name = str(entry["provider"]).strip().lower()
                account = self.store.read(f"/accounts/{name}") or providers.blank_account(name)
                if not account.get("enabled"):
                    changes.set("accounts", name, {**account, "enabled": True})
        clear_cd = bool(payload.get("clear_cooldowns", True))
        saved_cd = dict(self.store.read("/config/cooldowns") or {})
        cd = models_mod.ProviderCooldowns()
        cd.restore(saved_cd)
        if clear_cd:
            lanes_to_clear: list[str] = []
            for entry in entries:
                prov = str(entry["provider"]).strip().lower()
                mod = str(entry.get("model") or "").strip()
                if mod:
                    lanes_to_clear.append(f"{prov}/{mod}")
                    if only_mode:
                        lanes_to_clear.append(prov)
                else:
                    lanes_to_clear.append(prov)
                    if only_mode:
                        for k in list(cd.snapshot().keys()):
                            if k.startswith(f"{prov}/"):
                                lanes_to_clear.append(k)
            if lanes_to_clear:
                cd.clear(lanes_to_clear, include_scheduled=only_mode)

        if only_mode and only_until_epoch is not None:
            allowed_whole_providers = {
                str(e["provider"]).strip().lower()
                for e in entries if not str(e.get("model") or "").strip()
            }
            allowed_providers_any = {
                str(e["provider"]).strip().lower() for e in entries
            }
            allowed_lanes = {
                f"{str(e['provider']).strip().lower()}/{str(e['model']).strip()}"
                for e in entries if str(e.get("model") or "").strip()
            }
            explicit_until = bool(str(payload.get("until") or "").strip())
            cur_snap = cd.snapshot()

            def _pause_if_needed(target_key: str, scope_kind: str) -> None:
                existing_meta = cur_snap.get(target_key)
                if isinstance(existing_meta, dict) and existing_meta.get("scheduled") and not explicit_until:
                    return
                cd.schedule_pause(
                    target_key,
                    only_until_epoch,
                    reason=f"excluded by 'jbi model --only' ({', '.join(sorted(allowed_lanes | allowed_whole_providers))})",
                    scope=scope_kind,
                )

            # Pause every known provider that has zero selected models in `entries`.
            all_provs = set((self.store.read("/accounts") or {}).keys()) - {"simulator"}
            for prov, _mod in models_mod.reviewer_overrides().values():
                all_provs.add(prov)
            for prov, _mod in getattr(rigor_mod, "FRONTIER_ESCALATION_MODELS", ()):
                all_provs.add(prov)
            for p in sorted(all_provs):
                if p not in allowed_providers_any:
                    _pause_if_needed(p, "provider")

            # For providers that share multiple model lanes (e.g. glm/anthropic-glm-5-4 vs
            # glm/anthropic-local-qwen4-35b-a3b), pause every known sibling lane not in `allowed_lanes`.
            candidate_entries: list[dict] = [*prev_cascade]
            for rc_list in prev_rc.values():
                if isinstance(rc_list, list):
                    candidate_entries.extend(rc_list)
            for prov, mod in models_mod.reviewer_overrides().values():
                candidate_entries.append({"provider": prov, "model": mod})
            for prov, mod in getattr(rigor_mod, "FRONTIER_ESCALATION_MODELS", ()):
                candidate_entries.append({"provider": prov, "model": mod})
            for sess in (self.store.read("/sessions") or {}).values():
                if isinstance(sess, dict) and sess.get("provider") and sess.get("model"):
                    candidate_entries.append({"provider": sess["provider"], "model": sess["model"]})
            for cand in candidate_entries:
                if not isinstance(cand, dict):
                    continue
                cp = str(cand.get("provider") or "").strip().lower()
                cm = str(cand.get("model") or "").strip()
                if not cp or not cm or cp in allowed_whole_providers or cp not in allowed_providers_any:
                    continue
                lane_key = f"{cp}/{cm}"
                if lane_key not in allowed_lanes:
                    _pause_if_needed(lane_key, "lane")
            changes.set("config", "implement_ahead", True)

        new_cd_snap = cd.snapshot()
        if new_cd_snap != saved_cd:
            changes.set("config", "cooldowns", new_cd_snap)

        # A provider-only entry has no model: it resolves by tier at selection time.
        order = ", ".join(f"{e['provider']}/{e['model']}" if e.get("model") else f"{e['provider']} (by tier)"
                          for e in entries)
        mode_tag = " [only mode]" if only_mode else ""
        self.store.log("config", f"Cascade updated{mode_tag}: {order}", extra=changes, etype="run.config")
        if self.runtime is not None and callable(getattr(self.runtime, "on_cascade_updated", None)):
            try:
                self.runtime.on_cascade_updated(
                    entries,
                    clear_cooldowns=clear_cd,
                    drain=drain_mode,
                    only=only_mode,
                    cooldowns_snapshot=new_cd_snap,
                )
            except TypeError:
                self.runtime.on_cascade_updated(entries, clear_cooldowns=clear_cd)
        else:
            if self.runtime is not None:
                cooldowns = getattr(self.runtime, "cooldowns", None)
                if cooldowns is not None and callable(getattr(cooldowns, "restore", None)):
                    cooldowns.restore(new_cd_snap)
            if self.runtime and self.store.read("/run/phase") == "execute":
                self.runtime.wake()

    def _provider_pause(self, ctype: str, payload: dict) -> None:
        from . import models as models_mod
        try:
            norm_target, scope = models_mod.normalize_pause_target(payload["target"])
            until_epoch = models_mod.parse_until_spec(payload["until"])
        except ValueError as error:
            raise ProtocolError("payload_invalid", str(error)) from error
        reason = str(payload.get("reason") or "").strip()
        impl_ahead = payload.get("implement_ahead")
        enable_ahead = True if impl_ahead is None else bool(impl_ahead)
        drain_mode = True if payload.get("drain") is None else bool(payload.get("drain"))
        reset_utc = models_mod._iso_utc(until_epoch)
        use_reason = reason or f"scheduled operator pause until {reset_utc}"

        saved_cd = dict(self.store.read("/config/cooldowns") or {})
        cd = models_mod.ProviderCooldowns()
        cd.restore(saved_cd)
        cd.schedule_pause(norm_target, until_epoch, reason=use_reason, scope=scope)
        new_snap = cd.snapshot()

        changes = Changes().set("config", "cooldowns", new_snap)
        if enable_ahead:
            changes.set("config", "implement_ahead", True)
        drain_note = "draining active sessions with WIP preserved" if drain_mode else "ongoing sessions finish uninterrupted"
        self.store.log(
            "cascade",
            f"Scheduled pause on {norm_target} until {reset_utc} "
            f"(implement_ahead={'true' if enable_ahead else 'false'}; {drain_note})",
            extra=changes,
            etype="run.config",
        )
        if self.runtime is not None and callable(getattr(self.runtime, "schedule_provider_pause", None)):
            try:
                self.runtime.schedule_provider_pause(norm_target, until_epoch, reason=use_reason, drain=drain_mode)
            except TypeError:
                self.runtime.schedule_provider_pause(norm_target, until_epoch, reason=use_reason)
        elif self.runtime and self.store.read("/run/phase") == "execute":
            self.runtime.wake()

    def _provider_resume(self, ctype: str, payload: dict) -> None:
        from . import models as models_mod
        try:
            norm_target, scope = models_mod.normalize_pause_target(payload["target"])
        except ValueError as error:
            raise ProtocolError("payload_invalid", str(error)) from error

        saved_cd = dict(self.store.read("/config/cooldowns") or {})
        cd = models_mod.ProviderCooldowns()
        cd.restore(saved_cd)
        cleared = cd.resume_target(norm_target)
        new_snap = cd.snapshot()

        changes = Changes().set("config", "cooldowns", new_snap)
        self.store.log(
            "cascade",
            f"Resumed {norm_target} ({len(cleared)} cooldown key(s) cleared); waking awaiting_review and ready work",
            extra=changes,
            etype="run.config",
        )
        if self.runtime is not None and callable(getattr(self.runtime, "resume_provider_pause", None)):
            self.runtime.resume_provider_pause(norm_target)
        elif self.runtime and self.store.read("/run/phase") == "execute":
            self.runtime.wake()

    def _run_start(self, ctype: str, payload: dict) -> None:
        self._phase("execute", "Build started")
        self._require_runtime().start_execution()

    def _task(self, tid: str) -> dict:
        task = self.store.read(f"/plan/tasks/{tid}")
        if task is None:
            raise ProtocolError("not_found", f"No task {tid!r} in the plan.", task=tid)
        return task

    def _task_amend(self, ctype: str, payload: dict) -> None:
        """Replace a task's goal, done criteria or invariants. Each change keeps the old value and
        the reason in `amendments`, so the brief of the next attempt and the audit trail agree."""
        task = self._task(payload["task"])
        fields = [k for k in ("goal", "done_criteria", "invariants", "spec_details", "acceptance", "needs_env")
                  if k in payload]
        if not fields:
            raise ProtocolError("payload_invalid", "task.amend needs goal, done_criteria, invariants, spec_details, acceptance or needs_env", task=payload["task"])
        reason = str(payload.get("reason") or "").strip()
        if not reason:
            raise ProtocolError("payload_invalid", "task.amend needs a reason", task=payload["task"])
        for k in ("done_criteria", "invariants", "spec_details"):
            if k in payload and not all(isinstance(x, str) and x.strip() for x in payload[k]):
                raise ProtocolError("payload_invalid", f"{k} must be a list of non-empty strings", task=payload["task"])
        if not all(protocol.ENV_NAME.match(x) for x in payload.get("needs_env") or ()):
            # The text shows no entry: a person can paste NAME=value by mistake.
            raise ProtocolError("payload_invalid", "needs_env takes names of environment variables only, never a value",
                                task=payload["task"])
        if "acceptance" in payload and not str(payload["acceptance"]).strip():
            raise ProtocolError("payload_invalid", "acceptance must be a non-empty command", task=payload["task"])
        self._proof(payload)                    # the command log keeps these fields, so check them also when no input needs them
        changes = Changes()
        # A session starts before this change or after it, never between. A park of the task also waits for this check.
        with self._session_start_lock():
            task = self._task(payload["task"])
            proof = self._keep_input(changes, payload["task"], {k: payload[k] for k in fields}, payload)
            record = {"at": time.time(), "reason": reason, **({"confirmation": proof} if proof else {}),
                      "before": {k: task.get(k) for k in fields}, "after": {k: payload[k] for k in fields}}
            for k in fields:
                changes.set("plan", "tasks", payload["task"], k, payload[k])
            changes.set("plan", "tasks", payload["task"], "amendments", [*(task.get("amendments") or []), record])
            self.store.log("config", f"{payload['task']}: amended {', '.join(fields)}: {reason[:200]}",
                           extra=changes, etype="task.amend", task=payload["task"])
        if self.runtime and self.store.read("/run/phase") == "execute":
            if callable(getattr(self.runtime, "amended", None)):
                self.runtime.amended(payload["task"])
            if (task.get("waits_for") == "change spec" and task.get("status") == "paused"
                    and not self._input_refusal(payload["task"])):
                self.runtime.control(payload["task"], "retry")
            tell = getattr(self.runtime, "tell_implementer", None)
            if tell is not None:                        # a live agent read its brief before this change
                tell(payload["task"], f"The task changed while you work. Reason: {reason}\n" + "\n".join(
                    f"New {k}: {json.dumps(payload[k], ensure_ascii=False)}" for k in fields))
            self.runtime.wake()

    def _lint_tree_and_additive(self) -> tuple[dag_lint.Tree | None, tuple[str, ...]]:
        """Read the base commit tree and additive paths for `task.add` lint checks, or fall back cleanly."""
        from . import tracking
        repo = self.store.read("/run/target")
        if not repo:
            return None, ()
        repo_path = Path(repo).expanduser()
        base = self.store.read("/bootstrap/base_branch") or "HEAD"
        if (repo_path / ".git").exists():
            try:
                tree = dag_lint.Tree(repo_path, base)
                return tree, tree.additive_paths()
            except Exception:
                pass
        return None, tracking.load_additive_paths(repo_path)

    def _task_add(self, ctype: str, payload: dict) -> None:
        """Add one task to the live plan. The merged plan passes the same validation as a loaded plan."""
        spec, reason = dict(payload["spec"]), str(payload["reason"]).strip()
        tid = str(spec.get("id") or "")
        plan = self.store.read("/plan") or {}
        tasks = plan.get("tasks") or {}
        if not reason:
            raise ProtocolError("payload_invalid", "task.add needs a reason")
        if tid in tasks:
            raise ProtocolError("conflict", f"task {tid} exists", task=tid)
        dependents = list(payload.get("dependents") or [])
        for dep in dependents:
            if self._task(dep)["status"] != "blocked":
                raise ProtocolError("conflict", f"{dep} has started; only a blocked task can wait for a new task", task=dep)
        try:
            dag_loader.validate_strict_spec([spec])
            size = dag_lint.task_size([spec])
            tree, additive = self._lint_tree_and_additive()
            oversized = dag_lint.task_oversized_risk([spec], tree=tree)
            merged = [{**t, "deps": [*t["deps"], tid]} if t["id"] in dependents else t for t in tasks.values()]
            waves.validate([*merged, spec])
            closed = {t["id"] for t in merged if t.get("status") in ("merged", "done", "skipped")}
            conflicts = [
                f for f in dag_lint.owns_conflicts([*merged, spec], additive=additive)
                if (f.task == tid and f.path not in closed) or (f.path == tid and f.task not in closed)
            ]
            lint_errors = [*[f for f in size if f.code == "L033"], *oversized, *conflicts]
            if lint_errors:
                raise ValueError(dag_lint.describe(lint_errors))
            new = waves.normalize(spec)
        except ValueError as exc:
            raise ProtocolError("payload_invalid", str(exc)) from exc
        wave = max((int(tasks[d].get("wave") or 1) for d in new["deps"]), default=0) + 1
        groups = [list(g) for g in plan.get("waves") or []]
        while len(groups) < wave:
            groups.append([])
        groups[wave - 1].append(tid)
        new.update(wave=wave, status="paused" if new.get("hold") else "blocked" if new["deps"] else "ready",
                   amendments=[{"at": time.time(), "reason": reason, "before": {}, "after": {"added": True}}])
        changes = Changes().set("plan", "tasks", tid, new)
        changes.set("plan", "order", [*(plan.get("order") or []), tid]).set("plan", "waves", groups)
        for dep in dependents:
            changes.set("plan", "tasks", dep, "deps", [*tasks[dep]["deps"], tid])
        self.store.log("config", f"{tid}: added to the plan: {reason[:200]}"
                       + "".join(f" ({f.line()})" for f in size), extra=changes, etype="task.amend", task=tid)
        if self.runtime and self.store.read("/run/phase") == "execute":
            self.runtime.wake()

    def _session_start_lock(self):
        """The lock that the runtime holds while it compares a brief with the record and starts the session."""
        lock = getattr(self.runtime, "_lock", None)
        return lock if hasattr(lock, "__enter__") and hasattr(lock, "__exit__") else contextlib.nullcontext()

    def _task_override(self, ctype: str, payload: dict) -> None:
        """Apply per-task overrides. Hold the runtime lock across lease and store writes for `owns`."""
        self._task(payload["task"])
        override = {k: payload[k] for k in ("rigor", "profile", "model", "pin") if payload.get(k)}
        # A task field write uses set (a JSON-patch add): a plan built before the field
        # existed has no such key, and a replace of a missing key fails the command.
        changes = Changes()
        parts = [f"{k} {v}" for k, v in override.items()]
        # Validate services and service_overrides first: a refusal must leave owns and every other field unchanged.
        names = (self._task_services_override(payload["task"], payload["services"])
                 if "services" in payload else None)
        if "service_overrides" in payload:
            self._check_service_overrides(payload["service_overrides"])
        turn = getattr(self.runtime, "owns_turn", None) if "owns" in payload else None
        with turn(payload["task"], payload["owns"]) if turn else contextlib.nullcontext(), self._session_start_lock():
            if "owns" in payload:
                owns = list(payload["owns"])
                if self.runtime and callable(getattr(self.runtime, "update_task_owns", None)):
                    try:
                        owns = self.runtime.update_task_owns(payload["task"], owns)
                    except Exception as exc:
                        raise ProtocolError("conflict", str(exc), task=payload["task"]) from exc
                changes.set("plan", "tasks", payload["task"], "owns", owns)
                if owed := (task := self._task(payload["task"])).get("reverts_owed"):     # a file that it gets now is its work
                    old, new = ({p for p in owed if worktrees.path_owned(p, o) and not worktrees.is_read_only_path(
                        p, o, task.get("reads") or [])} for o in (task.get("owns") or [], owns))
                    changes.set("plan", "tasks", payload["task"], "reverts_owed", sorted({*owed} - (new - old)) or None)
                parts.append(f"owns ({len(owns)} paths)")
            if "services" in payload:
                changes.set("plan", "tasks", payload["task"], "services", names)
                parts.append(f"services ({', '.join(names) or 'none'})")
            if "service_overrides" in payload:
                changes.set("plan", "tasks", payload["task"], "service_overrides", payload["service_overrides"])
                parts.append(f"service settings for {', '.join(sorted(payload['service_overrides'])) or 'none'}")
            if override or not ({"owns", "services", "service_overrides"} & set(payload)):
                changes.set("plan", "tasks", payload["task"], "override", override)
            text = ", ".join(parts) or "defaults"
            self.store.log("config", f"{payload['task']}: {text}",
                           extra=changes, etype="task.override", task=payload["task"])
        if self.runtime and self.store.read("/run/phase") == "execute":
            self.runtime.wake()

    def _check_service_overrides(self, overrides: dict) -> None:
        from . import services as services_mod
        reload_cfg = getattr(self.runtime, "_reload_services_config", None) if self.runtime else None
        if callable(reload_cfg):
            reload_cfg()
        config = getattr(self.runtime, "services_config", None) if self.runtime else None
        try:
            if config is None and getattr(self.runtime, "repo", None) is not None:
                config = services_mod.load_config(self.runtime.repo)
            services_mod.with_overrides(config or services_mod.ServicesConfig({}), overrides)
        except services_mod.ServicesConfigError as exc:
            raise ProtocolError("payload_invalid", str(exc), field="service_overrides") from exc

    def _task_services_override(self, tid: str, names: list) -> list[str]:
        """Validate a `services` override against the run's services config. The new list
        applies to the next session of the task; a running session keeps its grants."""
        from . import services as services_mod
        reload_cfg = getattr(self.runtime, "_reload_services_config", None) if self.runtime else None
        if callable(reload_cfg):
            reload_cfg()
        config = getattr(self.runtime, "services_config", None) if self.runtime else None
        repo = getattr(self.runtime, "repo", None) if self.runtime else None
        try:
            if config is None and repo is not None:
                config = services_mod.load_config(repo)
            services_mod.validate_task_services(config, {tid: {"services": list(names)}})
        except services_mod.ServicesConfigError as exc:
            raise ProtocolError("payload_invalid", str(exc), field="services", task=tid) from exc
        return [str(n) for n in names]

    def _keep_input(self, changes: Changes, tid: str, fields: dict, payload: dict) -> dict | None:
        """Refuse a change that drops an open input of a task with no confirmation. Record the confirmation in the task."""
        check = getattr(self.runtime, "amend_refusal", None)
        refusal = check(tid, fields) if callable(check) else None
        if not refusal:
            return None
        proof = self._proof(payload)
        if not proof:
            raise ProtocolError("conflict", refusal, task=tid)
        changes.set("plan", "tasks", tid, "release_confirmation", proof)
        return proof

    def _input_refusal(self, tid: str) -> str | None:
        """Why a parked task must stay parked, or None. The text names each missing value or act."""
        check = getattr(self.runtime, "input_refusal", None)
        return check(tid) if callable(check) else None

    def _task_control(self, ctype: str, payload: dict) -> None:
        payload = self._reviews_first(payload)
        action = ctype.split(".", 1)[1]
        refusal = self._input_refusal(payload["task"]) if action in ("resume", "retry") else None
        if refusal:
            raise ProtocolError("conflict", refusal, task=payload["task"])
        names = {"pause": ("sender", "reason", "stop"), "resume": ("resume_after",)}.get(action, ())    # a refused resume writes nothing
        named = {k: payload[k] for k in names if payload.get(k)}
        self._require_runtime().control(payload["task"], action, **named)

    def _ci_notice(self, ctype: str, payload: dict) -> None:
        notice = {**(payload.get("data") or {}), **{k: v for k, v in payload.items() if k != "data"}}
        verdict = notice.get("verdict")
        if verdict not in protocol.CI_VERDICTS:
            raise ProtocolError("payload_invalid", "ci.notice needs a valid 'verdict'.", field="verdict")
        tid = ci_adapter.match_task(self.store.read("/plan"), notice)
        if self.runtime is not None and callable(getattr(self.runtime, "ci_notice", None)):
            self.runtime.ci_notice(tid, notice)
            return
        raise ProtocolError("conflict", "The runtime must verify every merge through ci-conductor.")

    def _reviews_first(self, payload: dict) -> dict:
        """The payload of a task control. A named position after the reviews needs a review record, else acceptance is next."""
        task, after = self._task(payload["task"]), payload.get("resume_after")
        level = rigor.effective(task, self.store.read("/config") or {})[0]
        review = next((i for i, s in enumerate(rigor.pipeline(level)) if s.role == "review"), None)
        if not after or review is None or rigor.stage_index(level, after) < review or rigor.has_review_record(task):
            return payload
        self.store.log("task", f"{payload['task']}: no review has a record; the reviews run before {after}", task=payload["task"])
        return {**payload, "resume_after": "implement"}

    def _request_answer(self, ctype: str, payload: dict) -> None:
        request = self.store.read(f"/requests/{payload['request']}")
        if request is None or request.get("status") != "open":
            raise ProtocolError("conflict", "That request is not open.", request=payload["request"])
        if payload.get("revision") not in (None, outlet.revision(request)):
            raise ProtocolError("conflict", "The request changed after this question. Read it again.", request=payload["request"])
        if str(payload["answer"]).strip() == "guidance":
            raise ProtocolError("payload_invalid", "Write the guidance as the answer.", request=payload["request"])
        self._proof(payload)                    # as in `task.amend`: also for `skip`
        changes = (Changes().replace("requests", payload["request"], "status", "answered")
                   .set("requests", payload["request"], "answer", payload["answer"]))
        if payload.get("sender"):
            changes.set("requests", payload["request"], "answered_by", payload["sender"])
        if request.get("kind") == "needs-input" and payload["answer"].strip() != "skip":
            changes.set("requests", payload["request"], "confirmation", self._confirm_input(request, payload))
        self.store.log("request", f"Answered: {request['title']}", extra=changes,
                       etype="request.answered", request=payload["request"])
        if request.get("owner") == "runtime" and self.runtime:
            self.runtime.answer(payload["request"], payload["answer"])

    def _confirm_input(self, request: dict, payload: dict) -> dict:
        """Check the answer to a needs-input request before anything changes. Return its record, or refuse it."""
        proof = self._proof(payload)
        self._require_runtime().confirm_input(request["task"], proof, confirms=payload["answer"].strip() == "done",
                                             seen=(payload["request"], outlet.revision(request)))
        return {**(proof or {}), "sender": payload.get("sender")}

    @staticmethod
    def _proof(payload: dict) -> dict | None:
        """The record of who confirmed the act of a person, or None. It holds no words: they can hold a value."""
        by, card = payload.get("confirmed_by"), payload.get("card")
        if card and not protocol.CARD_ID.match(card):
            raise ProtocolError("payload_invalid", "card must be the id of a board card, for example card-12", field="card")
        if by and not protocol.CONFIRMER.match(by):
            raise ProtocolError("payload_invalid", "confirmed_by must be a short name", field="confirmed_by")
        words = str(payload.get("founder_words") or "")
        if re.search(r"[A-Za-z_]\w*[\"']?\s*=\s*\S", words):         # the error does not repeat the text: it can hold a value
            raise ProtocolError("payload_invalid", "founder_words must not hold NAME=value. Write what the founder said, with no value",
                                field="founder_words")
        if not by or not (card or words.strip()):
            return None
        return {"by": by, "card": card, "words_given": bool(payload.get("founder_words")), "at": now()}

    def _message_send(self, ctype: str, payload: dict) -> None:
        try:
            self._require_runtime().send_message(payload["target"], payload["text"],
                                                 bool(payload.get("all_sessions", False)))
        except ValueError as error:
            raise ProtocolError("conflict", str(error), field="target") from error

    # ---- accounts ----------------------------------------------------------------------

    def _account_set(self, ctype: str, payload: dict) -> None:
        name = payload["provider"]
        if name not in providers.catalog()["providers"]:
            raise ProtocolError("payload_invalid", f"Unknown provider {name!r}.", field="provider")
        key_note = providers.store_key(name, payload["api_key"]) if payload.get("api_key") else None
        account = self.store.read(f"/accounts/{name}") or providers.blank_account(name)
        account["enabled"] = payload["enabled"]
        if key_note:
            account["key"] = key_note
        self.store.log("account", f"{account['label']} {'enabled' if account['enabled'] else 'disabled'}",
                       extra=Changes().set("accounts", name, account), etype="account.status", provider=name)

    def _account_probe(self, ctype: str, payload: dict) -> None:
        name = payload["provider"]
        if name not in providers.catalog()["providers"]:
            raise ProtocolError("payload_invalid", f"Unknown provider {name!r}.", field="provider")

        def probe() -> None:
            result = providers.probe(name)
            account = self.store.read(f"/accounts/{name}") or providers.blank_account(name)
            account.update(status=result.status, detail=result.detail, checked=now(), models=result.models)
            self.store.log("account", f"{account['label']}: {result.status}",
                           extra=Changes().set("accounts", name, account), etype="account.status", provider=name)
        threading.Thread(target=probe, name=f"jbi-probe-{name}", daemon=True).start()

    # ---- architecture ------------------------------------------------------------------

    def _architecture_refresh(self, ctype: str, payload: dict) -> None:
        self.sync_architecture("refresh", None, None)

    def sync_architecture(self, event: str, task: str | None, patch: dict | None) -> None:
        """The architecture.sync hook. Applies a structural patch only when one is valid."""
        with self.store.lock:
            graph, plan = self.store.read("/architecture"), self.store.read("/plan")
            result = architecture.sync(graph, plan, event=event, task=task, patch=patch)
            if result.changed:
                self.store.log("architecture", result.summary,
                               extra=Changes().replace("architecture", result.graph),
                               etype="architecture.updated", trigger=event)

    # ---- hooks from the runtime --------------------------------------------------------

    def bootstrap_finished(self, ok: bool, detail: str, commit: str | None) -> None:
        changes = Changes().replace("bootstrap", "status", "passed" if ok else "failed")
        self.store.log("bootstrap", "Bootstrap passed" if ok else f"Bootstrap failed: {detail}",
                       extra=changes, etype="bootstrap.status")
        if ok:
            self.sync_architecture("bootstrap.completed", None, None)
            self._phase("configure", "Choose rigor and models")

    def task_merged(self, task: str, commit: str, architecture_patch: dict | None) -> None:
        self.sync_architecture("task.merged", task, architecture_patch)

    def wave_completed(self, wave: int) -> None:
        self.sync_architecture("wave.completed", None, None)
        self.store.log("wave", f"Wave {wave} complete", wave=wave)

    def all_merged(self) -> None:
        self._phase("complete", "Every task is merged")

    def stopped(self, mode: str) -> None:
        self.store.log("run", f"Stop mode {mode} complete", etype="run.stopping", mode=mode)

    def _run_pause(self, ctype: str, payload: dict) -> None:
        force = bool(payload.get("force", False))
        if self.runtime and callable(getattr(self.runtime, "pause_all", None)):
            paused = self.runtime.pause_all(force=force)
            verb = "interrupted" if force else "suspended"
            self.store.log("run", f"Operator paused run ({len(paused)} active task(s) {verb})",
                           etype="run.config")
        else:
            self.store.log("run", "Operator paused run",
                           extra=Changes().set("run", "operator_pause", {
                               "paused": True,
                               "mode": "hard" if force else "soft",
                               "since": now(),
                               "paused_tasks": [],
                           }),
                           etype="run.config")

    def _run_resume(self, ctype: str, payload: dict) -> None:
        inc_user = bool(payload.get("include_user", False))
        if self.runtime and callable(getattr(self.runtime, "resume_all", None)):
            resumed = self.runtime.resume_all(include_user=inc_user)
            self.store.log("run", f"Operator resumed run ({len(resumed)} paused task(s) readied)",
                           etype="run.config")
        else:
            self.store.log("run", "Operator resumed run",
                           extra=Changes().set("run", "operator_pause", None),
                           etype="run.config")

    def _run_stop(self, ctype: str, payload: dict) -> None:
        mode = payload["mode"]
        self.store.log("run", f"Stop requested: {mode}",
                       extra=Changes().replace("run", "stopping", {"mode": mode, "since": now()}),
                       etype="run.stopping", mode=mode)
        if self.runtime:
            self.runtime.stop(mode)
        else:
            self.stopped(mode)
