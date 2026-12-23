---
name: dev-pipeline
description: Use interface-llm, ci-conductor, and just-build-it to compile, contextualize, verify, preview, and execute task DAGs from planning docs.
---

# dev-pipeline

Use `interface-llm`, `ci-conductor`, and `just-build-it` (`jbi`) to compile task DAGs into waves, dispatch bounded briefs to isolated worktrees, run deterministic reviews, and land PRs through the CI train.

## 1. The Three Services
- `interface-llm` (`illm`): Local service bus and session mailbox (`illm services`, `illm help <service>`, `illm call <service> <verb>`, `~/.local/share/interface-llm/mailbox/<session>.jsonl`). Delivers event-driven `interface-llm notice` completions without polling.
- `ci-conductor`: Admissions-guarded CI and merge train (`illm call ci-conductor submit --pr <N> --branch <B> --sha <SHA> --session <S>`). Runs verification lanes, records `~/.local/state/ci-train/history.jsonl`, squash-merges green PRs, and posts completion notices to the caller's `illm` mailbox.
- `just-build-it` (`jbi`): Deterministic wave compiler, multi-stage supervisor (`implement`, `acceptance`, `verify`, 4-way `review-cascade` + `review-ds-1..3`, `security`, `test-audit`, `methodology-audit`, `dry-run`, `merge`), ceremony runner (`python3 -m jbi.ceremony`), and no-LLM metrics + DAG preview UI (`--preview`).

## 2. DAG Format and `jbi.dag_tool` (`docs/DAG-FORMAT.md`)
`jbi.dag_loader.load` validates restricted YAML (`.yaml`) and planning JSON (`dag.json`) before dispatch and refuses invalid IDs, unsafe `owns` paths, unknown `deps`, or cycles (`409 conflict`).
- Construct and edit DAGs with `python3 -m jbi.dag_tool`:
  - `new <file> --project <P> --repo <R> --mode existing|new --waves auto|explicit [--id <ID> --title <T>]`
  - `new-v2 <file> --node <NODE> --title <T> --repo <R> [--base <REF> --project <P> --behaviours <N>]`
  - `add-task <file> --id <ID> --title <T> --goal <G> --deps <D> --owns <PATHS> --acceptance <CMD> [--effort S|M|L] [--feature <FID>]`
  - `add-dep <file> --task <ID> --dep <DEP>`
  - `add-subtask <file> --node <NODE> --id <SUB_ID> --batch <B> --title <T> --deps <D> --owns <PATHS> [--feature <FID>]`
  - `list-subtasks <file> [--node <NODE>] [--json]`
  - `add-feature <file> --id <FID> --title <T> --tasks <ID1,ID2> --e2e-acceptance <CMD> --test-surface <SURFACE>`
  - `list-features <file> [--json]` and `remove-feature <file> --id <FID>`
  - `set-wave <file> --wave <N> --tasks <ID1,ID2>`
  - `remove-task <file> --id <ID> [--prune-deps]`
  - `unfilled <file>`, `validate <file> [--json]`, and `show <file> [--json]`

## 3. Standing Rule: Compiling Execution DAGs from Planning Docs
When building an execution DAG from `.planning` `PLAN.md` and `SPEC.md` documents, follow these mandatory rules so smaller, simpler models can implement every task without guessing:

1. **Zero-Omission Batch Extraction**:
   - Read every node's `PLAN.md` and `SPEC.md` end to end, including all ordered batches (and sub-batches such as `B4a`), frame corrections, amendments, and founder card rulings (`tpv1-planning-*`, `integration-*`).
   - Do not invent or merge batches. Every batch in the `PLAN.md` becomes its own task (`<NODE>-<BATCH>`).
2. **Self-Contained Task Contextualization for Smaller Models**:
   - Never write a one-line summary as the task specification. Populate every task with complete, self-contained fields:
     - `goal`: Multi-sentence technical specification naming the exact files, classes, functions, ports, entities, routes, state transitions, and error codes to build.
     - `spec_details`: Upstream deliverables consumed, downstream consumers, frame corrections, and founder card answers that modify earlier sections of the plan.
     - `contracts`: Exact TypeScript/Python interfaces, port signatures, MongoDB/SQLite collections, index tuples, and HTTP/gRPC endpoints for that batch.
     - `invariants`: Transaction boundaries, CAS/generation fences, authority checks, and forbidden shortcuts (for example, no local outbox/receipt duplicates where shared E01/D02 stores apply).
     - `test_cases`: Every EARS test case ID (`<NODE>-Tnn`) assigned to the batch with its trigger and required assertions.
     - `done_criteria`: Explicit exit checklist for the batch.
     - `owns`: Complete list of existing and proposed relative file paths touched by the batch (zero omitted files).
     - `acceptance`: Exact executable verification command that exits `0` only when the batch passes.
3. **Dependency and Maximum-Parallelism Rules**:
   - Batch `N` of a node depends on batch `N-1` of the same node.
   - Batch `1` of a node depends on the parent node's `deps` and on all batch tasks of any upstream wave nodes it depends on.
   - Independent batches across nodes must be placed in the same wave for maximum parallelism.
4. **Mandatory Verification Audit Before Handoff**:
   - Run a verification pass comparing the generated DAG against every source `PLAN.md`:
     - Verify every batch, every file in the plan's file table (including `Main`-owned and `infra/` files), every EARS test case (`T01..Tnn`), and every frame correction/amendment is accounted for in the DAG.
     - Verify that no test-only task (`owns` limited to test, spec, or e2e paths) requires or tests a missing production route, worker, or config file that no earlier dependency task owns or creates.
     - Run `python3 -m jbi.dag_tool unfilled <dag-file>`, `python3 -m jbi.dag_tool validate <dag-file>`, `python3 -m jbi.dag_lint <dag-file>`, and `python3 -m jbi.dag_tool show <dag-file>`, and confirm zero errors (including zero `L016` service-unlisted, `L017` test-only-unowned-prod-ref, and `L027`–`L030` complete-feature findings).
5. **Ownership-Gap Prevention Rules (Founder 2026-12-01)**:
   - Never drop a `Main`-owned, `all-admin`, or `infra/` row from a `PLAN.md` file table while still assigning a downstream test batch to verify that surface.
   - Check every route or worker a proof batch exercises before splitting the batch: if production only accepts (`202 pending`) without a finalizer or worker, add an explicit prerequisite production task in `deps`.
   - When a running task opens an `ownership_gap` request (`OUT_OF_SCOPE [<path>]: <reason>`), fix the DAG or land the missing production prerequisite before retrying the task.
6. **Complete-Feature and Stable-End-State Rules (Founder 2026-12-11)**:
   - Every DAG ships complete, end-to-end testable features and leaves the application in a stable, testable state.
   - Do not split a feature across separate DAGs.
   - Do not ship a backend without the UI or API surface, or a UI without the backend.
   - Do not leave dead or unreachable code that waits for a later DAG.
   - If a feature does not fit in the current DAG, move the complete feature to the next DAG.
   - Do not make a task depend on an unmerged task in another unfinished DAG.
   - List only merged upstream IDs in `completed_deps`.
   - Declare the top-level `features` list in every DAG with `id`, `title`, `tasks`, `e2e_acceptance`, and `test_surface`.
   - Add a final verification task that proves the application is stable and every declared feature works end-to-end.
7. **Mandatory Pre-Launch Design Interrogation and 2-Round Review Gate (Founder 2026-12-22)**:
   - Before writing a new feature DAG from a founder ask, run an interactive interrogation (`/grill-me`) to lock source-of-truth, UI surface, sync/conflict policy, external side-effect authority, and explicit non-goals.
   - Before launching JBI, run **two independent review rounds** against the live repository:
     - **Round 1 (Security & Authority + Completeness & Wiring in parallel):** Verify the actual ORM and storage stack, `P02` store-registry / privacy / `a02-auth-deployment.rc.json` pins, `R01-T20` scheduler lease census, `StytchAuthGuard`/`TenantGuard`/`@RequireSessionOrigin()` coverage, `E01` / idempotency for outbound side effects, caller/voice/OAuth security boundaries, and exact real file paths across backend, `tg-module-spec`, and `tangram-ui`.
     - **Round 2 (Post-Fix Verification):** Confirm every Round 1 finding is resolved in the SPEC and DAG, every existing `owns` path and `acceptance` spec exists in the repo, Wave 1 has zero `owns` overlap, and `jbi.dag_tool unfilled`, `validate`, and `jbi.dag_lint` all pass with zero findings.
   - Never start a JBI execution instance until both review rounds pass and `dag-lint` is clean.
8. **Prerequisite and Credential Readiness Gate (`L031`, Founder 2026-12-22)**:
   - Declare every external founder prerequisite (API keys, OAuth client IDs/secrets, DNS/console approvals) in a top-level `prereqs` array on the DAG (`kind: "env"` with `env_var` + `env_file`, or `kind: "manual"` with `status: "ready"|"pending"`).
   - `python3 -m jbi.dag_lint <dag-file>` enforces rule `L031` (`ERROR`) whenever any declared prerequisite is missing or `pending`.
   - Collect and configure all required founder keys/approvals BEFORE launching JBI (`--start`), so JBI never pauses mid-run waiting on missing credentials.
