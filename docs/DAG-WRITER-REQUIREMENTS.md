# DAG writer, DAG specification and outcome deck: requirements

Status: OPEN. Owner: work6. Started 2026-11-30.
Research input: `~/.tangram-dev/evidence/dag-writer-research-20261130/dag-writer-design.md` (526 lines,
failure classification of run r-20261126-095102, recommended pipeline, schema outline, presentation).
Each requirement quotes the founder's words (voice input; obvious transcription errors are corrected in
brackets). A requirement is closed only when the named check proves it.

## R1. A JSON Schema for the DAG, enforced
Founder: "let us build the JSON schema for the DAG and enforce its requirement".
- `jbi/data/dag.schema.json` (draft 2020-12). `dag_loader.load` refuses a DAG that does not match it.
- Every section is required. An unused section holds `{"none": "<reason>"}`; an empty list is refused.
- Every owned path declares its kind: `edit`, `create`, `append` or `generated`.
- Check: a schema test suite with one refusal arm per required field.

## R2. dag-lint inside the DAG specification process and inside JBI
Founder: "build dag lint into the DAG specification process. This should also be a feature of JBI."
- The writer runs `jbi dag-lint` and fixes every finding before hand-over. JBI runs it again at load.
- Content checks against the base commit: L001 owned path absent, L002 overlapping owns not ordered by deps,
  L003 acceptance path absent (built, commit 043bd48). More rules: design section 6.1.
- Check: tests/test_dag_lint.py; a red run on the real wave 6/7 files.
- L005 owns-prefix: an owned path is absent, and an existing path ends with "/<owned path>", so the
  owned path lost a leading directory (the R01-B4a case). L006 owns-same-name: an owned path is absent,
  not declared as created, and only the file NAME matches elsewhere (often a new harness.ts or page.tsx).
- Severity: on v1 only L005 is an ERROR, because a v1 DAG cannot declare a created file. Measured
  2026-11-30 against origin/develop: L005 matches R01-B4a and 0 of the 37 same-name hits in waves 5-7,
  so the live wave files still load. On v2 every rule except L002 is an ERROR. L002 is a WARNING,
  because the file lease already keeps two such tasks from running at once.
- L016 service-unlisted (row H, 2026-11-30): the acceptance command, or a test file that the task
  names (`read_only`, `behaviours[].tests[].file`) and that exists at the base commit, contains a
  variable name that a service EXPORTS in `.jbi/services.json` at the base commit, and the task does
  not list that service. The finding names the variable, the service and the file. With no
  services.json, L016 is quiet. L016 is an ERROR on v1 and on v2. It is the wave 5 case: acceptance
  read A01_MONGO_URI, no task listed `mongo`, and JBI retried the environment failure about 30 times.
  Test: tests/test_dag_lint_services.py.
- L017 test-only-unowned-prod-ref (2026-12-01): a test-only task (`owns` contains only test, spec, or
  e2e paths) references a missing production file in `goal`, `notes`, `acceptance`, `behaviours`, or
  `test_cases` that does not exist at the base commit and is not owned or created by any ancestor task.
  L017 is an ERROR on v2 and a WARNING on v1. It prevents the Wave 5 A03-B6 catch-22 where a test-only
  task could not pass methodology-audit because required production files were omitted from earlier batches.
  Test: tests/test_ownership_gap_guard.py.

### R2 acceptance: dag-lint in JBI's pipeline
Founder (to main, 2026-11-30): "That dag lint should be built into jbi as well, and should be invoked in
its pipeline for when a DAG is to be written." One named test per entry point in
tests/test_dag_lint_pipeline.py; each test fails when its wiring is removed (checked 2026-11-30).
- WHEN the planner model writes a plan with a lint error THE SYSTEM SHALL send the rule ids and paths
  into the existing repair turn (`planner._lint_model_plan`). A plan has no tree yet, so only L002
  applies. The deterministic fallback plan is not linted. Test: `test_planner_sends_a_lint_error_into_the_repair_turn`.
- WHEN `plan.load` receives a DAG with a lint ERROR THE SYSTEM SHALL refuse it with `payload_invalid`,
  naming each rule id and path, and store no plan. A WARNING is logged and the load continues.
  Test: `test_plan_load_refuses_a_dag_with_a_lint_error_and_names_the_rule_and_path`.
- WHEN a `dag_tool` edit command would ADD a lint ERROR THE SYSTEM SHALL refuse the edit and leave the
  file unchanged. An error that the file already held does not block an edit.
  Test: `test_dag_tool_refuses_an_edit_that_adds_a_lint_error_and_leaves_the_file_unchanged`.
- WHEN a stored run resumes THE SYSTEM SHALL lint its unfinished tasks against the base branch tip as it
  is now, and log each finding. A finding does not stop the resumed run, because a refusal could strand
  merged work. Test: `test_resume_lints_the_stored_plan_against_the_current_base_tip`.

## R3. Named unit test descriptors that a verifier picks up deterministically
Founder: "This specification should also include names of unit tests that a verifier can deterministically
and programatically pick up, to verify that all the changes and features or fixes in behaviour that is
specified in the DAG specification are actually implemented and work as intended."
Founder: "a DAG [should] include unit test descriptors, that describe the behavior that we want to have of
the system, and the implementors could write the tests and validate their correctness, ie write the test
body, and implementation and run them to ensure they pass."
- A descriptor carries: behaviour id, exact test file, exact test title with the case id, runner and
  selector, given/when/then, assertion targets, the expected failure on the base commit, named mutants.
- The implementer writes the test body and the implementation, and runs both until they pass.
- Guards against a vacuous or bent test (design section 5.2): the test must FAIL on the base commit for the
  stated reason, PASS on the head, and FAIL under each named mutant. The acceptance command is generated
  from the descriptors.
- Check: a verifier manifest per task maps each behaviour to proven / failing / pending from runner output.

## R4. A template generator instead of copying
Founder: "let us go with idea two as well a template generator instead of copying".
- `python3 -m jbi.dag_tool new-v2` writes a node with every section. Each field a model must write holds
  `{"fill": "<rule>"}`; `python3 -m jbi.dag_tool unfilled` lists them. No wave file is a
  template for the next one.
- Check: a generated task fails lint until every section is filled or marked `none: <reason>`.

## R5. As deterministic and verifiable as possible; detailed behaviour and implementation plans
Founder: "make as much of the DAG specification writing process as deterministic as possible and as
verifiable as we can possibly make it ... detail behaviour specification as well as implementation plans
also in detail should be included in the template".
- Facts that the current tree settles (owns, callers, registries, census pins, acceptance command) come from
  tools, never from a model.

## R6. The correctness limit of writing before the code exists
Founder: "any agent that is tasked with writing [a] DAG is not likely to be able to specify implementation
at very detailed level when the [application] is not built ... How do we consider this issue?"
- Freeze up front only what the SPEC and the current tree settle: architecture, contracts, behaviours,
  test descriptors, owns.
- Write the step plan just in time, after the task's deps merge, against the real tree; a step lint checks
  every file and symbol the steps name (design section 2 and 3).

## R7. Executable by the smallest model, with no large decision left to it
Founder: "the DAG that is given to it is executable by the smallest language model ... we cannot or should
not delegate ... any large scale decisions about architecture or any large spanning decisions ... like
abstractions [to] a small not so intelligent language model. However, smallish implementation changes and
edits can be given to a small model".
- Every cross-file decision is made in a strong-model stage. A small model that meets a mismatch returns
  `SPEC_DEFECT` and stops; JBI does not retry a `SPEC_DEFECT`.

## R8. The shape of the DAG writer
Founder: "Does it also span a hierarchy of agents that would be tasked with different aspects of writing a
DAG, in a structured shape, or just a naive single agent being given a spec and having it write one."
- Recommendation from the research: a staged pipeline of one-output agents with deterministic tools
  between them (design section 3.2). The repo has no A/B evidence yet; run the comparison on wave 8 (Q-4).

## R9. Presentation: an animated outcome deck
Founder: "how the DAG once written would be presented to the user, how they can be shown what is going to
be built as the node progresses through the system." "This should be sorta like a powerpoint presentation,
or a deck that is animated or even a sorta web component that acts like a visual descriptor and visualizer
of what happens when the DAG completes."
- Two modes over one data source: review mode before dispatch, live mode during the run (design section 8).
- A behaviour lights up only when its named tests are proven by the verifier, never on stage progress alone.

## R10. The architecture visualisation inside the deck
Founder: "The animated viz should be showing me the state of the application, visually, using boxes and
lines representing different resources in our deployed architecture, requests, networking things,
endpoints, and shape of outputs, roughly, ie simple things like { user: User, name: String} kinda format,
new abstractions that are created and how they fit into our arch, and the existing abstraction hierarchy,
all those kinda high level changes, made into a sort of video that I can click through to study the
changes being made to the website."
- Boxes: deployed resources (services, pods, stores, queues), endpoints and routes.
- Lines: requests and network paths between resources.
- Data shapes on each endpoint and line, in a short typed form: `{ user: User, name: String }`.
- The existing abstraction hierarchy, with each NEW abstraction drawn where it fits; changed parts are
  marked as added, changed or removed.
- A click-through sequence of steps, played one after the next like a video.
- Data source: the DAG `architecture` and `contracts` sections, joined with a tree index of the existing
  architecture. The deck renders this data; it computes and invents nothing. Gap: the research design
  covers behaviour scenes only, so the DAG must gain an architecture-delta section for this view.

## R11. Notes at every step, sent back to the DAG writer
Founder: "a small notes section where I can watch this sorta animated deck do animation one after the next,
and at any step, I can write out some notes, and proceed. Finally, all notes would go back to the DAG
Writer for fixes and changes as i have asked."
- A notes field on every step. A note is stored with the step id, the DAG digest and the time.
- At the end, the notes go to the DAG writer as one revision request. The writer revises the DAG, lint runs
  again, and the deck is rebuilt under a new digest URL.
- Hosted on the Tailscale address, so the founder can use it from his Mac.

## R12. Show the session's work on screen with the todo list tool
Founder: "Lets also re enable the claude todolist tool, so you can use it effectively, and so I can see
those items on screen."
- Done 2026-11-30: `~/.claude/settings.json` no longer denies TaskCreate, TaskGet, TaskUpdate, TaskList and
  TodoWrite, and `todoFeatureEnabled` is true. A running client loads its tools at start, so each
  session gets the tool at its next start.

## R13. Start JBI from anywhere, interview for the SPEC, write the DAG on the frontier model
Founder (to main, 2026-11-30, voice): "JBI should be able to kick off from anywhere as a CLI or a skill
call or something that would start the [DAG] write process, or an MCP or something. the UX I want is:
user from a coding session or from a shell, can start jbi with flags to create a new DAG of work, and
then is quizzed on the requirement spec. [It] can be a long running conversation where the user in
maximal detail explains how much ever of the app they want to, but at the least they must specify parts
that are absolutely required to be specified. Ie, we must require the user to give key decisions but
small implementation level details, can and should be left to the DAG writer llm, which by the way
should be enforced as a frontier model. Nothing less than the best model available at its max thinking
mode should be used to write a DAG's nodes. ie from the template we enforced. So we go from coding agent
session/CLI to a chat that creates a SPEC document -> That goes into the dag writer, which writes the
dag -> which goes to the executor to build and verify the dag nodes are built".
- Pipeline: entry point -> spec interview -> SPEC.md -> DAG writer (v2 template, R4) -> dag-lint loop
  (R2) -> executor.
- Entry points, all three start the same interview: a `jbi` CLI flag (for example `jbi new-dag`), a
  skill, and an MCP tool, so a coding session or a shell can start it.
- Spec interview: a long conversation with no turn limit. A REQUIRED-DECISIONS checklist blocks the SPEC
  until each key decision has an answer from the user. The model may not answer a key decision for the
  user. Implementation details are left to the DAG writer (see the correction below: the required
  decisions are about behaviour).
- Today JBI's intake chat sets `ready` from the model's own judgement (`jbi/planner.py` CHAT_SYSTEM).
  R13 replaces that: `ready` is true only when the checklist is complete.
- DAG writer model: the best available model at its maximum reasoning effort. JBI refuses to start the
  DAG writer on a lower model. No deterministic fallback plan (today `fallback_plan`, every task owning
  `**`) is allowed for a DAG node; a writer failure is reported, not replaced.
- Open question for the founder: which model is "the best available". `jbi/data/models.json` names
  claude-opus-5-5 as the XL Claude tier. The fleet rules permit Fable 5.2 only where the founder names it
  for the task. Recommended default: a setting `dag_writer_model` that defaults to the XL tier of the
  strongest provider, with the founder able to name Fable for DAG writing.
- Required key decisions (corrected 2026-11-30, see below): BEHAVIOUR only. Each required item is a
  question about what the application does for the user, never about how it is built:
  the users and their roles; the features; each user-visible behaviour (when X happens, the user sees
  Y); the failure and edge cases the user cares about; who may see or change what, as behaviour; the
  outside services the user wants used, and any money spent; the non-goals.
- Correction, 2026-11-30. The first default above listed "data model and stores, auth and tenancy,
  public contracts (routes, events)". Those are implementation choices, and the founder's word below
  gives them to the DAG writer. They are no longer interview questions.

Founder (to main, 2026-11-30, verbatim): "the user must not be forced to create or write the SPEC's
implementation detail, they can and should be shown suggested solutions to how their behavior or change
or requirement can be implemented. The focus of this is to extract from the user, the behavior they want
of the applications, the features they want etc. The implementation, security, and things like that
should be focused on by the frontier model dag writer".
- WHEN the interview needs an implementation choice to make a behaviour concrete THE SYSTEM SHALL show
  the user one or more suggested solutions, mark them as suggestions, and accept a reply that only
  describes behaviour.
- THE SYSTEM SHALL NOT block the SPEC on an implementation, security or architecture answer. The DAG
  writer owns those, and the SPEC records them as "for the DAG writer".
- The SPEC has two parts: the user's behaviour (required, from the interview) and the suggestions the
  user saw with any preference the user gave (optional input to the DAG writer).
- The DAG writer brief comes from main (~/.tangram-dev/evidence/dag-writer-brief-20261130/). The writer
  stage of R13 waits for that brief; the interview stage does not.

## R14. The animated walk-through: written by the DAG writer after the DAG
Founder (2026-11-30): "The page you are linking me to for a DAG, does it include that animation I asked
for? I want it to be an animated walk through of the changes that will be made, when and how and how it all
would piece together, guiding me through the backend. Should be a pausable sequence of animations. Also
this should be written and verified by the frontier model dag writer when it is tasked with writing the DAG,
ie after it does that, not at the same time."
- The walk-through is R9-R11 (outcome deck, architecture boxes and lines, notes back to the writer). The
  brief page of 2026-11-30 is text only; it is not the walk-through.
- WHEN the DAG writer has finished a DAG and the DAG passes lint THE SYSTEM SHALL start a SECOND writer step
  that writes the walk-through script from that DAG. The DAG is never written in the same step.
- The script is an ordered list of scenes: what changes, in what order (task order from deps), and how the
  parts join (resources, requests with data shapes, abstractions in the hierarchy). Each scene names the
  DAG ids it shows.
- The same frontier writer then verifies the script against the DAG; a deterministic check also refuses a
  scene that names an id the DAG does not hold, and a DAG item that no scene shows.
- The player is a pausable sequence of animations: play, pause, step forward and back, with a notes field
  on each scene (R11).
- BUILT 2026-11-30 (`jbi/walkthrough.py`, `jbi/data/walkthrough.html`, `tests/test_walkthrough.py`):
  - `walkthrough.write(completer, node, dag_text)`: the writer's second step. One write turn, the
    deterministic check, one verify turn by the same writer, and one revision turn. A script that still
    fails raises `WalkthroughFailed`. Both prompts carry effort "max".
  - The check (codes W000 to W009) refuses: a schema error, a different node, a stale DAG digest, bad
    scene ids, a first scene that is not "before" or a last scene that is not "after", an unknown id,
    a focus id that is not on screen, an unknown `when`, a DAG item in no scene, and a task scene that
    comes before a task it depends on. A request has no id in the DAG, so it is named `<from>-><to>`.
  - `python3 -m jbi.walkthrough build <dag> <node> <script> <out>` refuses a failing script, then writes
    a self-contained player (anime.js 4.5.0 is vendored, MIT). `serve <out> --bind <tailscale ip>`
    stores each note in `notes.json`, keyed by scene and DAG digest. "Send all notes" writes
    `revision.md`, the one revision request for the writer (`revision <out>` prints it).
  - The player: resources in request order (page, endpoint, service, data) as boxes; requests as lines
    with `in`/`out` data shapes; the abstraction hierarchy beside them, with each new part under its
    existing parent. Added, changed, removed and existing parts have their own colour. Play, pause,
    arrow keys and the timeline of tasks. Writing a note pauses the sequence.

## R15. Lock in every implementation choice at DAG-write time (founder, 2026-12-05)
Founder, verbatim: "all implementation should be locked in at dag writing time and all questions for me
should be flagged at that stage, not at the dag execution stage." Also: "There is no astra, we use opus 5.5."
- Each of these cases was a real execution-time blocker in waves 5 to 7. Each has a dag-lint rule:
  - L019 done-criteria-not-run: a case id in `done_criteria` or `test_cases` (W02-T16) that the acceptance
    command cannot run. W02-B5: the acceptance ran only `tsc` (30 attempts). A03-B8: the Playwright suite
    never ran. The check reads the files that the command names, and the files that a jest or playwright
    config selects, at the base commit.
  - L020 unavailable-reviewer: text asks for Astra, Codex, GPT or Gemini reviews, or asks the task for its own
    review file. The runtime's review stages (Opus 5.5) are the reviews. A03-B8 (26 attempts).
  - L021 phantom-capability: text needs a "fixture provider", "mock server" or similar, and no task creates
    it and no service in `.jbi/services.json` provides it. I02-B6a. The phrase list is closed.
  - L022 open-decision: `TBD`, `TODO`, "decide whether", either/or, "ask the founder", "if approved",
    option A/B, or a question mark. The DAG states the choice, or the writer asks the founder first.
  - L023 secret-without-needs-env: the task reads a real credential and lists no `needs_env`. I02-B6b.
  - L024 ci-gate-edit: the task owns `scripts/ci`, `scripts/lib/ci-*`, `.github/**` or jest projects and does not
    set `ci_machinery: true`. D06-B2a.
  - L025 own-mechanism (warning): the task builds its own lease, outbox, receipt or grant. The plans give
    these to E01 and D02. L02-B4b.
- Severity: L019, L020, L022, L023 and L024 are ERRORS on v2 and WARNINGS on v1, so the live v1 wave files
  still load. L021 and L025 are WARNINGS on both.
- The writer runs `jbi dag-lint --questions`. The command prints each L020, L021, L022 and L023 finding as one
  numbered founder question: the task id, the quoted text, the choice needed, and a recommended default when the
  rule can name one (L020: use the Opus 5.5 review stages). The writer sends the questions to the founder.
- The writer hands the DAG to the executor only with zero ERRORs and zero open questions.
- Exit code of `jbi dag-lint`: 0 when clean, 1 when any finding exists, 2 when the DAG or the base cannot be read.
  With `--questions`: 1 while a question or an ERROR is open.
- Schema v2 task fields `notes`, `needs_env` and `ci_machinery` carry the text and the two declarations.
- Test: tests/test_dag_lint_lockin.py (one positive and one negative arm per rule).

## Decision on the stored format (founder, 2026-11-30: "Yeah implement those recommendations")
- The DAG stays a JSON file checked by `jbi/data/dag.schema.json`.
- TypeScript types are generated from the schema (`jbi/data/dag.d.ts`); a test refuses a stale file.
- Named queries: `python3 -m jbi.dag_tool query <file> <query>` for owners, shared files, trace and deps.

## Fixes in JBI that the research found (no DAG writer can make them)
- An HTTP 429 must pause the account until its reset time, not count as an attempt (93 attempts).
- A `SPEC_DEFECT` status must stop the retries (20 attempts on D07-B5).
- The receipt path must be inside the fence (104 attempts report that it is not).
- `~/.tangram-dev/jbi-preview.json` names a loopback address, which is not a link the founder can open.
