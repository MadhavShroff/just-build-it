## 3. Constructing and Editing DAGs with `jbi.dag_tool`

Every mutating command validates the edited DAG before writing to disk and refuses to write an invalid DAG.

```bash
# 1. Create a new DAG file with an initial task
python3 -m jbi.dag_tool new /tmp/feature-dag.json \
  --project tangram-v1 --repo /home/madhavshroff/tangram-workspace \
  --mode existing --waves auto \
  --id D01 --title "Native table contracts" --acceptance "npx tsc --noEmit"

# 2. Add a task with owned paths and dependencies
python3 -m jbi.dag_tool add-task /tmp/feature-dag.json \
  --id D03 --title "Shared Artifact core" \
  --deps D01 --owns "tangram-backend/nest-backend/src/platform-direct/artifacts/**" \
  --acceptance "node tangram-backend/nest-backend/scripts/verify-launch-artifact-core.mjs"

# 3. Add a dependency edge between existing tasks
python3 -m jbi.dag_tool add-dep /tmp/feature-dag.json --task D03 --dep D01

# 4. Add ordered batch subtasks to a node
python3 -m jbi.dag_tool add-subtask /tmp/feature-dag.json \
  --node D03 --id D03-B1 --batch B1 \
  --title "D01 imports and pure record validation" \
  --owns "tangram-backend/nest-backend/src/platform-direct/artifacts/storage/**"

python3 -m jbi.dag_tool add-subtask /tmp/feature-dag.json \
  --node D03 --id D03-B2 --batch B2 \
  --title "Atomic source publication and Library pointer" \
  --deps D03-B1 \
  --owns "tangram-backend/nest-backend/src/platform-direct/artifacts/artifact-core.service.ts"

# 5. List subtasks on a node
python3 -m jbi.dag_tool list-subtasks /tmp/feature-dag.json --node D03

# 6. Assign explicit wave groups (only when waves are not auto-expanded)
python3 -m jbi.dag_tool set-wave /tmp/feature-dag.json --wave 2 --tasks D03

# 7. Remove a task
python3 -m jbi.dag_tool remove-task /tmp/feature-dag.json --id D03 --prune-deps

# 8. Add a final verification task and declare every complete feature in the DAG
python3 -m jbi.dag_tool add-task /tmp/feature-dag.json \
  --id D03-VERIFY --title "Verify Artifact core end-to-end" \
  --deps D01,D03-B2 \
  --owns "tangram-backend/nest-backend/scripts/verify-launch-artifact-core.mjs" \
  --acceptance "node tangram-backend/nest-backend/scripts/verify-launch-artifact-core.mjs"

python3 -m jbi.dag_tool add-feature /tmp/feature-dag.json \
  --id F-D03 --title "Artifact core publication and Library identity" \
  --tasks D01,D03-B1,D03-B2,D03-VERIFY \
  --e2e-acceptance "node tangram-backend/nest-backend/scripts/verify-launch-artifact-core.mjs" \
  --test-surface "POST /api/artifacts"

python3 -m jbi.dag_tool list-features /tmp/feature-dag.json

# 9. Check unfilled fields, validate waves, run dag-lint, and inspect critical path
python3 -m jbi.dag_tool unfilled /tmp/feature-dag.json
python3 -m jbi.dag_tool validate /tmp/feature-dag.json
python3 -m jbi.dag_lint /tmp/feature-dag.json
python3 -m jbi.dag_tool show /tmp/feature-dag.json
```

---

## 4. Standing Rule: Compiling Execution DAGs from Planning Docs

1. **Complete-Feature and Stable-End-State Rules (Founder 2026-12-11)**:
   - Every DAG ships complete, end-to-end testable features and leaves the application in a stable, testable state.
   - Do not split a feature across separate DAGs.
   - Do not ship a backend without the UI or API surface, or a UI without the backend.
   - Do not leave dead or unreachable code that waits for a later DAG.
   - If a feature does not fit in the current DAG, move the complete feature to the next DAG.
   - Do not make a task depend on an unmerged task in another unfinished DAG.
   - List only merged upstream IDs in `completed_deps`.
   - Declare the top-level `features` list in every DAG with `id`, `title`, `tasks`, `e2e_acceptance`, and `test_surface`.
   - Add a final verification task that proves the application is stable and every declared feature works end-to-end.


