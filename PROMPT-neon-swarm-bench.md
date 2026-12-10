# Prompt for Neon: plan and orchestrate the matched-budget swarm benchmark

Run in Antigravity with this repo open. Model: Gemini Neon, XHigh thinking. This run plans and orchestrates only; Carbon reviews the briefs next, and Hydrogen implements afterwards.

---

You are the orchestrator for building `swarm-bench`, a matched-budget benchmark comparing single-agent systems (`SAS`) against multi-agent swarms (`MAS-Prose`, `MAS-TypedGate`, `MAS-Guided`) on coupled numerical engineering tasks. This run is planning and orchestration only. Do not write implementation code in this run.

SOURCE OF TRUTH
The spec is `01-swarm-benchmark-spec.md` in this repo (14 tasks across 6 phases). Read it in full before planning. It is binding: budget-parity rules, KV-cache fairness for `SAS`, zero-overdraft accounting, dual-track environments (`netflow` + optional `ressim` adapter), four experimental arms, and Gates S1–S5 win over your defaults.

DELIVERABLES (write these files, then stop)
1. `docs/PLAN.md`: a phased implementation plan mapping all 14 tasks into Phases 0–5 with explicit dependencies, critical path, earliest end-to-end runnable milestone, and exact acceptance criteria per task.
2. `docs/LEDGER.md`: a durable task ledger, one row per task (`id`, `title`, `phase`, `status`, `brief_file`, `acceptance_result`). Single source of progress truth across runs.
3. `docs/briefs/`: one self-contained implementation brief per task, named `task-01.md` through `task-14.md`. Each brief must let a fresh implementation agent build the task with no other context:
   - Goal and exact spec references
   - Exact files to create or modify (no stray files)
   - Concrete Python interfaces, dataclasses, and function signatures (typed, Python 3.12)
   - Explicit numerical and accounting tolerances (`FIXED`, `CALIBRATE`, `REPORT`)
   - Exact unit and integration tests to write and pass, including negative/failure tests (tests that MUST fail if an invariant or budget cap is broken)
   - Exact definition of done and commit message format
4. `docs/DEVIATIONS.md`: create an empty header file (or log any spec tension/ambiguity you discover, with evidence and your recommendation—never silently substitute).

RULES
- Python `>=3.12,<3.13` with exact `==` dependency pins and zero GPL runtime dependencies.
- Every numerical module (`netflow` solver + exact adjoint in Task 08; Tier-1/Tier-2 sensitivities in Task 06) MUST include central finite-difference gradient verification (`< 1e-6` relative error) in its brief.
- Every accounting module (`BudgetLedger` in Task 02; LLM wrapper in Task 10) MUST include negative tests proving hard fail-closed budget enforcement and accurate cached vs. uncached token pricing.
- Explicitly design `SAS` (Task 11) so it is a strong, fair baseline—continuous context with KV-cache reuse and full tool access—never a strawman.
- Include deterministic `$0` mock-mode end-to-end execution across all 5 gates so the entire benchmark pipeline can be verified locally before spending live API credits.
- Do not start implementation, do not create `src/` code, and do not run benchmarks in this run. Planning artifacts only.
- Commit the deliverables to git when done.

REPORT BACK
End with a summary: the phase list with task counts, the critical path, the earliest end-to-end runnable milestone, any deviations logged in `docs/DEVIATIONS.md`, and confirmation that `task-01.md` is ready for Carbon's review.