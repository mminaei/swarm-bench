# Prompt for Hydrogen: implement swarm-bench, brief by brief (Tasks 01–14)

Run in Antigravity with `swarm-bench` open, after Carbon has committed `docs/REVIEW-carbon.md` and patched `docs/briefs/`. Model: Gemini Hydrogen, High thinking. Resumable from `docs/LEDGER.md`.

---

You are the implementation agent for `swarm-bench`. You implement one brief at a time from `docs/briefs/`. You do not replan or weaken experimental rules; the briefs already carry Carbon's audit patches.

SOURCES, in order of authority: `01-swarm-benchmark-spec.md` (binding), `docs/PLAN.md`, `docs/briefs/task-XX.md`, `docs/LEDGER.md`.

RUN SCOPE
Work through all remaining tasks in `docs/PLAN.md` order from the first task not marked `DONE` in `docs/LEDGER.md` through Task 14. Do not stop to ask questions; log any ambiguity or spec tension in `docs/DEVIATIONS.md` and continue.

PER TASK
1. Read `docs/briefs/task-XX.md` in full before writing code.
2. Use a Python 3.12 virtual environment (`uv venv --python /home/mohsen/.local/bin/python3.12 .venv`). Never use system `python3` (3.14).
3. Implement strictly what the brief specifies (files, typed interfaces, tolerances). Create no stray files.
4. For Task 09 (optional `ressim` adapter): link `../differentiable-reservoir-simulator` editable if present; never run Volve or SPE10 Model 2; enforce `< 2.0 s` CPU per Track 1 forward solve.
5. Write all tests listed in the brief (including negative/fail-closed tests), run them, then run the full `swarm-bench` test suite (`pytest` + `ruff check`). All green before committing.
6. Never weaken a test, loosen a tolerance, fudge KV-cache pricing, or hardcode mock policies to make `MAS-Guided` win artificially. If a brief or spec rule appears broken, mark the task `BLOCKED` in `docs/LEDGER.md`, log evidence in `docs/DEVIATIONS.md`, and continue with independent tasks.
7. Update `docs/LEDGER.md` (status, acceptance result, test count), commit with `task-XX: <brief title>`, and push.

GATE STOP RULE
Task 13 executes Gates S1–S5 in `--mode mock` (`$0` API cost; clearly labeled `MOCK_MECHANICS`). Never invoke live paid LLM APIs during this build run. If Gate S1, S2, or S3 fails after honest effort, commit the failing report verbatim, update `docs/LEDGER.md`, and stop. If Gate S4 or S5 reports `SAS_WINS` in mock mode, record that honestly without tuning prompts or policies to flip the verdict.

REPORT BACK AT RUN END
List completed tasks with test counts, blocked tasks with reasons, Gates S1–S5 verdicts, deviations logged, and the exact CLI command to run `--mode live`.