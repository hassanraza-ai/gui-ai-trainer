# 1 · Reliability

## Starting evidence

The [previous main workflow](https://github.com/hassanraza-ai/gui-ai-trainer/actions/runs/50611272743) failed the frozen MiniLM Compute Bridge job during tokenizer initialization. The deploy job was skipped. Reproduce the failing API path from logs and repair the exported Python pipeline while preserving attention masks, truncation and padding. Retain the full bridge acceptance test and the held-out split boundary.

## Invariants

- Existing archives, run history, fork, pause and resume remain readable. Keep the app version separate from the project schema.
- Reuse existing training validation, including mobile limits. Preserve the user’s architecture and checkpoints when applying a profile.
- Imports and measurements need explicit user actions, bounded work, understandable errors and no project mutation on failure. Do not execute foreign checkpoints or follow arbitrary references found in files.
- Preserve default WebGL with CPU fallback and the current offline worker. No new runtime dependency is required at startup.

Exit with the bridge fix committed, existing test assertions intact, and the integration suite scheduled on main. Check tokenizer behavior again in final CI. If a group regresses, restore only its files in a new commit, preserving subsequent independent work.
