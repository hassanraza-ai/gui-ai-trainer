# 5 · Release gates

1. Integrate keyboard-accessible controls with the existing appearance modes, mobile layout and command system. Keep large parsers and inference engines behind user actions.
2. Update app and package versions, preserve schema 1.0.0, and publish a task-based guide with known limitations and reproducible commands.
3. Run unit tests and browser workflows for profile selection, live training, architecture costs, model inspection, robustness and export verification. Check small screens and the original offline, checkpoint, mobile, CLI, extension, team and export workflows.
4. Run the repository’s verification workflow without disabling checks. Inspect any failing logs, fix regressions and verify the deployed main revision. Record skipped or external checks separately.
5. Compare committed contents with the release copies. For rollback, use a new commit restoring the affected files and regenerate the offline shell. Never delete user data to recover from an upgrade.

Manual follow-up covers a physical low-memory phone, an integrated GPU laptop, a discrete GPU and a browser with GPU access disabled. Compare cold load, training duration, peak device memory and offline reload using fixed inputs. Avoid claims about physical devices until measured.
