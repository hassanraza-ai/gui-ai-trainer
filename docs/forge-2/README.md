# Forge 2.0 · Local training and model compatibility

A user should be able to open an existing project, see whether it will fit their device, train a small model without a GPU, understand errors and take a tested model to another runtime. Start from [the original product plan](../../PLAN.md) and retain its data ownership and accessibility requirements.

## Delivery sequence

1. [Reliability and regression coverage](01-reliability.md) restores the broken MiniLM bridge test and protects existing projects.
2. [Device profiles and training](02-devices.md) adds a low-resource path, a repeatable local benchmark, memory estimates and live measurements.
3. [Architecture and evaluation](03-design.md) explains layer costs and measures prediction changes on perturbed inputs.
4. [Compatibility and interchange](04-formats.md) inspects local model files and provides a tested interchange path for compatible trained networks.
5. [Integration and release](05-release.md) combines the modules, tests the main journeys and documents results and remaining device checks.

Each stage lands as a reviewable group of commits. Keep main fast-forward only. Preserve the .forja 1.0 project schema, extension and team boundaries, licensing, local data and existing training defaults. No paid job, model upload or account required to use the new tools. Prefer existing components and lazy loading. CPU training and offline use remain supported.

## Scope across releases

The 2.0 milestone from the product roadmap establishes the architecture, compatibility, hardware profiling and reliability foundation. A format entry must identify whether Forge can read metadata, run inference, continue training, or export it. Each capability needs separate evidence.

| Subsequent milestone | Work that depends on 2.0 |
| --- | --- |
| 2.1 data | Streaming Arrow, spreadsheets, document extraction, video frame annotation and review queues |
| 2.2 visual editor | Editable branching graph, reusable subgraphs and code generation |
| 2.3 measurements | Per-layer timing, longer device traces and multi-model comparisons |
| 2.4 conversion | More bidirectional importers, quantization and device export checks |
| 2.5 native compute | Optional local GPU service, OS counters and local job recovery |
| 2.6 language | Additional native Studio checkpoints, PEFT, QLoRA and instruction evaluation |
| 2.7 multimodal | Composable encoders, generation and shared embeddings |
| 2.8 deployment | Remote job orchestration, costs, deployment targets and distributed runs |
| 2.9 ecosystem | Curated extensions, reproducible community models and team reviews |
| 3.0 hardening | Cross-device compatibility, upgrades, scale tests and long-term support |

The dependencies above keep heavier capabilities out of the default browser bundle. See [release evidence](verification.md).
