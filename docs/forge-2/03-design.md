# 3 · Architecture and evaluation

## Design

Extend the existing model inspector with per-layer shapes, parameter counts, operation estimates and activation costs. Include the generated output head in totals. Respect disabled nodes and malformed shapes. Provide practical suggestions for memory pressure and large activation layers. Preserve the visual editor, undo history and existing graph errors.

## Evaluate

Provide a reproducible robustness check for fitted tabular models. Use the same checkpoint and split for the reference and challenge. Vary numeric features by a user-selected amount. Preserve labels and categories. Reuse fitted preprocessing, skip unsupported models with an explanation, and report sample count, settings, task-appropriate quality and change. No writing to training examples, no automatic test-set tuning. Keep the CPU evaluation bounded on small devices.

Exit with calculation tests, deterministic perturbations, data immutability and a browser journey from a built-in template. Avoid extrapolating from synthetic examples to real-world quality.
