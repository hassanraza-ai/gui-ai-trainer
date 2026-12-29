# 2 · Device-aware training

Build reusable, testable functions for resource estimates, conservative recommendations and optional device signals. Reuse the training model inspection logic. Distinguish estimates from measured allocations. Unknown hardware capabilities should remain unknown.

## Workflows

- Train offers Ultra Lite and Lite. Both choose CPU, limit batch size and epochs, and preserve seed, architecture and user data. Existing presets stay available. Provide a way back through undo or saved settings.
- Show logical processor count, approximate RAM when exposed, GPU API availability and storage headroom when available. A recommendation must never silently enlarge a project. Preserve existing mobile limits and explain when to use Compute Bridge.
- Let the user benchmark a bounded workload on demand away from the UI thread. Record actual elapsed time, workload, execution path and a repeatable score. Avoid estimating GPU speed from its presence.
- Show actual training backend, epoch throughput and live worker tensor memory when available. Include a downloadable local report without examples, raw input names, credentials or device identifiers. Stop background activity when leaving the panel.

Tests cover missing APIs, memory pressure, small configurations, profile application, mobile restrictions, and a benchmark that leaves projects and runs untouched. Physical RAM, GPU utilization, temperature and system-wide CPU percentages require native instrumentation and stay outside this browser release.
