# Forge 2.0 verification

## Change history

| Revision | Scope |
| --- | --- |
| [1aed7af](https://github.com/hassanraza-ai/gui-ai-trainer/commit/1aed7afd547e96cfba2a8c48c73be6486cfc1cdd) | Plan published before code |
| [6bfb8cd](https://github.com/hassanraza-ai/gui-ai-trainer/commit/6bfb8cd1efb3e025666b1978a552c0dc25a0e589) and [34235dc](https://github.com/hassanraza-ai/gui-ai-trainer/commit/34235dc6319a844a6af6fb385c22ac0260998433) | MiniLM preprocessing and compiled tokenizer support |
| [f488ac0](https://github.com/hassanraza-ai/gui-ai-trainer/commit/f488ac00c096d7f23daf8ac81651a048f8054aae) | Resource controls, worker measurements and benchmark |
| [1ef8bca](https://github.com/hassanraza-ai/gui-ai-trainer/commit/1ef8bca024015e082e8e957947f1433ba50ea7a3) | Architecture and validation tools |
| [6ccca09](https://github.com/hassanraza-ai/gui-ai-trainer/commit/6ccca097979e28b4829e641986205ede24775931) | Compatibility inspection and ONNX comparison |

## Checks

The development environment ran the standalone calculations through Node 24 type stripping. Checks passed for deterministic benchmark output, recommendations with missing hardware signals, both training profiles, dense and disabled layer costs, noise range and source immutability, metadata size guards, malformed tensor ranges and output mismatches. Python interface fixtures exercised both tokenizer APIs. Use the [main workflow](https://github.com/hassanraza-ai/gui-ai-trainer/actions/workflows/pages.yml) for the actual dependencies, browser, exported models, MiniLM and deployment status.

From a clean checkout with Node 24, run the following commands.

```sh
npm ci
npm run build
npm test
npm run test:cli
npm run test:teams
npx playwright install chromium
npm run test:e2e -- tests/forge2.spec.ts
npm run test:e2e
```

The focused browser tests select a synthetic tabular template, exercise CPU training and real worker messages, compare validation scores, check the ONNX export and inspect a local manifest on a narrow viewport. The full workflow adds the Compute Bridge acceptance run and mobile format checks. See [release gates](05-release.md) for physical-device checks. A simulated viewport cannot establish actual phone memory headroom or GPU throughput.

## Compatibility boundaries

- Project schema remains 1.0.0. The editor version is 2.0.0.
- The inspector reads up to 8 MiB of ONNX or 2 MiB of JSON or tensor index. Safetensors payloads stay on disk. A header or filename hint is only a first check.
- ONNX comparison runs on fitted tabular networks with up to 8,192 inputs and 16 MiB of checkpoint weights. It excludes custom preprocessing and actual user data.
- Existing mobile limits remain 5,000 rows, 100,000 parameters and batch 16 for supported tabular MLPs. Changing the CPU profile cannot shrink a large encoder. Use Compute Bridge for larger training runs.
- Training and model inspections are local. The new benchmark posts no device details to a service. Physical GPU testing, subscriptions, paid jobs and production SSO remain separate from browser verification.
