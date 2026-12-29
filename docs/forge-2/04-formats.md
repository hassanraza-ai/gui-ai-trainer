# 4 · Model compatibility

Add a local file inspector to a visible workspace entry point. Report format, file size, evidence, architecture or precision where present, operation support, missing companion files and a practical next step. Use bounded reads, check declared sizes and avoid fetching any URLs embedded in a file. Handle unrecognized files without treating extensions as proof.

| Family | 2.0 target |
| --- | --- |
| ONNX | Inspect model metadata, I/O and operators for bounded models. Retain the current exporter and inference checks. |
| TensorFlow.js and Keras | Identify topology and required weights in JSON. Explain archive restrictions. |
| Safetensors and PEFT | Parse bounded tensor metadata and adapter configuration. Explain the base model requirement. |
| GGUF and TFLite | Identify headers and version or root information, explain supported conversion workflows. |
| PyTorch, Core ML and other containers | Give explicit guidance for recognized filenames. Never deserialize arbitrary pickles. |
| Forge and Your Own AI | Distinguish native project backups and Studio JSON checkpoints. Explain differences in training semantics. |

Add a portable prediction check for a supported trained model using an independent runtime. Verify input and output conventions, compare numeric predictions within a documented tolerance and make failures visible. Keep model and inputs local. Preserve current ONNX, TensorFlow.js, PyTorch, mobile and adapter export routes. Add tests for valid files, malformed headers, oversized declarations, unsupported formats and parity failures.
