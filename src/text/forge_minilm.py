"""Encode text with Forge's pinned MiniLM ONNX model and WordPiece tokenizer."""

import json

import numpy as np


class MiniLM:
    def __init__(self, weights, tokenizer):
        import onnxruntime as ort
        from tokenizers import Tokenizer

        # Configure the serialized tokenizer before loading it. The runtime
        # encodes one unpadded example and supplies an all-ones attention mask.
        spec = json.loads(tokenizer)
        spec["padding"] = None
        spec["truncation"] = {
            "direction": "Right", "max_length": 128, "strategy": "LongestFirst", "stride": 0,
        }
        configured = Tokenizer.from_str(json.dumps(spec))
        # Tokenizers 1.x runs inference on a compiled copy. Legacy runtimes
        # expose encode on the configured tokenizer itself.
        self.tokenizer = configured.compile() if hasattr(configured, "compile") else configured
        options = ort.SessionOptions()
        options.intra_op_num_threads = 1
        options.inter_op_num_threads = 1
        self.session = ort.InferenceSession(weights, sess_options=options, providers=["CPUExecutionProvider"])

    def encode(self, text):
        text = text.replace("\r\n", "\n").replace("\r", "\n").strip().strip("\ufeff").strip()
        if not text or "\0" in text or len(text.encode("utf-16-le")) // 2 > 8000:
            raise ValueError("Enter 1–8,000 characters of plain text.")
        tokens = np.asarray([list(self.tokenizer.encode(text).ids)], dtype=np.int64)
        vectors = self.session.run(["last_hidden_state"], {
            "input_ids": tokens, "attention_mask": np.ones_like(tokens), "token_type_ids": np.zeros_like(tokens),
        })[0]
        mean = vectors.mean(axis=1)
        return mean / np.maximum(np.linalg.norm(mean, axis=1, keepdims=True), 1e-12)
