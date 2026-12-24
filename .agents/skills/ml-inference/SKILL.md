---
name: ml-inference
description: Implement, review, and troubleshoot ML inference changes when moving a model between runtimes, changing preprocessing or postprocessing, introducing batching, or optimizing serving performance. Apply to local models and inference APIs, including NER, OCR, and speech transcription.
---

# ML inference

Choose checks that exercise the changed path. Use the project's normal inference entry point and representative inputs. For a review, work from the available evidence and distinguish observed differences from hypotheses.

## Establish the inference contract

- Identify the reference and candidate model, revision, preprocessing assets, and settings that can affect the comparison. For a runtime migration, keep inputs and decoding settings comparable. For an intentional model change, use the target quality metric and labeled examples where available.
- Follow a sample from input to final output. At the changed boundary, identify input representation, output shape, dtype, axis meanings, and how outputs map back to inputs. For token models, check special tokens, masks, truncation, padding, and offset conventions where relevant.
- Determine whether outputs are logits, probabilities, embeddings, IDs, or decoded predictions from the model or endpoint contract. If the contract is ambiguous, inspect the reference or compare intermediate values on a known input. Apply transformations such as softmax only where the contract calls for them.

## Check the reference and batching

- Compare reference and candidate on a small reproducible sample, including a typical input and an edge case relevant to the change. Compare user-visible outputs first. For NER, inspect labels, spans, text, and scores. For OCR or STT, use the text, fields, timestamps, or other outputs the application consumes.
- Use exact comparisons for contractually stable discrete outputs. Choose numeric tolerances from the project's acceptance criteria or reference variability and precision. If a threshold is missing, report the observed differences and identify what acceptance decision remains open.
- For batching changes, run the same identified items individually and together, mixing short and long inputs and reordering them when order matters. Check one result per input and correct association even when the runtime sorts inputs or completes them out of order. Compare valid positions with padding excluded as specified by the contract.
- Make the comparison repeatable: fix seeds and decoding settings, enable deterministic modes where the runtime offers them, and record model revision, tokenizer, export settings, runtime and driver versions, and device with the result.
- When results differ, identify the first divergent stage you can verify, such as tokenization, raw model output, or aggregation. Record one reproducing input and the observed difference. State what remains unverified if the reference or intermediate output is unavailable.

## Evaluate performance when requested

- Benchmark a representative workload with the model revision, device, precision, input lengths, batch size or concurrency, and warm-up conditions recorded. Compare throughput with an explicit unit and latency at a stated percentile or sample size. Report quality or parity alongside timing.
- For quantization or reduced precision, compare quality per class or slice (rare labels, long inputs) as well as on average, since losses concentrate where examples sit near decision boundaries.
- Summarize the checks actually run, the workload they cover, and any open differences. Keep a proposed cause separate from a measured result.

See [worked examples](references/worked-examples.md) for an ONNX migration that loses entities in long texts, right padding in batched generation, and quantization that keeps the average but not a rare class.
