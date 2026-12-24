# Worked examples

The numbers are illustrative. Replace them with cases from your own models when you have them.

## NER moved from a PyTorch pipeline to ONNX

The reference is a PyTorch token classifier served through a pipeline that splits long texts into 512-token windows with a 128-token stride and merges subword predictions into entities. The candidate is the same checkpoint exported to ONNX and run through a new wrapper. On three short sentences both produce the same entities.

A comparison on 200 reviewed documents, with entities matched by label and exact span in the original text:

| Slice | Documents | Reference entities | Candidate matches | Difference |
| --- | --- | --- | --- | --- |
| Under 512 tokens | 172 | 1,904 | 1,861 | 43 entities split in two |
| Over 512 tokens | 28 | 1,120 | 498 | 622 missing after token 512 |

Two causes show up at different stages, so check them separately:

- **Windowing.** The new wrapper truncates at 512 tokens instead of windowing. Raw model outputs on the first window match the reference within `1e-4`, so the export is fine; the loss happens before the model runs. Restore windowing and merge overlapping predictions the way the reference does.
- **Aggregation.** The wrapper starts a new entity at every subword labeled `B-`, while the reference merges subwords of one word. "Нижегородская" split into `Нижегород` and `ская` becomes two `LOC` entities. The token-level labels match; the difference starts in aggregation.

Keep one long document and one multi-subword entity in the regression set, and record the export settings (opset, dynamic axes) and runtime versions with the result.

## Right padding in batched generation

A decoder-only summarizer is moved from one request at a time to batches of 8. Each text alone gives the same summary as before. In a batch, short texts come back with repeated phrases or text that continues from padding.

| Run | Same summary as the single run (greedy decoding) |
| --- | --- |
| Batch of 8 texts of similar length | 8 of 8 |
| Batch mixing 50- and 900-token texts | 3 of 8, all the longest |
| Same mixed batch, reversed order | 3 of 8, the same texts |

The longest texts are unaffected because they have no padding. The tokenizer pads on the right, so shorter inputs end in pad tokens and generation continues after them. Padding on the left (`tokenizer.padding_side = "left"`) and passing the attention mask restores 8 of 8 for every mix and order. With greedy decoding, compare decoded text exactly; with sampling, fix the seed or compare a quality metric over a sample instead.

## Quantization that keeps the average

INT8 dynamic quantization of a ticket classifier cuts CPU latency at p95 from 38 ms to 17 ms per request (batch 1, inputs up to 256 tokens, 2,000 requests after 100 warm-up requests). Macro-F1 on the held-out set drops from 0.874 to 0.869, which looks acceptable.

Per class, the picture differs:

| Class | Support | F1 FP32 | F1 INT8 |
| --- | --- | --- | --- |
| Frequent classes (5) | 3,850 | 0.90–0.95 | within 0.004 |
| `fraud_report` | 61 | 0.78 | 0.66 |

The rare class loses most because its examples sit near the decision boundary. Report per-class results next to the average, check whether keeping the classification head in FP32 recovers the class, and state whether the drop is acceptable for that class's cost of error.
