# vLLM compatibility patches

Applied in name order to the pinned vLLM nightly (`image/Dockerfile`), with `patch -p1 --fuzz=0`.
All five come unchanged from `willyb23/NemoChonk-Flash-422B-four-DGX-Spark-vLLM` on Hugging Face
(revision `179060d3`, Apache-2.0), which keeps the numbering; the gaps are its optimisation
patches, which this image does not apply.

| Patch | What it does | Upstream |
|---|---|---|
| 0001 | The model: vLLM pull request 75326 as a diff against the pinned nightly | merged 2026-12-18; drop once the base includes it |
| 0002 | Sparse attention accepts SM12x (one line) | not submitted, as far as we know |
| 0007 | The NVLink-only fused all-reduce is refused on anything but SM100 | not submitted, as far as we know |
| 0012 | Maps other vendors' reasoning-effort names to the model's low / high / max | not submitted, as far as we know |
| 0014 | vLLM pull request 63161: build the streaming parser's drop table once | open upstream |
