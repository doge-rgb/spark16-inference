# Overlapping the shared expert and the front gather

The shared expert needs the first 768 columns of the local GEMM. The router
and the dense expert input need the projection gather. The
[optional schedule](../experiments/front_pipeline.py) posts one gather and
defers the completion check until after the local SiTU activation and down
projection. Both fences and all consumers run on the same CUDA stream.
The original reduction still runs after the experts. Verify the absence of
another collective between post and finish. Keep the ticket valid through
exceptions. Never read the remote branch early.

## Test with a CPU responder

Use the [fixed runtime](manifest.json) on one SM121 GPU, synthetic BF16
weights, eight verification positions and 92 calls to four recycled blocks.
This uses the K3 front and shared expert, a deterministic stand-in for routed
experts and the up projection, and an identity reduction. Route payloads
remain FP32 on the wire. A thread checks each staged send against that
layer's reference and acknowledges it through the real sequence fields.
The local response either copies seven synthetic peer slices or leaves
pre-zeroed peer slots unchanged. The second case measures the minimum
response path of this fixture, including local validation. Neither case
uses a NIC. No transport latency was added by sleeping.

Seeds 2703 and 1733 in opposite order of conditions, local positions 0
and 7, with a residual only at position 7. Twelve rotated forward/reverse
triplets per position and seed. Each timed observation averages four graph
replays. P50 and nearest-rank p95 are in ms per 92 calls. A paired saving
is the median of the per-input differences.

|Responder|Change|Before p50|After p50|After p95|Saving|Wins|
|---|---|---:|---:|---:|---:|---:|
|Seven local copies|Delay completion until after shared branch|12.374|12.029|12.281|0.348|47/48|
|Seven local copies|Split the fence, wait immediately|12.342|12.374|12.662|−0.001|24/48|
|Zero-filled peers|Delay completion until after shared branch|12.011|11.874|12.137|0.141|40/48|
|Zero-filled peers|Split the fence, wait immediately|11.989|12.011|12.271|−0.064|20/48|

Across all controls, including warmups, 134,688 sends passed the sequence
and payload checks. All 1,962,541,056 compared scalar values matched.
An initial test stopped on missing mock attributes before any comparison.
The corrected fixture specifies the single-stream path explicitly.

The public unit test checks call order and ticket release under an exception.
A timing reproduction also requires an ordered post/finish adapter, a
network-free host responder and the pinned K3 runtime. Keep the normal
serving path. Require distributed correctness, HCA counters and matched
end-to-end client tests before drawing conclusions about the fabric.
