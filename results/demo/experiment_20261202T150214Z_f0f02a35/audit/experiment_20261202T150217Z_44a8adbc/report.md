# Log-probability conformance: 20261202T150217Z_44a8adbc

## 1. What was compared

- Model: `systolic-drift-demo/random-llama` (revision `None`), identical weights on every path.
- Environment: Python 3.12.15, torch 2.15.0, transformers 5.24.1, macOS-27.2.1-arm64-arm-64bit.
- 8 sequences, 312 scored tokens (teacher-forced; 8 greedy tokens generated per prompt on the reference path before scoring).
- Reference path `reference`: `device=cpu,dtype=float32,prefill=full`; forward: full (one forward, no KV cache).
- Definitions: `delta = logp_ref - logp_cand`, `ratio = exp(logp_cand - logp_ref)`, KL(P_ref || P_cand), float64 log-softmax of float32 logits.
- Scope: numerical execution mismatch only. Both paths use the same weights and the same tokens, so nothing here measures stale-policy or asynchronous-rollout mismatch.

## 2. Validity (run-to-run determinism, 2 executions per path)

| Path | Bitwise identical | Max abs diff |
| --- | --- | --- |
| `reference` | True | 0.000e+00 |
| `decode` | True | 0.000e+00 |
| `bf16` | True | 0.000e+00 |
| `bf16_decode` | True | 0.000e+00 |

Comparisons whose paths are not deterministic are listed with `valid = False` and are not interpreted.

## 3. Token-level conformance

| Candidate | Path | Valid | Mean delta | Mean abs delta | Max abs delta | Ratio range | Frac abs(ratio-1) > 0.001 | Frac abs(ratio-1) > 0.01 | Frac abs(ratio-1) > 0.2 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `decode` | `device=cpu,dtype=float32,prefill=1` | True | -1.640e-07 | 1.110e-06 | 6.440e-06 | 0.999996 to 1.000006 | 0.0000 | 0.0000 | 0.0000 |
| `bf16` | `device=cpu,dtype=bfloat16,prefill=full` | True | 5.881e-04 | 1.647e-02 | 8.981e-02 | 0.914106 to 1.082704 | 0.9583 | 0.6154 | 0.0000 |
| `bf16_decode` | `device=cpu,dtype=bfloat16,prefill=1` | True | 4.086e-04 | 1.722e-02 | 9.118e-02 | 0.922595 to 1.095471 | 0.9776 | 0.6154 | 0.0000 |

## 4. Sequence-level and distribution metrics

| Candidate | Max abs seq delta | Seq ratio range | Bitwise-equal sequences | Mean KL | Max KL | Greedy flips | Logit rel L2 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `decode` | 1.391e-05 | 0.999995 to 1.000014 | 0/8 | 9.883e-13 | 4.760e-12 | 0/312 | 1.214e-06 |
| `bf16` | 2.647e-01 | 0.767423 to 1.200596 | 0/8 | 2.209e-04 | 6.941e-04 | 8/312 | 1.839e-02 |
| `bf16_decode` | 2.788e-01 | 0.855066 to 1.321486 | 0/8 | 2.229e-04 | 9.090e-04 | 9/312 | 1.841e-02 |

## 5. Measured wall-clock time (this machine; not hardware cost)

| Path | Device | Seconds (one pass over all sequences) |
| --- | --- | --- |
| `reference` | cpu | 0.009 |
| `decode` | cpu | 0.225 |
| `bf16` | cpu | 0.024 |
| `bf16_decode` | cpu | 0.446 |

Emulated paths run the NumPy emulator on the host; their time is emulator time, not the speed of the emulated arithmetic.

## 6. Figures

![delta_vs_logp.png](figures/delta_vs_logp.png)
![ratio_deviation.png](figures/ratio_deviation.png)

## Limitations

- Teacher-forced scoring of fixed sequences on one model; batch size 1, no padding.
- A greedy continuation is not a sampled RL rollout; sampled tokens with lower probability can be more sensitive.
- Emulated paths replace decoder projections only (attention products, norms, embeddings and LM head run in the backend) and are software emulation.
- Results describe this backend, software stack and workload, not hardware in general.

## Reproduce

```bash
systolic-drift reproduce experiment_20261202T150217Z_44a8adbc --diff  # run from the output root, or pass the full path
```
