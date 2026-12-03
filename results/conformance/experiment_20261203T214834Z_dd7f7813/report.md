# Log-probability conformance: 20261203T214834Z_dd7f7813

## 1. What was compared

- Model: `HuggingFaceTB/SmolLM2-135M` (revision `93efa2f097d58c2a74874c7e644dbc9b0cee75a2`), identical weights on every path.
- Environment: Python 3.12.15, torch 2.15.0, transformers 5.24.1, macOS-27.2.1-arm64-arm-64bit.
- 8 sequences, 281 scored tokens (teacher-forced; 16 greedy tokens generated per prompt on the reference path before scoring).
- Reference path `reference`: `device=cpu,dtype=float32,prefill=full`; forward: full (one forward, no KV cache).
- Definitions: `delta = logp_ref - logp_cand`, `ratio = exp(logp_cand - logp_ref)`, KL(P_ref || P_cand), float64 log-softmax of float32 logits.
- Scope: numerical execution mismatch only. Both paths use the same weights and the same tokens, so nothing here measures stale-policy or asynchronous-rollout mismatch.

## 2. Validity (run-to-run determinism, 2 executions per path)

| Path | Bitwise identical | Max abs diff |
| --- | --- | --- |
| `reference` | True | 0.000e+00 |
| `decode` | True | 0.000e+00 |
| `chunk8` | True | 0.000e+00 |
| `emu_bf16_fp32acc` | True | 0.000e+00 |
| `emu_bf16_bf16acc_chunk16` | True | 0.000e+00 |
| `bf16` | True | 0.000e+00 |
| `bf16_decode` | True | 0.000e+00 |
| `fp16` | True | 0.000e+00 |
| `mps_bf16` | True | 0.000e+00 |
| `mps` | True | 0.000e+00 |
| `mps_decode` | True | 0.000e+00 |

Comparisons whose paths are not deterministic are listed with `valid = False` and are not interpreted.

## 3. Token-level conformance

| Candidate | Path | Valid | Mean delta | Mean abs delta | Max abs delta | Ratio range | Frac abs(ratio-1) > 0.001 | Frac abs(ratio-1) > 0.01 | Frac abs(ratio-1) > 0.2 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `decode` | `device=cpu,dtype=float32,prefill=1` | True | -8.320e-08 | 5.461e-06 | 8.656e-05 | 0.999913 to 1.000077 | 0.0000 | 0.0000 | 0.0000 |
| `chunk8` | `device=cpu,dtype=float32,prefill=8` | True | 1.640e-07 | 3.188e-06 | 2.627e-05 | 0.999974 to 1.000016 | 0.0000 | 0.0000 | 0.0000 |
| `bf16` | `device=cpu,dtype=bfloat16,prefill=full` | True | 1.038e-02 | 3.858e-02 | 1.646e+00 | 0.192752 to 1.435007 | 0.8648 | 0.6121 | 0.0249 |
| `bf16_decode` | `device=cpu,dtype=bfloat16,prefill=1` | True | 1.142e-02 | 3.679e-02 | 1.646e+00 | 0.192752 to 1.435007 | 0.8754 | 0.5872 | 0.0214 |
| `fp16` | `device=cpu,dtype=float16,prefill=full` | True | -2.534e-04 | 3.836e-03 | 6.879e-02 | 0.937950 to 1.071206 | 0.6228 | 0.0641 | 0.0000 |
| `mps` | `device=mps,dtype=float32,prefill=full` | True | 5.069e-07 | 3.745e-06 | 2.915e-05 | 0.999971 to 1.000024 | 0.0000 | 0.0000 | 0.0000 |
| `mps_decode` | `device=mps,dtype=float32,prefill=1` | True | 2.447e-08 | 5.498e-06 | 7.938e-05 | 0.999921 to 1.000061 | 0.0000 | 0.0000 | 0.0000 |
| `mps_bf16` | `device=mps,dtype=bfloat16,prefill=full` | True | 1.061e-02 | 3.622e-02 | 1.646e+00 | 0.192805 to 1.271146 | 0.8577 | 0.5658 | 0.0214 |
| `emu_bf16_fp32acc` | `device=cpu,dtype=float32,prefill=full,emulate=bf16_fp32acc_seq_rne` | True | -9.170e-04 | 6.844e-03 | 1.004e-01 | 0.921280 to 1.105635 | 0.6797 | 0.1957 | 0.0000 |
| `emu_bf16_bf16acc_chunk16` | `device=cpu,dtype=float32,prefill=full,emulate=bf16_bf16acc_chunk16_rne` | True | 2.111e-02 | 6.051e-02 | 1.433e+00 | 0.238494 to 1.796063 | 0.9039 | 0.6762 | 0.0534 |

## 4. Sequence-level and distribution metrics

| Candidate | Max abs seq delta | Seq ratio range | Bitwise-equal sequences | Mean KL | Max KL | Greedy flips | Logit rel L2 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `decode` | 8.154e-05 | 0.999918 to 1.000067 | 0/8 | 8.042e-11 | 4.302e-09 | 0/281 | 3.560e-06 |
| `chunk8` | 3.946e-05 | 0.999961 to 1.000034 | 0/8 | 1.920e-11 | 2.245e-10 | 0/281 | 1.591e-06 |
| `bf16` | 1.581e+00 | 0.205764 to 1.410734 | 0/8 | 7.215e-03 | 5.113e-01 | 6/281 | 4.160e-02 |
| `bf16_decode` | 1.638e+00 | 0.194421 to 1.273533 | 0/8 | 7.200e-03 | 5.113e-01 | 11/281 | 4.128e-02 |
| `fp16` | 9.199e-02 | 0.919309 to 1.096354 | 0/8 | 4.797e-05 | 1.936e-03 | 1/281 | 3.730e-03 |
| `mps` | 7.071e-05 | 0.999929 to 1.000025 | 0/8 | 2.322e-11 | 3.739e-10 | 0/281 | 1.661e-06 |
| `mps_decode` | 7.968e-05 | 0.999920 to 1.000065 | 0/8 | 6.942e-11 | 2.619e-09 | 0/281 | 3.066e-06 |
| `mps_bf16` | 1.882e+00 | 0.152286 to 1.283490 | 0/8 | 7.400e-03 | 5.116e-01 | 7/281 | 4.161e-02 |
| `emu_bf16_fp32acc` | 1.246e-01 | 0.926206 to 1.132731 | 0/8 | 1.350e-04 | 6.872e-03 | 0/281 | 8.328e-03 |
| `emu_bf16_bf16acc_chunk16` | 1.750e+00 | 0.173689 to 0.875995 | 0/8 | 1.014e-02 | 6.567e-01 | 10/281 | 6.309e-02 |

## 5. Measured wall-clock time (this machine; not hardware cost)

| Path | Device | Seconds (one pass over all sequences) |
| --- | --- | --- |
| `reference` | cpu | 0.374 |
| `decode` | cpu | 6.868 |
| `chunk8` | cpu | 1.696 |
| `emu_bf16_fp32acc` | cpu | 20.024 |
| `emu_bf16_bf16acc_chunk16` | cpu | 72.497 |
| `bf16` | cpu | 1.342 |
| `bf16_decode` | cpu | 4.249 |
| `fp16` | cpu | 0.590 |
| `mps_bf16` | mps | 0.838 |
| `mps` | mps | 0.342 |
| `mps_decode` | mps | 6.082 |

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
systolic-drift reproduce experiment_20261203T214834Z_dd7f7813 --diff  # run from the output root, or pass the full path
```
