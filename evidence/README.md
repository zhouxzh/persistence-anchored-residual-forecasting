# Verification of earlier results

Each directory retains its own comparison table and the expected SHA-256 fingerprints for that table and its full per-series matrix. The verifier reproduces the paired point estimates and checks matrix identities and coverage. It does not regenerate bootstrap intervals, reconstruct raw forecasts or rerun training. The historical source tree is preserved at [f26760a](https://github.com/zhouxzh/persistence-anchored-residual-forecasting/tree/f26760aebf000aeb5b1526a2083eba7e8a9531f4). Do not substitute that checkout for an executed snapshot without checking the release-specific hashes.

| Release | Matrix rows | Paired estimates | Verification input |
| --- | ---: | ---: | --- |
| canonical_v2 | 176000 | 172 | reproducibility/sapr_canonical_v2/sequence_metrics.csv in the historical commit |
| encoder_l_v1.r6 | 25500 | 42 | encoder_l_v1_r6/results/sequence_rmse.csv in the paper evidence archive |
| study3_v2 | 60200 | 20 | study3_v2/metrics/sequence_rmse.csv in the paper evidence archive |

Run these commands at the repository root. For Studies 2 and 3 set EVIDENCE to the directory containing the two release folders from the separate paper archive. Those matrices are not distributed in this branch. Verification accepts LF checkout normalization of the archived CRLF records only when restoring CRLF reproduces the exact original SHA-256.

```bash
mkdir -p runs/verification
git show f26760aebf000aeb5b1526a2083eba7e8a9531f4:reproducibility/sapr_canonical_v2/sequence_metrics.csv > runs/verification/sequence_metrics.csv
python evidence/verify_comparisons.py canonical_v2 runs/verification/sequence_metrics.csv
python evidence/verify_comparisons.py encoder_l_v1_r6 "$EVIDENCE/encoder_l_v1_r6/results/sequence_rmse.csv"
python evidence/verify_comparisons.py study3_v2 "$EVIDENCE/study3_v2/metrics/sequence_rmse.csv"
```

For Study 1 the historical runner matches the configuration lock. Study 3 runner and the three configuration files match the release binding. Study 2 has documented pretest deviations. Its execution snapshot records SHA-256 `65b97e94055ae8217f83e284d8a0a63e975956ef84606ea9805c7bedb539bfbb` for scripts/encoder_l_v1.py and `ab14cf5b46b0fea10899aee005efe31dcccfd02a0be58c2c66a1865cd4f5fc1b` for scripts/run_encoder_l_v1_matrix.py. The historical commit contains different files with hashes `43eada3fcfb189f0235b72406722dd3f0dc2d88ccc964a8f6727b9a531242f27` and `9ff49f076218b5577fc95fbe4436cc75fa9e2641ff62f7002fde850341256cc6`. Retain the original snapshot manifest and release binding with the archive. Exact Study 2 retraining is not certified by this checkout. The binding identifies r6 despite an older analyzer field.

Legacy paths and failure records remain available in their original histories. Do not pool studies, substitute records from other protocols or compare these RMSE estimates as if they measured the new MSE endpoints.
