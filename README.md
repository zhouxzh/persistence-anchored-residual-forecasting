# Persistence-Anchored Residual Forecasting under Change Mechanisms

When does a learned correction improve on the last observation? This repository compares what a forecaster can infer about a change with the cost of forecasting that change. The target is the future residual from the last observed level. Persistence predicts a zero residual. Mamba is one of four learning models.

The current branch implements a **new simulation protocol**. [Frozen study summaries and reproduction instructions](evidence/README.md) refer to three earlier studies. Their release IDs, populations and analyses remain separate. No output from the new protocol is claimed as a completed paper result.

## Reproduce the new study

Use Linux with an NVIDIA GPU and a CUDA-compatible build of PyTorch and mamba-ssm. The tested environment uses Python 3.13.14, PyTorch 2.13.0+cu130, driver 595.80 and an RTX 5090 D. See [dependency versions](requirements.txt). Select compatible binary builds for the device, then use the Python environment named sci-agent. Model imports and gradient checks must pass before launching. There is no silent CPU or encoder fallback.

```bash
conda activate sci-agent
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m unittest discover -s tests -v
python -m forecasting.run_experiment runs/smoke --smoke
```

The small run tests software only. It uses disjoint seeds and a different configuration. Inspect `runs/smoke/progress.json` and `runs/smoke/report/`. Never use these outputs for inference.

The formal run requires a clean checkout at the verified origin/main commit. Use one GPU. The server launcher additionally needs Bash, Conda, tmux and GNU timeout.

```bash
./start_experiment.sh
cat runs/confirmation_v2/progress.json
tail -n 15 runs/confirmation_v2/worker.log
tmux ls
```

For a graceful stop, send SIGTERM to the Python PID in progress.json **after verifying its command and start time**. Relaunch the same script after the session exits. It resumes the same locked directory. Completed fits are verified and skipped. Primary and full-panel neural checkpoints are stored every four epochs and removed after the fit's metrics are durable. The seven-day deadline survives restarts. A detached terminal survives SSH disconnection. After a server reboot the launcher must be invoked again. A new independent replication needs a new output directory, e.g. `python -m forecasting.run_experiment runs/replication` under the same environment.

The separate sensitivity panel resumes at completed fits. For a throughput comparison in a fresh ignored directory, run `python -m forecasting.benchmark_training runs/benchmark` under the same single-threaded BLAS settings as the launcher. This compares fixed training tasks after warm-up. The timing excludes the production checkpoint and reference pipeline. Mamba predictions can vary at fixed seeds. See the paired original-optimizer controls in the protocol.

## Locate the calculations

| Scientific question | Entry point | Output under the run directory |
| --- | --- | --- |
| How does a change enter the series? | [Generator](forecasting/change_mechanisms.py) | Seed and generator hash in lock.json |
| What is learned from levels or first differences? | [Gaussian likelihoods and posterior means](forecasting/mixture_bayes_risk.py) | bayes/bayesian_risk_reversal.csv |
| How do unknown parameters change risk? | [Risk experiments](forecasting/risk_experiments.py) | bayes/change_parameter_uncertainty.csv |
| Can a fixed pair of designs realize prescribed signs? | [Discrete prior integration](forecasting/risk_experiments.py) | support/multiple_risk_reversals.csv |
| How does estimation change the ranking? | [Models](forecasting/residual_models.py) and [paired evaluation](forecasting/learning_experiments.py) | report/conditional_risk_estimates.csv |
| How stable is B3 across training and background changes? | [Paired sensitivity](forecasting/training_sensitivity.py) | report/exploratory_sensitivity.csv |
| Which directional hypotheses have support? | [Block inference](forecasting/inference.py) | report/joint_direction_test.json and model_reversal_tests.csv |

See [statistical design](PROTOCOL.md) and [machine-readable settings](experiment.json). The orchestrator records each input fingerprint, the hardware, the planning calculation, fit-level validation losses, paired per-parent losses and failure records. Result files are server-side artifacts. Verify manifests before citing an effect. A missing report, partial coverage, failed validation or smoke-only flag precludes confirmatory use.

## License

See [LICENSE](LICENSE) and [third-party notices](THIRD_PARTY_NOTICES.md). Historical names remain in frozen references to preserve provenance.
