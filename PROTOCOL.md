# Conditional risk under change mechanisms

## Target and population

The new protocol is independent of the three original releases. It does not retrospectively change the earlier plan's B3 direction or pool observations with earlier studies. All numerical and learning settings are frozen in experiment.json. An exposure of 12 or 48 is the number of observations already affected by a trend. Both designs receive a history of 384 observations and forecast 24 residuals. Report MSE averaged over the 24 steps in original units.

Use a stationary Gaussian AR(1) background, coefficient 0.55, unit innovation variance. At time j the signed trend adds s A max(j+d,0), with equiprobable signs. For positive exposures the future residual trend is s A h. Common background and sign give identical future residuals across exposures. The levels design observes the raw history. The differences design sees only its 383 increments. Only the scoring procedure may add the anchor externally. Within a block, train, validation, calibration and test streams are disjoint. Evaluation variants reuse parent innovations. Model comparisons use paired evaluation paths.

The full E population is a probability mixture, sampled independently, with trend and seasonal weights 0.4 each. Within each, probability 1/8 denotes no change. Otherwise draw the amplitude and exposure uniformly from the declared sets. Trend amplitudes are 0.001, 0.01, 0.025, 0.05, 0.10 and 0.50. Exposures are 0, 4, 8, 12, 24, 48 and 96. The seasonal component has a period of 48, uniform phase, initial amplitude 2 and a shifted second wave of amplitude 1 or 2 and phase offset plus or minus pi/3. Each of four controls receives weight 0.05. These are a unit Gaussian random walk, the same walk with a symmetric future jump of size 5, a tripling of innovation standard deviation from time -11, and stationary AR. The walk's variance at -383 is 384. The jump is independent and has zero conditional mean.

## Reference risks

Hold the true trend point fixed. Compare five rules under squared loss. The direction is never observed. Restrict the trend prior to the known positive parameters in the first three conditions.

| ID | Program name | Information available |
| --- | --- | --- |
| I1 | known_grid | Trend, amplitude and exposure |
| I2 | unknown_amplitude | Trend and exposure |
| I3 | unknown_exposure | Trend and amplitude |
| I4 | trend_only | Trend only |
| I5 | full_mixture | History alone under E |

For I1 the analytic risk is C + w A² V(K A²), where C is background MSE, K is whitened history energy, w is future residual response energy averaged over steps, and V is binary Gaussian MMSE. Check C, K and w against direct covariance regression. For mixtures, integrate the common level out of the increment likelihood, include the covariance determinant, integrate seasonal phase with 256 periodic nodes and check a fixed subset at 512 nodes. This is a numerical convergence diagnostic. Estimate risk as background risk plus squared distance from the true signed component regression. Store paired Monte Carlo errors. Additional amplitudes beyond the six atoms are conditional evaluations outside the discrete training support.

On the same evaluation points, contrast I2−I1, I3−I1, I4−I2−I3+I1 and I5−I4. These isolate the two missing parameters, their interaction and mechanism ambiguity for these priors. The artificial finite-prior experiment is separate. For each prescribed sign, change the relative weights of the auxiliary points at offsets 0.5 and 3. Integrate the conditional risks at fixed channels K = w = 1 and 4. Vary spacing, weight and word length. The fixed-radius examples keep the maximum anchor fixed. Report the sign margin and quadrature uncertainty. These examples do not establish an exact root count.

## Learning

At each block fit Linear, MLP, Transformer and Mamba with identical available information. Training scales and centers are fixed before evaluation. Linear uses multi-output ridge regression with an intercept. The neural models use validation MSE to select among the configured epochs. Independent fits condition on metadata through their training populations. Reuse a fit only across points with the same information and conditional law. Independent known-grid fits supply the anchor tests. For the separate continuous scan sample log-uniform amplitudes in [0.001,0.5] and exposures from 4, 12 and 48. Supply log amplitude and exposure to a shared model. The shared linear comparator also receives metadata-by-history products and is linear in history at fixed metadata. Compare this surrogate with independent fits on anchors. I5 remains fixed across amplitudes.

D is short-exposure risk minus long-exposure risk. A positive value favors the longer exposure. Anchors and known-grid expected signs are:

| Labels | Short and long design | Amplitudes | Signs |
| --- | --- | --- | --- |
| B1–B3 | levels 12 vs differences 48 | 0.01, 0.05, 0.50 | − + − |
| B4–B6 | differences 12 vs levels 48 | 0.001, 0.01, 0.05 | + − + |
| C1–C2 | levels 4 vs levels 48 | 0.01, 0.05 | − + |

For B3 the known-grid upper bound is −0.01170 and the full E lower bound is 0.083161. The earlier B3 network prediction favored short levels. This new two-condition prediction is prospective for the new run. Bounds on Bayes risk are not network effect sizes.

At fixed truth let g denote the grid mean, m the information-matched mean, f the fitted correction and y the realized residual. Report the two squared distances and the inner product term in ||f−g||² = ||m−g||² + ||f−m||² + 2⟨m−g,f−m⟩. Also retain −2⟨y−g,f−g⟩ in the observed loss difference. Divide products by horizon. Verify both identities before accepting each fit. Conditional excess over a mixture rule can be negative. Calibration outputs use 12 one-sided error bounds across four models, with a sufficient threshold of sqrt(0.01170) for I1 short-side error and 0.12 for each I5 side. They are separate from the outcome test.

## Decision rule and stopping

The only joint primary claim requires negative I1 and positive I5 D for **both Mamba and Transformer** at B3. Average initializations inside each independently regenerated block. Use paired block differences and four one-sided t tests at 5%, rejecting the union null only when the largest p-value is below 0.05. The block t approximation assumes independent blocks and approximately normal means. The directional bounds are not simultaneous intervals. No minimum practical effect is required. Report MSE, differences, two-sided 95% intervals, relative gains over persistence and standardized paired differences. Interpret small effects explicitly.

Use Holm adjustment for the four separate reversal claims, separately for secondary two-sided anchor tests and separately for the paired ablation table. Curve bands are exploratory Gaussian multiplier bands within each model, information and design. Additional B3 blocks enter only the specified primary component estimates. Paired ablations and curve bands use complete matrix blocks.

Use six disjoint development blocks to time fits and estimate the covariance of signed contrasts. Before any formal evaluation lock the maximum affordable design under the caps of 48 full and 160 total primary blocks. Reserve 12 hours for verification within a 168-hour limit. Reserve one quarter of remaining training time for sensitivity runs. Within the other three quarters allocate up to 75% to full blocks using 1.4 times the longest development block, then allow 20% of that unit cost per extra primary block. At least 12 full blocks must fit the plan. Report the standardized effects required for 80% joint power using regularized pilot correlations and sensitivity scenarios. With no assumed minimum effect, achieving 80% power cannot be guaranteed. Never add blocks after inspecting formal outcomes.

Each primary and full-panel fit writes calibration diagnostics before its test metrics. The inference step seals the aggregate calibration before reading formal test contrasts. No calibration result selects fits or points. Verify the complete frozen matrix and nested file hashes before analysis. Retry transient runtime failures once. Abort on integrity or numerical violations. A deadline or storage interruption preserves completed files and withholds the joint decision until the design is complete. Output directories are never committed.

## Numerical preflight amendment before learning

The first oracle run at commit 7674fd4 stopped before development or formal training. At A = 0.29788994023613713, short levels yield K A² about 15.43. Only 0.18 direction errors are expected per 4096 ordinary samples. A small empirical standard error can miss almost all the risk of a rare mistake. The halted run remains separate.

For every design, independently check the exact I1 value by changing the sampling law to zero trend. If u is the signed whitened projection, the likelihood weight is exp(u − K A²/2) and the squared posterior error is 4 w A² / (1 + exp(2u))². Use their product in log space. Retain the ordinary estimate and its alert in the tables. At minimum channel signal-to-noise ratio at least 9 the independent boundary estimator controls acceptance instead of the rare-event ordinary estimate. Elsewhere both checks apply. The tolerance for each check remains the larger of 0.005 and eight estimated Monte Carlo standard errors. Treat flagged ordinary estimates and their derived contrasts with caution. Use known_exact for the I1 curve. The amendment retained the original run's hypotheses, training seeds and deadline.

## Independent second run

The first learning run was interrupted during development before any formal block. Its outputs were discarded at the owner's request. Only interruption metadata was retained. Version 2 has a fresh seed, directory and seven-day budget. No earlier draw enters the analysis. The three historical study releases remain separate. The scan merges 49 log-spaced points with the six prior atoms, yielding 53 distinct amplitudes per design. The eight anchor comparisons and the joint directional test remain fixed.

Use single-process FP32 training with fused AdamW and CUDA graph replay. The three warm-up batches count towards the first epoch. Capture uses a fixed index buffer and replay consumes each remaining shuffled batch exactly once. Four CPU workers compute distinct reference points in deterministic output order with single-threaded BLAS. Mamba training can vary at fixed seeds. Archive software versions, learning curves and block variation. Do not claim identical trajectories across engines.

## Exploratory B3 controls

Run 32 separate independent blocks after the primary queue. In each, pair levels at exposure 12 with differences at 48, at amplitude 0.5 for I1 and I5. Use one initialization per neural fit, paired across settings within a model and side. Draw validation independently and keep it fixed. Training sizes 4096, 16384 and 65536 are nested prefixes of a single draw per population. Hold epochs at 16, then compare 64, 16 and 4 epochs respectively at 1024 updates. Validation occurs once per epoch, so the equal-update comparison still varies checkpoint selection opportunities. Separately use 4 and 32 epochs at the central size. Vary sequence encoder width from 32 to 16 and 64. Compare the original AdamW implementation with the accelerated baseline. Linear regression only undergoes the sample size and test background checks.

Evaluate unchanged baseline fits against shared Gaussian innovations and signs. Vary innovation standard deviation to 0.5 and 2, or AR coefficient to 0.2 and 0.85. Repeat the coefficient changes at fixed stationary marginal variance by rescaling innovation standard deviation by sqrt((1-rho^2)/(1-0.55^2)). These are deployment shifts. Omit the original Bayes distance on shifted populations.

Record side MSE, gain over persistence and validation histories. Report D and the paired change from the same block's baseline D with pointwise two-sided 95% Student intervals across blocks. These intervals are exploratory without multiplicity adjustment. No sensitivity observation enters the primary test, sample size planning or model selection. Resume at completed sensitivity fit boundaries and verify nested checksums. The reduced smoke configuration exercises code paths only, with no equal-update interpretation.
