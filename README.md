# Research
High-Rate State Estimation on Resource-Constrained Platforms: An Analytical 4-State EKF Design

## Java dashboard and test suite

The comparison dashboard, filters, and regression tests run on Java 17 or newer. They use only the JDK, including its built-in `jdk.httpserver` module; no Maven or third-party Java dependencies are required.

From the repository root, start the dashboard with:

```powershell
.\run-java.ps1
```

Open [http://127.0.0.1:8765](http://127.0.0.1:8765). To use another local port, pass it as a script parameter, for example `.\run-java.ps1 -Port 8766`.

Compile the Java sources and run the regression suite with:

```powershell
.\run-java.ps1 -Test
```

The existing Python simulation and visualizer still use the Python filter modules. Those tools have not been migrated and retain their Python package requirements; the Java dashboard and tests do not require Python.

## Estimators and implemented innovations

### Standard EKF baseline

[`StandardEKF`](src/java/research/ekf/StandardEKF.java) is the conventional four-state constant-velocity reference: position and velocity in x/y, a linear transition, fixed process and measurement noise, and a general matrix-based Kalman update. It serves as a simple baseline, not as the coordinated-turn model used by OPTEKF.

### OPTEKF

[`OptimizedLightweightFilter`](src/java/research/ekf/OptimizedLightweightFilter.java) keeps the four physical state values `[x, y, speed, heading]` and tracks turn rate and its uncertainty using a compact scalar variance and cross-covariances. Its current design combines:

- **Coordinated-turn propagation.** The state follows a constant-turn-rate arc during each step. A `sinc` formulation handles near-zero turn rates with a series approximation instead of an unstable division.
- **Turn-rate uncertainty propagation.** Analytic derivatives propagate turn-rate uncertainty into position and heading covariance. Cross-covariances let position measurements update the turn-rate estimate.
- **Fixed-size innovation solve.** The two-dimensional position innovation covariance is inverted with a hand-expanded closed form. This avoids a general-purpose matrix inversion in the hot update; it is constant work for this fixed measurement size, not a claim that arbitrary matrix operations have been eliminated.
- **Innovation-driven noise adaptation.** The observed residual adjusts measurement variance with a small exponential update. The estimate is bounded to prevent extreme residuals from making the filter arbitrarily trusting or dismissive.
- **Maneuver-aware covariance tuning.** Turn confidence adjusts the maneuver threshold. During detected maneuvers, heading process noise and effective measurement variance increase; turn-rate process noise also increases for very high estimated rates.
- **Outlier gating and track reacquisition.** A position innovation whose squared magnitude exceeds `6.25` is rejected. Three spatially consistent rejected measurements can reacquire the track, resetting covariance rather than leaving the estimator indefinitely detached.
- **Smoothed publication with motion compensation.** The returned position blends the corrected state with the prior published point (`alpha = 0.5`), then advances the remaining fraction of the time step using the estimated speed and turn rate. The internal filter update and its timing remain separate from the learned smoother.
- **State normalization.** Heading is wrapped, turn rate is bounded, and a negative speed is converted to positive speed with a half-turn heading adjustment.

These are implemented behaviors, not guarantees that OPTEKF wins every accuracy metric. The benchmark results below show where it does and does not lead.

### Coordinated-turn UKF

[`CoordinatedTurnUKF`](src/java/research/ekf/CoordinatedTurnUKF.java) is the nonlinear comparison model. It estimates `[x, y, speed, heading, turnRate]`, propagates 11 sigma points through the coordinated-turn motion model, and reconstructs covariance from those points. It uses a Cholesky factorization, a circular mean for heading, position-outlier gating, and elapsed-time handling bounded to four nominal steps. This makes nonlinear uncertainty propagation explicit, at greater per-step computational cost than OPTEKF's analytic fixed-size update.

### Learned residual smoother

[`LearnedResidualSmoother`](src/java/research/ekf/LearnedResidualSmoother.java) is an optional post-filter stage. It does not replace or alter OPTEKF's core update or its separately reported timing.

- Its five features are a bias, normalized current x/y innovations, and normalized previous x/y innovations.
- A two-output linear model predicts a residual correction. Corrections and weights are clipped to bound their effect.
- Weights update online using a normalized gradient step (`learning rate = 0.08`) when training is allowed.
- The corrected position is temporally smoothed with a turn-rate-dependent response (`alpha = 0.55` normally and `0.86` during faster turns).
- The dashboard supplies simulator ground truth as the training target and disables training on gated measurements. Consequently, the learned smoother is **oracle-assisted in this demo**: its in-demo accuracy is not a fair standalone estimator comparison and does not establish performance when ground-truth labels are unavailable.
- Inference and training times are measured and reported separately. Use the raw OPTEKF row for core-filter benchmarks and the smoother fields to understand the added post-processing cost.

## Benchmark methodology

The live comparison in [`EKFComparison`](src/java/research/ekf/EKFComparison.java) uses four deterministic synthetic paths: Figure Eight, Circle, Wide S-Curve, and Rounded Square. Each run uses:

- A fixed step interval of `0.04` seconds and 1,000 simulation steps.
- A seeded random generator (`seed = 19`) and independent Gaussian position noise with standard deviation `0.30` position units.
- The same generated measurements and ground truth for Standard EKF, OPTEKF, and UKF.
- The final 180 samples for displayed RMSE and jitter. RMSE is the root mean square Euclidean position error. Jitter is the mean magnitude of the change in position error from one sample to the next.
- A rolling mean of the most recent 80 step timings for displayed per-step latency. Cumulative runtime covers all 1,000 steps. The learned smoother's inference and training timing are reported separately from the filters.

The regression suite in [`EKFRegressionTests`](src/java/research/ekf/EKFRegressionTests.java) runs with:

```powershell
.\run-java.ps1 -Test
```

It checks filter initialization and coordinated-turn prediction, high-noise smoothing, outlier rejection and reacquisition, repeated turns and dropouts, deterministic accuracy and jitter comparisons on the four paths, UKF stability, and the learned smoother's jitter and accuracy bounds. These are synthetic regression checks, not a substitute for application-specific field data.

## Observed live results

The following accuracy and jitter values are from a seeded 1,000-step live run per path, with `benchmark = false`. Values are in simulated position units; they are not physical-world measurements.

### Position RMSE

| Trajectory | Standard EKF | OPTEKF | UKF | OPTEKF(Residual smoother innovation) |
|---|---:|---:|---:|---:|
| Figure Eight | 0.4589 | 0.2623 | 0.2216 | 0.2039 |
| Circle | 0.2723 | 0.1706 | 0.1963 | 0.1604 |
| Wide S-Curve | 0.2343 | 0.1854 | 0.2032 | 0.1630 |
| Rounded Square | 0.2969 | 0.2646 | 0.2293 | 0.2209 |

The smoother's lower RMSE is measured while it trains against simulator ground truth, so it must not be interpreted as a fair independent-model win. OPTEKF improves on the Standard EKF in these four runs, but the UKF has lower raw-filter RMSE on Figure Eight and Rounded Square.

### Jitter

| Trajectory | Standard EKF | OPTEKF | UKF |
|---|---:|---:|---:|
| Figure Eight | 0.0688 | 0.0567 | 0.1176 |
| Circle | 0.0673 | 0.0559 | 0.1143 |
| Wide S-Curve | 0.0674 | 0.0525 | 0.1069 |
| Rounded Square | 0.0682 | 0.0528 | 0.1156 |

Jitter is the mean change in estimation error per update; lower is smoother. In these runs OPTEKF has lower jitter than both raw comparison filters on every path. The learned smoother is omitted because the snapshot does not report a separate smoother-jitter metric.

### Latency and runtime

Two measured repetitions per path were collected in one warmed JVM after one warm-up run per path. These observed ranges are illustrative, not portable performance guarantees:

| Component | Mean step latency (ms) | Cumulative runtime per 1,000 steps (ms) |
|---|---:|---:|
| Standard EKF | 0.0024–0.0080 | 2.56–6.87 |
| OPTEKF | 0.0004–0.0007 | 0.36–0.69 |
| UKF | 0.0031–0.0111 | 3.52–11.10 |
| Smoother inference | about 0.0001 | 0.12–0.35 for inference plus training |
| Smoother training | 0.0000–0.0001 | included in the smoother total above |

The measurements were collected on Windows with JDK 21.0.12 using `System.nanoTime()`. At these sub-millisecond scales, JVM warm-up, scheduling, and timer resolution materially affect results. For a formal performance claim, repeat fresh-JVM trials on the target hardware and report distributions rather than relying on a single mean.

The dashboard's paper/reference benchmark mode uses preset Standard EKF and OPTEKF RMSE and latency values in [`EKFComparison`](src/java/research/ekf/EKFComparison.java); those are configured reference values, not measurements produced by the live synthetic trials above. Do not mix the two modes when quoting results.
