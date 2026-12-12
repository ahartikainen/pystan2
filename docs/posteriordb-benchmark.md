# Paired PosteriorDB NUTS and RMHMC benchmark

Compare native Stan NUTS (`diag_e`, adaptive Euclidean metric) with the
experimental generalized-leapfrog RMHMC sampler using SoftAbs of the negative
log-density Hessian. The same pinned Stan 2.40.0 / Stan Math 5.4.0 sources are
used for both methods. This is a comparison of the implementations, not a
proof of RMHMC correctness or a comparison of idealized integrators.

## Run on GitHub Actions

Select **PosteriorDB NUTS vs RMHMC**, choose the development branch, and start
with `target=both`, `selection=pilot`, `repetitions=10`, `chains=4`,
`parallel_chains=1`, `warmup=200`, `draws=500`, `alphas=1`, `prefix_stride=1`.
The pilot consists of Rate 1 and centered/noncentered eight schools. The
`ten`, `reference50` and `all` selections expand to 10, 50 and 58 cases.
The supplied database revision is `91027f9cdd13b7e76283fec3f2898f59d4b83ec4`;
model, observed data and reference archive SHA-256 digests are pinned in
`benchmarks/posteriordb_cases.json`. Actions checks out this exact revision;
there is no need to upload the database ZIP or configure a secret.

**Same-machine pairing is mandatory.** Each model/OS pair is a single matrix
job; all methods and all repetitions are executed sequentially in one Python
process on the same allocated runner. No repetition sharding is performed.
The report rejects duplicate jobs for a model/OS or mismatched runner-instance
IDs, and verifies paired seeds and initialization hashes. Each repetition uses
independent, deterministic seed derivation, a common initial position for each
chain, and randomized execution order. Reference draws are never used to
initialize or tune the samplers. Both algorithms use one native thread per
chain; BLAS and other numerical thread pools are limited to one. The
`parallel_chains` choice is the same for both algorithms. Compilation is outside
the measured sampling region, with the same build profile for both methods.

Linux and Windows necessarily use separate runners. Different models can use
separate runners too. Hosted virtual machines can experience variable load;
CPU, runner, image, package and commit information are saved for interpretation.
A runner-instance ID identifies an invocation, not the underlying physical CPU.
Do not treat cross-OS raw timings or cross-model raw timings as paired
same-machine comparisons.

After the pilot, set `repetitions=100` for a larger campaign. The number of
jobs stays unchanged (six for the pilot, 116 for all cases on both platforms).
Long RMHMC runs and high-dimensional models can exceed the hosted runner's
six-hour job limit. Use a smaller selection or draw budget first; do not merge
repetitions from different runners to bypass the limit. Multiple alphas, e.g.
`0.1,1,10`, add one RMHMC run per alpha per repetition on the same machine.

## What the curves mean

For each prefix k, use the first k retained posterior draws **from each chain**.
The total draw count n is `chains * k`, including rejected positions repeated
in RMHMC. No warmup samples enter ESS. ArviZ Stats computes rank-normalized
split bulk ESS and 5/95% tail ESS on each prefix. Each prefix is recomputed;
there is no interpolation or extrapolation of ESS estimates. Odd prefix sizes
have the estimator's usual central-draw discard, but n still counts all draws.
Prefixes shorter than four draws per chain, constant traces, and degenerate
tail indicators produce missing diagnostics. Early ESS estimates can be noisy,
nonmonotonic and occasionally exceed n. They are not independent increments.

Each retained draw is timestamped at publication by the native NUTS callback
or the RMHMC transition loop. Timing includes deterministic constrained and
transformed parameter output, but excludes post-hoc diagnostics, compression,
compilation, warmup and initialization for the primary sampling-only metric.
Generated quantities are disabled in both methods. With serial chains the
primary t(k) is the sum of each chain's elapsed sampling time to prefix k;
it is elapsed chain work, not the actual wall time at which all serial chains
have finished their k-th draw. With fully concurrent chains it is elapsed wall
time from earliest sampling start until all chains reach the prefix, which can
include some overlap with another chain's warmup. Raw per-chain completion,
sampling-only chain times, observed wall times, warmup-inclusive wall times and
full sampling-call durations are saved so other denominators can be evaluated.

Plot these six combinations: ESS, ESS/s, ESS/n, each against total retained
sample count and elapsed sampling time. The latter uses a logarithmic time
axis; ESS/s uses a logarithmic vertical axis so both methods remain visible.
Draw-based bands are empirical 10th/50th/90th percentiles over complete
repetitions, not confidence intervals. Time-based bands use the last observed
prefix at each common time, never an extrapolated ESS. Report both minimum and
median over matched reference scalars, for both bulk and tail ESS. An undefined
scalar makes the aggregate undefined; it is not silently discarded. Per-scalar
ESS is saved in NPZ. Final rank R-hat, SD-scaled mean and quantile errors, SD
ratio, divergences, acceptance, leapfrog counts, RMHMC implicit failures and
higher-order evaluation requests are recorded alongside time and sampled
process RSS. RSS is sampled every 50 ms, includes shared process memory/cache,
and is not exact allocator or per-sampler peak memory.

Compilation incompatibilities, unavailable reference variables (especially
random generated quantities), constant reference variables and sampler
failures are reported explicitly. A job that ran successfully is not evidence
of posterior convergence. Compare posterior accuracy and diagnostics before
interpreting ESS/s or ESS/n. The RMHMC sampler is experimental; it has bounded
implicit solves, reverse checks and step-size adaptation, not a formally exact
finite-precision transition. NUTS gradient calls and RMHMC higher-order AD
requests are different units and are not compared as equal work.

## Artifacts and local reproduction

Download the `posteriordb-rmhmc-comparison` artifact for Matplotlib PNGs,
`prefix-curves.csv`, `final-parameters.csv`, `paired-final-ratios.csv`,
`summary.csv` and `report.json`. The separate `pdb-*` case artifacts contain
raw posterior/reference arrays, per-draw times, diagnostics, seed and runner
metadata. The report retains failures and lists missing jobs and repetitions;
plots only show successful runs. The report command exits nonzero for an
incomplete campaign, while retaining the JSON, CSV and available plots. Do not
ignore missingness when interpreting aggregate comparisons. For a larger campaign exact per-prefix diagnostic
computation can itself be expensive; increase `prefix_stride` only if you are
willing to trade draw-by-draw resolution for faster analysis (final prefix is
always included). The diagnostic computation is timed separately and does not
count toward sampling time.

The benchmark uses the NumPy/SciPy array backend of pinned `arviz-stats`
1.1.0, which provides the same ESS and rank R-hat estimators as its optional
high-level API without requiring xarray or arviz-base. The preflight tests
exercise diagnostics with those optional imports unavailable.

To reproduce using a matching local checkout or the original GitHub ZIP:

```sh
python -m pip install -e .
python -m pip install 'arviz-stats==1.1.0' 'scipy>=1.15' 'matplotlib>=3.9' 'psutil>=6'
python -m pystan install --jobs 1
python -m benchmarks.posteriordb_compare run --database posteriordb-master.zip --case Rate_1_data-Rate_1_model --output results/rate1 --repeats 10 --chains 4 --warmup 200 --draws 500 --alphas 1 --prefix-stride 1
python -m benchmarks.posteriordb_compare report --input results --output comparison
```
