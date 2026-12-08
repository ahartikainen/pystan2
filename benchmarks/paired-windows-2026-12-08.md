# Paired Windows benchmark analysis and curvature experiments

## Evidence and decisions

Eight complete user-supplied JSON reports from Windows Server 2022,
clang-cl, four logical processors, Stan 2.40 / Math 5.4, Python 3.13.17 and
NumPy 2.5.5 were inspected. The services, SIMD, jobs, LTO, profile, batch and
threading reports are from commit `a492c0777433e1cc43e3d0c1d0fecbc4a7d28502`
(run 48013811665); the successful derivative report is from commit
`1bd3d4aa22b87122abd3a8c1064d4f90cb0ad28c` (run 48021834713), after the GLM
compatibility fix. The earlier failed derivative report is excluded.
All complete reports pass their analytical checks. Comparisons within one
job share hardware, not necessarily across different jobs. Runtime ratios
are paired median throughput ratios; cold build observations are not repeated
paired estimates. Runner load and initial build ordering can still affect
measurements. The sampling comparisons measure wall time, not ESS/s.

| Comparison | Observed result | Default decision |
| --- | --- | --- |
| Eager / NUTS / lazy cold build | 42.65 / 22.86 / 22.92 s | Keep NUTS-only |
| First lazy sample | 4.81 s including deferred build | Keep lazy opt-in |
| Auto / fixed jobs | Both resolve to 2; 20.98 / 17.76 s | Keep auto |
| LTO | Native first build 20.36 s; LTO 26.32 s; gradient ratios 0.984-1.016 | Off |
| Optimization profile | Both effectively /O2; gradient ratios 0.979-1.017 | Default |
| SIMD | Matrix gradient ratios 1.302 (small), 1.109 (medium); scalar/vector sometimes slower | Portable |
| Batch workers | 2 workers yield 2.047x medium gradient throughput, 0.597x small | One worker |
| Threads per chain | 4 threads yield 1.261x medium sampling throughput, 0.989x small | One thread |

NUTS-only cold compilation took 46.4% less time than eager in this run.
No further changes to the established defaults are justified. In particular,
the profile comparison does not contrast distinct effective Windows
optimization levels, and the jobs comparison does not contrast distinct
resolved job counts. Both need a better controlled experiment on a larger
machine for further conclusions.

### Derivative slowdown

| Size (observations, parameters) | Numerical HVP/s (first build) | Exact HVP/s | Numerical Hessians/s (first build) | Exact Hessians/s |
| --- | ---: | ---: | ---: | ---: |
| 1000, 10 | 126017 | 5646 | 21751 | 566 |
| 10000, 50 | 3952 | 106 | 123 | 2.15 |

Comparing against the numerical methods on the *same second-order build*
also gives slowdowns of about 22x and 38x for HVPs and 38x and 57x for
full Hessians. Ordinary first-order gradient throughput was essentially
unchanged when the model also supported second derivatives. The difference
is therefore specific to the curvature evaluation path, not a universal
penalty of compiling for nested AD.

The native bridge seeds a directional tangent in `fvar<var>` and reverses the
tangent output. This is the same essential approach as Stan Math's
`hessian_times_vector`. Nested AD cannot in general use the matrix-level
reverse-mode value/adjoint representation in the way the first-order
compiler and Stan Math do. In particular, mixed-mode GLM partials themselves
may be reverse-mode scalar variables; matrix expressions then build many
more AD nodes. This is a plausible explanation supported by source inspection,
not a measured breakdown of time by operator or AD allocation. Native
sampling is unaffected. No new generic single-HVP speedup is established.

References for the implementation investigation:

- Stan Math, `stan/math/mix/functor/hessian_times_vector.hpp`.
- Stan Math, `stan/math/prim/prob/normal_id_glm_lpdf.hpp`.
- Stan Math, `stan/math/rev/core/precomputed_gradients.hpp`.
- Stan compiler manual, memory layout / structure-of-arrays optimizations.
- Stan Functions Reference, thin QR decomposition (`qr_thin`).

## Native curvature batch changes

The new HVP batch takes a matrix of directions at one parameter vector,
reuses one native boundary/lock per chunk, and returns all directional
products in input order. Each direction still evaluates the model; the
AD tape is not shared. Selected columns, diagonals and principal blocks
use the same native batching, without a dense identity or full-Hessian
intermediate for diagonal/block extraction. Multiple independent bound
contexts can parallelize directional evaluations, including exact dense
Hessian columns. Parallel contexts duplicate data and AD workspaces;
small operations may become slower. The existing serial full-Hessian
method and numerical Hessian convention are preserved.

## Explicit QR compression

For fixed unit-scale Gaussian data with N >= K, let X = Q R be a thin QR
factorization, with Q having orthonormal columns. Define z = Q^T y and
r = y - Q z. Orthogonality yields

```
||y - X beta||^2 = ||r||^2 + ||z - R beta||^2.
```

The full Gaussian log density is therefore

```
normal_lpdf(z | R beta, 1) - (||r||^2 + (N - K) log(2 pi))/2.
```

The prior and parameter coordinates are unchanged. There is no inverse of R,
no Jacobian, and no new parameter transformation. The parameter-dependent
matrix computation shrinks from roughly O(N K) to O(K^2), at the price of a
one-time O(N K^2) transformed-data factorization and additional data storage.
This identity is exact in real arithmetic, not bitwise in floating point.
The original and compressed models can retain different additive constants in
`propto=True` mode; full-density values and proportional-density differences
are tested. This is not a general technique for arbitrary nonlinear likelihoods
or parameter-dependent design matrices. Real Stan tests include tall, square
and rank-deficient examples; the latter are important numerical edge cases,
not a claim that unpivoted QR is uniformly stable.

## Explicit analytic external function

An experimental templated user header preserves the matrix operations in
ordinary double precision even for the mixed-mode Stan call. At beta = b,
write r = y - X b. Its derivatives are

```
f(b) = -0.5 * (r^T r + N log(2 pi))
g(b) = X^T r
H(b) v = -X^T (X v)
```

For nested `fvar<var>` inputs with tangent v, the value output registers the
partials g(b) against the value operands. The tangent output registers
`g(b)^T v`, with partials H(b)v against the value operands and g(b) against
the tangent operands. The latter is necessary for the chain rule when the
argument is a nonlinear expression rather than a bare parameter. Both are
implemented with Stan's `precomputed_gradients`. The example supports the
specific unit-scale Gaussian with data-only X and y, and only the stated first
and second AD modes. It does not provide general higher derivatives or
change the global Stan Math implementation.

The nonlinear benchmark adds -0.05 sum(beta^4), so the total Hessian changes
with beta; its extra diagonal is -0.6 beta^2. A separate native regression
passes exp(beta) into the external function to test the mixed-mode chain
rule. Independent analytical comparisons cover more than one position and
both exact and finite-difference paths. Reported errors are empirical, not
formal floating-point bounds. No performance gain from either specialized
model is claimed until the real Stan benchmark is run.

## Reproduction

```
git push origin HEAD:refs/heads/benchmark/windows/curvature/run-01
```

The new comparison is opt-in. The original eight comparisons remain the
`all` selection. The result artifact is `paired-Windows-curvature.zip`.
For the next phase, compare the cost of the same single HVP, native HVP
batches, selected columns and complete Hessians separately. Also compare
ordinary density/gradient and sampling performance, since a specialized
higher-order implementation may trade first-order performance for speed.
Do not choose exact versus numerical derivatives based on runtime alone.
