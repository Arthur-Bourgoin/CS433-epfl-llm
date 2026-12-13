# Task C mathematical verification

The response is the official overall validation score in percentage points (pp). Predictors are requested mixture fractions in the manifest order. The feature vector starts with 1 and uses the first two p and first five q coordinates. The three nested bases have dimensions 8, 26 and 36. Standardization and the feature order are stored with each fit. A feature with training SD at or below 10⁻¹⁰ in raw feature units is centered and given unit scale. This preserves its variation and flags it without amplifying nearly constant columns. Exact constants therefore contribute zero in the training data. The intercept stays 1. SVD diagnostics report observed rank and conditioning before and after scaling and whitening. A full-rank posterior precision can coexist with a rank-deficient or poorly conditioned design.

## Covariance and posterior

For a block of n children on the same physical parent, let P = σP² and S = σS². The observation covariance is Vᵢ = S I + P 11ᵀ. The projection onto the group mean has eigenvalue S + nP, and the orthogonal centered subspace has eigenvalue S. Splitting each right-hand side into these two components and dividing by the respective eigenvalues gives the same result as

```text
Vᵢ⁻¹ v = [v − cᵢ 1(1ᵀv)] / S,   cᵢ = P / (S + nᵢP).
```

Dividing by their square roots gives V⁻¹ᐟ² and avoids subtracting two nearly equal inverses for group means. Group IDs can be shuffled and blocks can be unequal or singletons. P may be zero. S must be positive. Computations use float64. No production N × N matrices are allocated.

For independent Gaussian priors in the standardized basis, let b₀ be the prior mean, Λ the diagonal inverse prior variance and W = V⁻¹ᐟ². The log posterior up to constants is −½‖W(y − Xβ)‖² − ½(β − b₀)ᵀΛ(β − b₀). Completing the square gives

```text
A = (WX)ᵀ(WX) + Λ
b = (WX)ᵀ(Wy) + Λb₀
m = A⁻¹ b,   Σ = A⁻¹.
```

The implementation uses a Cholesky factor of A for triangular systems and forms the small covariance through the inverse factor. It checks finite moments and positive definiteness. This is the exact Gaussian posterior conditional on the specified variance, prior and model class. Intervals exclude uncertainty in variance estimation and model selection.

## Existing-parent prediction

Given β and parent i's training rows, the scalar log density for uᵢ contains

```text
−½ uᵢ²/P − (1/(2S)) Σⱼ(yᵢⱼ − φᵢⱼᵀβ − uᵢ)².
```

The conditional precision is 1/P + nᵢ/S. Completing the square gives conditional variance τᵢ² = PS/(S + nᵢP) and conditional mean cᵢ Σⱼ(yᵢⱼ − φᵢⱼᵀβ). Define aᵢ = cᵢ Σⱼ yᵢⱼ and hᵢ = cᵢ Σⱼ φᵢⱼ. Then uᵢ = aᵢ − hᵢᵀβ + ηᵢ, where ηᵢ is centered Gaussian with variance τᵢ², independent of β conditional on the data. The limiting case P = 0 sets aᵢ, hᵢ and τᵢ² to zero. Consequently,

```text
E[uᵢ | D] = aᵢ − hᵢᵀm
Var[uᵢ | D] = τᵢ² + hᵢᵀΣhᵢ
Cov(β, uᵢ | D) = −Σhᵢ.
```

The covariance contributes −2φᵀΣhᵢ to the variance of φᵀβ + uᵢ. Combining terms yields (φ − hᵢ)ᵀΣ(φ − hᵢ) + τᵢ². Adding S predicts one fresh SFT execution on this parent. The posterior mean shift aᵢ − hᵢᵀm is constant across q at the parent's actual p. It cannot change the within-parent q ranking.

| Mode | Mean in pp | Variance in pp² |
|---|---|---|
| `population` | φᵀm | φᵀΣφ |
| `fresh` | φᵀm | φᵀΣφ + P + S |
| `parent_mean` | aᵢ + (φ − hᵢ)ᵀm | (φ − hᵢ)ᵀΣ(φ − hᵢ) + τᵢ² |
| `parent_run` | aᵢ + (φ − hᵢ)ᵀm | (φ − hᵢ)ᵀΣ(φ − hᵢ) + τᵢ² + S |

## Replication estimators

For each physical parent, q, seed and recipe, restrict to declared independent repetitions. Pool their within-group sums of squares with weights given by group degrees of freedom n−1. For a pair its sum of squares is (y₁−y₂)²/2. For three or more independent training runs this uses the sample variance and n−1 degrees of freedom. The report lists each group and the aggregates by parent and anchor. The optional relative SE √(2/df) assumes common normal conditional noise. It is an orientation under that approximation.

For each replicated p, take the intersection of completed common q across all available parents in that p group. For every parent average independent executions within q and then average q means equally. With J matched q and nᵢq observations at q, the conditional SFT noise variance of that parent mean is vᵢ = S Σq (1/nᵢq) / J². The common q removes the systematic fitted-response difference from the expected parent contrast without fitting a polynomial. If m independent parents at the replicated p share these q, the sample variance of their means has expectation P + mean(vᵢ). This follows by expanding the sum of centered squared deviations for independent variables of unequal variance. For m = 2, the contrast is (ȳ₁ − ȳ₂)²/2 − (v₁ + v₂)/2. Pool corrected group estimates with weight m−1. Groups with no matched common q are reported and make no contribution. Repeat counts can differ across both q and parents.

Fixed mode uses the configured positive S and nonnegative P. In shrink mode the defaults are historical P = 0.245 and S = 0.538 pp², 12 historical pseudo-degrees of freedom for each component, and minimum observed df of 2 for parents and 4 for children. Above threshold use (prior df × historical value + observed df × raw value)/(prior df + observed df). Below threshold use the historical value. Fix the fitted child variance first and use it in the parent noise correction. Apply a 0.01 pp² child floor in shrink mode and a zero lower bound to the fitted parent variance. Report signed raw parent estimates. With the three Stage 1 parent contrasts the historical term receives 80% weight by default even if all are observed. The estimators assume independent effects and errors, a common variance within each stage, and no systematic shifts between matched parent executions. The historical parent estimate is itself an imprecise residual subtraction, and individual matched p groups can differ.

## Verification coverage and interpretation

The CPU tests form dense membership and covariance matrices for independently computed solves. A hand-calculated intercept example has posterior mean 2 and variance 2. A second reference conditions a jointly Gaussian coefficient and observation distribution using the dense data covariance. An augmented design [X, Z] with explicit parent coefficients separately checks the coefficient marginal, each parent effect, coefficient–parent cross-covariance, and conditional predictions. Tests also cover row permutation, zero parent variance, posterior sample moments, coherent sample surfaces, exact same-environment reload, and the variance floor from repeatedly observing a single parent. Controlled synthetic separable and interacting examples recover their expected surfaces. The naive iid comparator understates mean-function uncertainty on these examples. Relative performance can vary between simulations.

Grouped-validation tests perturb held-out scores and features and check unchanged training transforms, variance estimates and fitted parent effects. The Task B integration test uses the actual exporter with CPU fixtures and removes the synthetic SFT weights before loading. Tests also exercise missing runs, recovery from failed scoring, incompatible lineage, negative raw variance estimates and duplicate evaluation handling.

A random intercept cannot represent parent-specific q slopes, mixture-dependent noise, hardware-correlated shifts or polynomial misspecification. The exact conditional intervals assume this model. Gaussian scores and intervals may extend beyond 0–100. The report exposes such extrapolation. Top observed runs include independent training luck. Held-out scores used for model selection and results on synthetic data provide limited evidence about real validated performance.
