> Historical resource audit. The frozen implementation parity harness has been
> retired from the default tests. Direct rational/decimal mixture, interval,
> fitting and causal-boundary oracles remain in the package suite.
# Duration evaluator resource contract

The original pre-code mean contract is retained unchanged. A separately reviewed
resource correction supersedes only its requirement that the exhaustive evaluator
body remain byte-identical. The exhaustive affine rollout and every numerical
expression/order/precision/variance formula remain unchanged. The pre-correction
module had the SHA-256
`f2dfca48267b5feaeb15174f6d1921fb1580d91a9ecc3d2d09896441fbecb558`. Its copy was
retired with the parity harness and remains in the Git history.

The evaluator copies the original paths into a local Vector for iteration, captures
only its schedule/horizon in internal closures, and attaches evaluation fields
through an ordered NamedTuple assembly. Original fields stay in order;
existing gains/summaries/components slots are overwritten, otherwise appended in
that order. Extra caller fields and repeated evaluation remain supported. Public
paths and components remain immutable tuples with identical values/order. The
evaluated NamedTuple's field types deliberately widen to Any; the affine return
does not change. Unavailable passthrough, validation and source identity checks
remain unchanged.

Direct cold tuple-path public h1:6,N/S calls and exact frozen-reference comparisons
passed on Julia1.12.6/1.13.1 before adaptation. The measured original all-corner
focused runs reached600s watchdogs. Cold timings depend strongly on caller
specialization; no steady-state speed claim follows from compilation ratios.
The correction's warmed synthetic median is approximately1% above the original
full evaluator. The separate mean-only computation reduces point-design work;
its benchmark results are reported independently in OPTIMIZATION_REPORT.md.

The package tests pass ordinary public affine output directly to the public
evaluator and compare the results with independent exact Brownian expectations and
with a separate Gaussian rollout of every forcing branch. The standalone regression
for a fresh process and the comparison with the frozen branches were retired with
the parity harness. Oracle literals, tolerances, forcing probabilities and A
dependencies are unchanged.

This is a computation/resource correction. It changes no actual-data protocol,
fit, forecasting outcome, model selection budget, manuscript claim or serving
interface. Full software/harness/clean-checkout gates remain separate from these
focused controls.
