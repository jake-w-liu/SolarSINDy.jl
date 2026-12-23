These sources generate the index matrix of the yearly bootstrap in the GSM
comparison. No workflow runs the generation. `Pkg.test` runs the index, label and
minute-reader tests (`test/runtests.jl`), and `run_native_bootstrap.py` generates
the matrix.

The matrix used in the paper has 839,919 bytes and the SHA-256
`4aa58d9b57793e5a21e1bb1e2169535ade9083a119073b83e866a09d70d5ff8f`. It is stored in
`paper_cme_geoeff/data/gsm/bootstrap_indices` of the research project, where
`paper_cme_geoeff/scripts/gsm_comparison.jl` reads it. Julia 1.12.6 on Linux and
Windows and Julia 1.13.1 on Linux generated identical bytes.

The original external preparation package contained `PRECODE.json` and wrote
`frozen_population_years.toml` before the Julia implementation. That historical
precode/recovery evidence is separate from this integrated source directory.
The committed derivative preserves all 551 original IDs and UTC MO-start
timestamps in original order, and the sorted year universe 1995 through 2025
(31 years). It contains no observations, speed values, quality values or labels.
The original population and protocol SHA-256 values are bound in the derivative.
The precode's `literal_writer_oracle_sha256` binds the JSON oracle file; the
literal 12 CSV bytes `2,1\n1,2\n2,2\n` separately hash to
`4dc41bae5c2d906887e2b55d8586d810afa33f2f4ed7dea49f83dfa419321fb2`.

The generator uses only Julia Random/SHA/TOML/Dates standard libraries. Production
generation is exactly Julia 1.12.6, `MersenneTwister(170281)`, 10,000 outer draws,
31 inner slots, one scalar `rand(rng, 1:K)` per slot. It writes UTF-8 ASCII CSV
without a header or BOM, comma separators, LF after each draw, and 1-based indices.
Four artifact members bind matrix bytes, source, runtime and full year lineage.

The literal fake-draw test fixes bytes and scalar-call order independently of
Julia RNG output. The native test separately reconstructs each real RNG row as a
tuple, compares exact serialized lines, checks no overwrite, and mutates copied
artifacts to test matrix, lineage, source, year order and year omission rejection.

`run_native_bootstrap.py` is the integrated owner. It requires its sibling
files committed under `research/cme_gsm_bootstrap/` in a clean repository. It pins
and reuses the existing repository-native descendant owner and physical-memory
helper, verifies exact HEAD bytes before and after, and refuses to run below
8 GiB available physical memory. It owns one Julia child with a 900-second limit,
uses standard libraries only, retains logs, partial results and receipts, and
checks Julia's measured peak RSS against 8 GiB. This last check is retrospective;
it is not an OS-enforced memory cap.

The full-file pins form a dependency chain: the bootstrap owner pins the memory
helper, which itself pins the native owner. A helper-owner pin edit therefore
also changes the memory helper's full-file hash. The package suite directly
exercises the numerical bootstrap index oracles. The optional package adapters
and their transitive software-certificate controls have been retired; standalone
native generation retains its independent RNG and artifact corruption checks.

A new Julia version may change the random stream
(https://docs.julialang.org/en/v1/stdlib/Random/#Reproducibility). The stored matrix is
therefore the reference, and a new generation serves only as a comparison.
