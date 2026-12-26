# Storm depth in GSM minutes and the yearly bootstrap

These programs belong to the paper on coronal mass ejections. The paper asks how well the field and the speed of a magnetic
obstacle tell how strongly it drives the magnetosphere. The programs measure this driving for 551 obstacles from one-minute
data of the solar wind and compare its correlation with the field and with the speed.

| File | Content |
|---|---|
| `cdf_minute_reader.jl` | reads the one-minute files of the spacecraft and checks their descriptions |
| `gsm_minute_labels.jl` | forms the southward field of every obstacle and compares the correlations |
| `bootstrap_indices.jl` | the table that says which years each draw of the bootstrap uses |
| `frozen_population_years.toml` | the names and start times of the 551 obstacles, and the 31 years from 1995 to 2025 |

Obstacles of the same year are not independent, because the Sun was equally active for all of them. The bootstrap therefore draws
whole years. Each of its 10,000 draws takes 31 years with replacement, and an obstacle counts as often as its year was drawn.

The table of these draws has 839,919 bytes and the SHA-256
`4aa58d9b57793e5a21e1bb1e2169535ade9083a119073b83e866a09d70d5ff8f`. The research project keeps it with the data of the paper.
`stored_indices` reads it, generates the table again from its seed and stops when the two differ. Julia 1.12.6, 1.13.1 and 1.13.5
gave identical bytes. A later version of Julia may draw other numbers from the same seed. The stored table then stays the
reference.

`Pkg.test()` runs the tests of this folder through `test/test_cme_gsm_bootstrap.jl`. They compare the draws, the correlations and
the reading of the files with small cases that were worked out by hand.
