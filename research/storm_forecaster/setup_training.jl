# One-time setup of the packages for training and evaluation.
using Pkg
Pkg.activate(joinpath(@__DIR__,"native"))
Pkg.instantiate()
