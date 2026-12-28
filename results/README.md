# Results of the notebook runs

`compare_turing.jl` runs one notebook of this project with its comparison with Stan. `<chapter>_cmp.csv` has a line for each parameter that is compared: the posterior mean and standard deviation with Turing and with Stan, and z = (mean − mean_Stan) / sd_Stan. The columns are those of `results/dhmc/` in ARMModeling.jl.

Run on a Mac with Julia 1.13.1, Turing.jl 0.49.1 and CmdStan 2.40.0, on 27 December 2026. The runs have no fixed seed, so new runs differ slightly.

```
$ cd ~/.julia/dev/ARMTuringPluto/results
$ julia --project=$HOME/.julia/dev/ARMTuringPluto compare_turing.jl 03
```

It needs CmdStan.jl in your default environment, and a CmdStan installation.
