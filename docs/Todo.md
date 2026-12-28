# Todo: state of the notebooks

The notebooks follow those of [ARMCmdStanPluto.jl](https://github.com/ARMModelingJulia/ARMCmdStanPluto.jl), whose [docs/Todo.md](https://github.com/ARMModelingJulia/ARMCmdStanPluto.jl/blob/main/docs/Todo.md) lists the differences from the book. A translation is done when its posterior means are within about 0.1 posterior standard deviation of those of Stan.

## Done

- [x] 2: no models. The notebook is that of ARMCmdStanPluto.jl.
- [x] 3: five fits of three models. The largest difference between the posterior means is 0.05 standard deviations with Stan, and 0.04 standard errors with least squares (27 December 2026, Julia 1.13.1, Turing.jl 0.49.1, CmdStan 2.40.0). The runs have no fixed seed, so new runs differ slightly.
- [x] 4: 27 fits of two models. The largest difference with Stan is 0.06 standard deviations.
- [x] 5: 32 fits, of which 19 are compared with Stan. The largest difference is 0.06 standard deviations.
- [x] 6: six models. The largest difference with Stan is 0.05 standard deviations.
- [x] 7: four models, 0.07 standard deviations.
- [x] 8: six fits, of which five are compared with Stan: 0.05 standard deviations. The fake data of section 8.1 are not compared: with five points the posterior has no finite variance.
- [x] 9: 16 fits of one model, 0.05 standard deviations.
- [x] 10: 11 fits of three models, 0.06 standard deviations.
- [x] 11: no models. The notebook is that of ARMCmdStanPluto.jl.
- [x] 12: five fits of five models. The largest difference with Stan is 0.05 standard deviations.
- [x] 13: six fits of four models. The largest difference with Stan is 0.09 standard deviations. The fit of the earnings by ethnicity, with only four groups, has divergent transitions in some runs, with Stan too, and in a second run `G.1.1` differed by 0.14. With 40,000 draws and `delta` 0.999 the largest difference for this model is 0.02.
- [x] 14: two models, 0.06 standard deviations.
- [x] 16: ten fits of nine models, 0.08 standard deviations. The short runs of sections 16.3 and 16.4 and the run with other starting values are not compared.
- [x] 17: 13 fits of ten models, 0.11 standard deviations. The largest is `sigma_region` of the robit model, which has few effective draws; with 8000 draws the largest difference for this model is 0.05. The degrees of freedom of the robit model are fixed at 4, as in the CmdStan notebook.
- [x] 18: five fits of four models, 0.07 standard deviations. The Gibbs and Metropolis samplers of the book are written out in Julia.
- [x] 19: 15 fits of eleven models, of which 13 are compared with Stan. The largest difference is 0.38 standard deviations, for `sigma_eta` of the form with a redundant mean, which mixes slowly in both samplers; with 20,000 draws the largest difference for this model is 0.07. For the pilots with standard normal effects `sigma_g` differs by 0.10, and by less in two earlier runs. All other models are within 0.1. These are the values of a third run. In the first, the pilots with parameter expansion differed by 0.42, and that came from the run of Stan: with 80,000 draws in both the largest is 0.01. The chains of the forms with redundant means don't converge, in Stan neither, so only the parameters that the data determine are compared.
- [x] 20: two fits of one model, 0.06 standard deviations.
- [x] 21: six fits of four models, 0.10 standard deviations.
- [x] 22: one model, 0.04 standard deviations.
- [x] 23: six fits of six models, 0.09 standard deviations.
- [x] 24: four models, 0.08 standard deviations.
- [x] 25: three fits of two models, 0.04 standard deviations. The random imputations are not compared.

## To do

- [ ] Timings of the chapters, in the table [Results per chapter of ARMModeling.jl](https://armmodelingjulia.github.io/ARMModeling.jl/dev/results/).
