# From Stan to Turing.jl

Each model is written out in the notebook, below the Stan program it translates. The names of the data and the parameters are those of the Stan program.

| Stan | Here |
|:--|:--|
| `data` | the arguments of the `@model` function |
| `parameters` | the `~` statements for variables that are not arguments |
| `real a`, no prior (flat) | `a ~ Flat()` |
| `real<lower=0> sigma`, no prior (flat) | `sigma ~ FlatPos(0.0)` |
| `a ~ normal(0, 1)` | `a ~ Normal(0, 1)` |
| `y ~ normal(a + b * x, sigma)` | a loop over the observations: `y[i] ~ Normal(a + b * x[i], sigma)` |
| `transformed parameters`, `generated quantities` | columns computed from the draws, `post.y_new = rand.(Normal.(…))` |
| `stan(m, Sample(); data)` | `turing_sample(model(…))` |
| `Sample(; delta=0.95)` | `turing_sample(…; sampler=NUTS(1000, 0.95))` |

Turing takes the constraint of a parameter from the support of its prior, and adds the log Jacobian of the transformation, as Stan does. So the model is written on the scale of the parameters.

`turing_sample` has Stan's defaults: 1000 warmup iterations, a target acceptance rate of 0.8, and 1000 draws in each of four chains. The chains run one after another.
