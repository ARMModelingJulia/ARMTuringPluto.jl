# From Stan to Turing.jl

Each model is written out in the notebook, below the Stan program it translates. The names of the data and the parameters are those of the Stan program.

| Stan | Here |
|:--|:--|
| `data` | the arguments of the `@model` function |
| `parameters` | the `~` statements for variables that are not arguments |
| `real a`, no prior (flat) | `a ~ Flat()` |
| `real<lower=0> sigma`, no prior (flat) | `sigma ~ FlatPos(0.0)` |
| `real<lower=1> omega`, no prior (flat) | `omega ~ FlatPos(1.0)` |
| `real<lower=-1, upper=1> rho`, no prior (flat) | `rho ~ Uniform(-1, 1)` |
| `vector[K] theta`, no prior (flat) | `theta ~ filldist(Flat(), K)` |
| `sigma ~ normal(0, 25)` with `<lower=0>` | `sigma ~ truncated(Normal(0, 25); lower=0)` |
| `ordered[2] c` with `c ~ normal(50, 50)` | `c ~ ordered(MvNormal([50.0, 50.0], 50.0^2 * I))` |
| `a ~ normal(0, 1)` | `a ~ Normal(0, 1)` |
| `y ~ normal(a + b * x, sigma)` | a loop over the observations: `y[i] ~ Normal(a + b * x[i], sigma)` |
| `y ~ bernoulli_logit(eta)` | a loop: `y[i] ~ BernoulliLogit(eta[i])` |
| `y ~ poisson_log(eta)` | a loop: `y[i] ~ LogPoisson(eta[i])` |
| `y ~ ordered_logistic(eta, c)` | a loop: `y[i] ~ OrderedLogistic(eta[i], c)` |
| `y ~ neg_binomial_2_log(eta, phi)` | a loop: `@addlogprob! neg_binomial_2_log_lpmf(y[i], eta[i], phi)` |
| `transformed data` | a Julia function, such as `centered_qr(X)`, or the first lines of the `@model` function |
| `transformed parameters`, `generated quantities` | a function of the parameters, `posterior_df(θ -> (; a = …), fit)`, or columns computed from the draws, `post.y_new = rand.(Normal.(…))` |
| `log_lik` in `generated quantities` | `loglik(θ -> logpdf.(…), fit)` |
| `stan(m, Sample(); data)` | `turing_sample(model(…))` |
| `Sample(; delta=0.95)` | `turing_sample(…; sampler=NUTS(1000, 0.95))` |

Turing takes the constraint of a parameter from the support of its prior, and adds the log Jacobian of the transformation, as Stan does. So the model is written on the scale of the parameters.

`turing_sample` has Stan's defaults: 1000 warmup iterations, a target acceptance rate of 0.8, and 1000 draws in each of four chains. The chains run one after another.

In a model with a matrix of predictors, `mu = a_c .+ Q * theta` is computed once, before the loop over the observations.

Stan does not normalize a prior with bounds, and `truncated` and `Uniform` do. That makes no difference when the bounds and the parameters of the prior are fixed numbers, as in the table. When they are estimated, it changes the posterior.

A variable of the notebook must not have the name of a parameter. Pluto reads `beta ~ Normal(0, 1)` inside a model as a use of the notebook's `beta`, so a cell such as `beta = Matrix(post)` gives a "Cyclic references" error in Pluto. Running the notebook as a script does not show it.
