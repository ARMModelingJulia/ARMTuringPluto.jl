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
| `sigma ~ cauchy(0, 2.5)` with `<lower=0>` | `sigma ~ truncated(Cauchy(0, 2.5); lower=0)` |
| `a ~ normal(mu_a, sigma_a)` for `vector[J] a` | `a ~ filldist(Normal(mu_a, sigma_a), J)` |
| `R ~ lkj_corr_cholesky(1)` for `cholesky_factor_corr[2] R` | `R ~ LKJCholesky(2, 1)`; the factor itself is `R.L` in the model, and `θ.R` in `posterior_df(θ -> …, fit)` |
| `ordered[2] c` with `c ~ normal(50, 50)` | `c ~ ordered(MvNormal([50.0, 50.0], 50.0^2 * I))` |
| `a ~ normal(0, 1)` | `a ~ Normal(0, 1)` |
| `z ~ normal(mu, sigma)` for `vector<lower=C>[N] z`, with `mu` and `sigma` estimated | `z ~ filldist(FlatPos(C), N)` and `@addlogprob! sum(logpdf.(Normal.(mu, sigma), z))` |
| `s ~ lognormal(mu, sigma)` for `vector<lower=1, upper=100>[J] s`, with `mu` and `sigma` estimated | `s ~ filldist(Uniform(1, 100), J)` and `@addlogprob! sum(logpdf.(LogNormal(mu, sigma), s))` |
| `ordered[2] C` for each player, with a prior on each cutpoint | `C_1 ~ filldist(Flat(), J)`, `C_difference ~ filldist(FlatPos(0.0), J)` and an `@addlogprob!` for `C_1` and for `C_1 .+ C_difference` |
| `sum_to_zero_vector[K] b` | `b_free ~ filldist(Flat(), K - 1)`, and the last element is `-sum(b_free)` |
| `L ~ inv_wishart_cholesky(K + 1, identity_matrix(K))` | flat parameters for the elements of `L`, and `@addlogprob!` with the density, in chapter 17 |
| `y ~ normal(a + b * x, sigma)` | a loop over the observations: `y[i] ~ Normal(a + b * x[i], sigma)` |
| `y ~ bernoulli_logit(eta)` | a loop: `y[i] ~ BernoulliLogit(eta[i])` |
| `y ~ poisson_log(eta)` | a loop: `y[i] ~ LogPoisson(eta[i])` |
| `y ~ ordered_logistic(eta, c)` | a loop: `y[i] ~ OrderedLogistic(eta[i], c)` |
| `y ~ bernoulli(exp(eta))` | `@addlogprob!` with `eta` for `y = 1` and `log1mexp(eta)` for `y = 0` |
| `y ~ multi_normal_cholesky(mu, L)` | `@addlogprob! sum(errors_lpdf.(…))`, with the density of a pair of errors as a function, in chapter 23 |
| `target += normal_lccdf(C \| mu, sigma)` | `@addlogprob! logccdf(Normal(mu, sigma), C)` |
| `y ~ neg_binomial_2_log(eta, phi)` | a loop: `@addlogprob! neg_binomial_2_log_lpmf(y[i], eta[i], phi)` |
| `transformed data` | a Julia function, such as `centered_qr(X)`, or the first lines of the `@model` function |
| `transformed parameters`, `generated quantities` | a function of the parameters, `posterior_df(θ -> (; a = …), fit)`, or columns computed from the draws, `post.y_new = rand.(Normal.(…))` |
| `log_lik` in `generated quantities` | `loglik(θ -> logpdf.(…), fit)` |
| `stan(m, Sample(); data)` | `turing_sample(model(…))` |
| `Sample(; delta=0.95)` | `turing_sample(…; sampler=NUTS(1000, 0.95))` |

Turing takes the constraint of a parameter from the support of its prior, and adds the log Jacobian of the transformation, as Stan does. So the model is written on the scale of the parameters.

`turing_sample` has Stan's defaults: 1000 warmup iterations, a target acceptance rate of 0.8, and 1000 draws in each of four chains. The chains run one after another.

In a model with a matrix of predictors, `mu = a_c .+ Q * theta` is computed once, before the loop over the observations.

The multilevel models have many parameters. They use the gradients of a compiled ReverseDiff tape, `NUTS(1000, 0.8; adtype=AutoReverseDiff(; compile=true))`, and one `@addlogprob!` statement for all observations: `@addlogprob! sum(logpdf.(Normal.(a[county] .+ b .* x, sigma_y), y))`. Microseconds for one gradient, on a Mac with 8 GB of memory:

| Likelihood | ForwardDiff | ReverseDiff, compiled |
|:--|--:|--:|
| Radon, 919 observations and 89 parameters: a loop with `y[i] ~ Normal(…)` | 215 | 622 |
| the same with `y ~ MvNormal(mu, sigma_y^2 * I)` | 98 | 107 |
| the same with `@addlogprob!` | 245 | 24 |
| Larger model of chapter 14, 2015 observations and 90 parameters: a loop with `y[i] ~ BernoulliLogit(…)` | 968 | 543 |
| the same with `@addlogprob!` | 998 | 104 |

Products of a matrix and parameters are slow with ReverseDiff: `X * b` with 1600 rows and five columns takes about 570 microseconds of a gradient, and `sum(b[k] .* X[:, k] for k in axes(X, 2))` about 5. One broadcast over the observations is also much faster than several steps with vectors in between: for the pairs of errors of chapter 23 about 30 microseconds instead of 240.

Stan does not normalize a prior with bounds, and `truncated` and `Uniform` do. That makes no difference when the bounds and the parameters of the prior are fixed numbers, as in the table. When they are estimated, it changes the posterior. Then the parameter gets a flat distribution with the bounds, and `@addlogprob!` adds the density without the normalization: the censored weights of chapter 18, the discriminations of the item-response model of chapter 19 and the scales of the voters in chapter 17.

Models that share their parameters can share the code: in chapter 17, `Xbeta ~ to_submodel(linear_predictor(predictors), false)` uses the parameters and priors of the model `linear_predictor` in three models. With `false` the names of the parameters stay as they are.

A variable of the notebook must not have the name of a parameter. Pluto reads `beta ~ Normal(0, 1)` inside a model as a use of the notebook's `beta`, so a cell such as `beta = Matrix(post)` gives a "Cyclic references" error in Pluto. Running the notebook as a script does not show it.
