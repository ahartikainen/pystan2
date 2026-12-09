data {
  int<lower=1> N;
  vector[N] x;
  vector[N] y;
  int<lower=1> N_new;
  vector[N_new] x_new;
}
parameters {
  real alpha;
  real beta;
  real<lower=0> sigma;
}
model {
  alpha ~ normal(0, 2);
  beta ~ normal(0, 2);
  sigma ~ normal(0, 1);
  y ~ normal(alpha + beta * x, sigma);
}
generated quantities {
  vector[N] log_lik;
  vector[N] y_rep;
  vector[N_new] mean_pred = alpha + beta * x_new;
  vector[N_new] y_pred;
  for (n in 1:N) {
    log_lik[n] = normal_lpdf(y[n] | alpha + beta * x[n], sigma);
    y_rep[n] = normal_rng(alpha + beta * x[n], sigma);
  }
  for (n in 1:N_new) {
    y_pred[n] = normal_rng(mean_pred[n], sigma);
  }
}
