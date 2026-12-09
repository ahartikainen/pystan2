data {
  int<lower=1> N;
}
generated quantities {
  real mu = normal_rng(0, 1);
  vector[N] y_rep;
  for (n in 1:N) {
    y_rep[n] = normal_rng(mu, 1);
  }
}
