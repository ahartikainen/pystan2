"""Synthetic draw access benchmark, not a sampler benchmark.

Run from an installed checkout: python benchmarks/access.py --draws 10000 --chains 4
"""
import argparse
import time

import numpy as np

from pystan.fit import NUTS_COLUMNS, StanFit, _Layout


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--draws', type=int, default=10000)
    parser.add_argument('--chains', type=int, default=4)
    parser.add_argument('--variables', type=int, default=100)
    parser.add_argument('--repeat', type=int, default=20)
    args = parser.parse_args()
    layout = _Layout(['x'], [(args.variables,)],
                     [f'x.{i+1}' for i in range(args.variables)], NUTS_COLUMNS)
    raw = np.empty((args.draws, args.chains, len(layout.columns)), order='F')
    raw.fill(1.)
    fit = StanFit(raw, layout)
    print(f'Buffer: {raw.nbytes / 1e6:.1f} MB')
    for name, function in [('raw', fit.draws), ('structured', lambda: fit.stan_variable('x')),
                           ('concatenated', lambda: fit.draws(concat_chains=True)),
                           ('legacy permuted', lambda: fit['x'])]:
        start = time.perf_counter()
        for _ in range(args.repeat):
            value = function()
        duration = (time.perf_counter() - start) / args.repeat
        print(f'{name:20s} {duration*1e3:10.4f} ms  shares_memory={np.shares_memory(raw, value)}')


if __name__ == '__main__':
    main()
