"""Small explicit toolchain installation CLI."""

import argparse

from ._build import install_stan, prepare_stan


def main():
    parser = argparse.ArgumentParser(prog="python -m pystan")
    parser.add_argument("command", choices=("install", "prepare"))
    parser.add_argument("--stan-home", help="Dedicated standalone Stan/Math source directory")
    parser.add_argument("--jobs", help="Positive integer or auto (default: environment/auto)")
    parser.add_argument(
        "--services",
        choices=(
            "all",
            "lazy",
            "density",
            "nuts",
            "nuts_unit",
            "nuts_dense",
            "fixed",
            "optimize",
            "variational",
            "laplace",
            "pathfinder",
        ),
        default=None,
    )
    parser.add_argument("--lto", action=argparse.BooleanOptionalAction, default=None)
    args = parser.parse_args()
    if args.jobs is not None and args.jobs != "auto":
        try:
            args.jobs = int(args.jobs)
            if args.jobs < 1:
                raise ValueError
        except ValueError:
            parser.error("--jobs must be a positive integer or auto")
    if args.command == "install":
        print(install_stan(args.stan_home, jobs=args.jobs, services=args.services, lto=args.lto))
    else:
        print(prepare_stan(args.stan_home, jobs=args.jobs, services=args.services, lto=args.lto)[0])


if __name__ == "__main__":
    main()
