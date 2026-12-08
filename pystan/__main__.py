"""Small explicit toolchain installation CLI."""

import argparse

from ._build import install_stan, prepare_stan


def main():
    parser = argparse.ArgumentParser(prog="python -m pystan")
    parser.add_argument("command", choices=("install", "prepare"))
    parser.add_argument("--stan-home", help="Dedicated CmdStan source directory")
    parser.add_argument("--jobs", type=int, default=2)
    parser.add_argument(
        "--services",
        choices=(
            "all",
            "lazy",
            "density",
            "nuts",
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
    if args.command == "install":
        print(install_stan(args.stan_home, jobs=args.jobs, services=args.services, lto=args.lto))
    else:
        print(prepare_stan(args.stan_home, jobs=args.jobs, services=args.services, lto=args.lto)[0])


if __name__ == "__main__":
    main()
