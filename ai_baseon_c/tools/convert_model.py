"""Select a model reader before importing its framework."""

import sys


def main(argv=None) -> int:
    """Dispatch prequantized files independently of the PyTorch installation."""
    args = list(sys.argv[1:] if argv is None else argv)
    if args[:1] == ["--lite-int8"]:
        from model_converter.lite_int8 import main as lite_main

        return lite_main(args[1:])

    from model_converter.cli import main as cli_main

    return cli_main(args)


if __name__ == "__main__":
    raise SystemExit(main())
