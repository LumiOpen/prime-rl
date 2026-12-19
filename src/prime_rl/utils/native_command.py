"""Launch Python children through the interpreter selected for the native run."""

import sys


def module_command(module, *arguments):
    return [sys.executable, "-m", module, *(str(argument) for argument in arguments)]
