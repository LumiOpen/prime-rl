"""Tiny two-process CPU DTensor/DCP producer for the local audit test."""

from pathlib import Path
import sys

import torch.distributed as dist

from test_audit_tensors import fixture


dist.init_process_group("gloo")
try:
    fixture(Path(sys.argv[1]), distributed=True, sharded=True)
finally:
    dist.destroy_process_group()
