# SPDX-License-Identifier: BSD-3-Clause
"""MXFP8 training format shared by dense and grouped projections."""

import torch

MXFP8_FORMAT = "E4M3"
MXFP8_DTYPE = torch.float8_e4m3fn
MXFP8_BLOCK_SIZE = 32
