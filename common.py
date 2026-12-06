
import torch.nn as nn
from config import cfg


# -----------------------------------------------------------------------------
# Name: norm2d
# Type: Function
# Description: Selects BatchNorm2d or GroupNorm for BEV heads, keeping normalization stable when training with very small batches.
# -----------------------------------------------------------------------------
def norm2d(ch: int) -> nn.Module:

    ch = int(ch)
    if not bool(getattr(cfg.train, 'use_groupnorm_bev_heads', True)):
        return nn.BatchNorm2d(ch)
    groups = 32 if ch % 32 == 0 else 16 if ch % 16 == 0 else 8 if ch % 8 == 0 else 1
    return nn.GroupNorm(groups, ch)
