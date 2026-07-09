"""Global seed fixture for reproducibility across torch, numpy, random."""
from __future__ import annotations

import logging
import random

log = logging.getLogger(__name__)


def set_seed(seed: int) -> None:
    """Fix seeds for random, numpy (if installed), and torch (if CUDA available)."""
    random.seed(seed)
    log.debug("seed=%d (random)", seed)

    try:
        import numpy as np

        np.random.seed(seed)
        log.debug("seed=%d (numpy)", seed)
    except ImportError:
        pass

    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        log.debug("seed=%d (torch)", seed)
    except ImportError:
        pass
