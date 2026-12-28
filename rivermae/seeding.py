"""Fixed random seeds, so that running a script twice gives the same numbers."""

import random

import numpy as np


def seed_everything(seed: int) -> np.random.Generator:
    """Seed the global generators and return a local one.

    Our own code should use the returned generator. The global seeds are only
    there because some libraries draw from them without telling us.
    """
    random.seed(seed)
    np.random.seed(seed)
    return np.random.default_rng(seed)
