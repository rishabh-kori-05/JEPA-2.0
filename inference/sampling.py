"""Small, deterministic helpers for selecting evaluation rows."""

import numpy as np


def sample_valid_indices(rng, valid_indices, num_eval: int) -> np.ndarray:
    """Choose distinct positions from the complete set of valid row indices."""
    valid_indices = np.asarray(valid_indices)
    if valid_indices.size < num_eval:
        raise ValueError(
            "Not enough valid starting points for evaluation: "
            f"{valid_indices.size} < {num_eval}"
        )
    selected_positions = rng.choice(
        valid_indices.size, size=num_eval, replace=False
    )
    return np.sort(valid_indices[selected_positions])
