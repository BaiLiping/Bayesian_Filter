"""Two tracks compete for a measurement. BP and PMB use different units."""

import numpy as np

from bayesian_filter.association import sum_product


def run():
    miss = np.array([0.2, 0.4])
    hit = np.array([[3.0], [4.0]])
    birth = np.array([0.15])
    clutter = np.array([0.45])

    # The unassigned measurement can originate from a new track or clutter.
    raw = sum_product(miss, hit, birth + clutter)
    scaled = sum_product(miss, hit / clutter, 1 + birth / clutter)
    np.testing.assert_allclose(raw.hit, scaled.hit)
    np.testing.assert_allclose(raw.unused, scaled.unused)

    probability_new = raw.unused * birth / (birth + clutter)
    return {
        "track 1": raw.hit[0, 0],
        "track 2": raw.hit[1, 0],
        "new target": probability_new[0],
        "clutter": raw.unused[0] - probability_new[0],
    }


if __name__ == "__main__":
    for label, probability in run().items():
        print(f"{label:12s}  {probability:.4f}")
