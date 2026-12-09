"""Measure dense NumPy products on the grids from the Lab 4 experiment."""
import csv
from pathlib import Path

import numpy as np

from lab4.experiment import _measure
from lab4.hmatrix import generate_cubic_grid_matrix


def main():
    directory = Path("lab4/results_extended")
    results = []
    for neighborhood in (7, 27):
        with (directory / str(neighborhood) / "metrics.csv").open(newline="", encoding="utf-8") as file:
            experiments = list(csv.DictReader(file))
        for row in experiments:
            side, size, seed = (int(row[key]) for key in ("L", "N", "seed"))
            vector_seed = seed + (int(row["k"]) if row["k"] else side)
            vec_repeats, mat_repeats = (int(row[key]) for key in ("vec_repeats", "mat_repeats"))
            sparse, dense = generate_cubic_grid_matrix(side, neighborhood, seed)
            vector = np.random.default_rng(vector_seed).random(size)
            _, vec_seconds = _measure(lambda: dense @ vector, vec_repeats)
            squared, mat_seconds = _measure(lambda: dense @ dense, mat_repeats)
            if size == 64:
                np.testing.assert_allclose(squared, (sparse @ sparse).toarray(), atol=1e-12)
            del squared, dense, sparse
            assert np.isfinite(vec_seconds) and vec_seconds > 0
            assert np.isfinite(mat_seconds) and mat_seconds > 0
            results.append({
                "neighborhood": neighborhood, "L": side, "N": size, "seed": seed,
                "vec_repeats": vec_repeats, "mat_repeats": mat_repeats,
                "dense_vec_seconds": vec_seconds, "dense_mat_seconds": mat_seconds,
                "hierarchical_vec_seconds": row["vec_seconds"],
                "hierarchical_mat_seconds": row["mat_seconds"],
            })
            print(f"{neighborhood:2d} N={size:4d}: Ax={vec_seconds:.6g}s, A²={mat_seconds:.6g}s", flush=True)

    assert len(results) == 26 and len({(row["neighborhood"], row["N"]) for row in results}) == 26
    with (directory / "dense_comparison.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=results[0].keys())
        writer.writeheader()
        writer.writerows(results)


if __name__ == "__main__":
    main()
