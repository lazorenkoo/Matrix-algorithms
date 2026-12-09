"""Reproduce the two Lab 4 experiments from the repository root."""

import argparse
import csv
from pathlib import Path
from time import perf_counter

import numpy as np

from lab3.experiment import draw_structure, plt, stored_values
from lab4.hmatrix import (
    create_tree,
    generate_cubic_grid_matrix,
    hmatrix_mat_mult,
    hmatrix_vec_mult,
    reconstruct_matrix,
)


def plot_hmatrix_structure(root, path, title):
    fig, ax = plt.subplots(figsize=(6, 6), layout="constrained")
    draw_structure(ax, root)
    ax.set_title(title)
    fig.savefig(path, dpi=175)
    plt.close(fig)


def _measure(operation, repeats):
    operation()  # Warm up both Python and the numerical backend.
    elapsed = 0.0
    result = None
    for _ in range(repeats):
        result = None
        start = perf_counter()
        result = operation()
        elapsed += perf_counter() - start
    return result, elapsed / repeats


def _plot_timings(sizes, seconds, title, path):
    beta, log_alpha = np.polyfit(np.log(sizes), np.log(seconds), 1)
    alpha = np.exp(log_alpha)
    points = np.geomspace(sizes[0], sizes[-1], 200)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
    fig.suptitle(title)
    for ax, scale in zip(axes, ("linear", "log")):
        ax.set(xscale=scale, yscale=scale, xlabel="Rozmiar N", ylabel="Czas [s]",
               title="Skala liniowa" if scale == "linear" else "Skala log-log")
        ax.plot(points, alpha * points ** beta, label=f"Dopasowanie, β = {beta:.3f}")
        ax.scatter(sizes, seconds, label="Średnie pomiary", zorder=3)
        ax.grid(alpha=.25)
        ax.legend()
    fig.savefig(path, dpi=175)
    plt.close(fig)
    return float(alpha), float(beta)


def _write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def run(output, neighborhood, max_rank, threshold, seed, sides=(4, 8, 16)):
    sides = sorted(set(sides))
    if len(sides) < 2 or sides[0] < 2:
        raise ValueError("Choose at least two distinct grid sides, each at least 2.")
    output.mkdir(parents=True, exist_ok=True)
    rows = []
    for side in sides:
        k = side.bit_length() - 1 if side & (side - 1) == 0 else None
        sparse, dense = generate_cubic_grid_matrix(side, neighborhood, seed)
        size = sparse.shape[0]
        vector = np.random.default_rng(seed + (k if k is not None else side)).random(size)
        tree = create_tree(sparse, max_rank, threshold)
        print(f"N = {size}: Hx and H²", flush=True)
        vec_repeats, mat_repeats = 20, 5 if side < 16 else 2
        hx, vec_seconds = _measure(lambda: hmatrix_vec_mult(tree, vector), vec_repeats)
        vec_error = dense @ vector - hx
        vec_error_squared = float(vec_error @ vec_error)
        del dense
        squared, mat_seconds = _measure(
            lambda: hmatrix_mat_mult(tree, tree, max_rank, threshold), mat_repeats
        )
        # CSR gives the same reference A² while avoiding a dense cubic product.
        reference = sparse @ sparse
        mat_error = reconstruct_matrix(squared)
        mat_error_squared = 0.0
        for start in range(0, size, 128):
            stop = min(start + 128, size)
            difference = mat_error[start:stop] - reference[start:stop].toarray()
            flat = difference.ravel()
            mat_error_squared += float(flat @ flat)
        del mat_error
        rows.append(dict(k=k, L=side, N=size, neighborhood=neighborhood, max_rank=max_rank,
                         threshold=threshold, seed=seed, nnz=sparse.nnz,
                         stored_H=stored_values(tree), stored_H2=stored_values(squared),
                         vec_repeats=vec_repeats, mat_repeats=mat_repeats,
                         vec_seconds=vec_seconds, mat_seconds=mat_seconds,
                         vec_error_squared=vec_error_squared, mat_error_squared=mat_error_squared))
        _write_csv(output / "metrics.csv", rows)
        suffix = f"k{k}" if k is not None else f"L{side}"
        plot_hmatrix_structure(tree, output / f"H_{suffix}.png", f"H, L = {side}, N = {size}")
        plot_hmatrix_structure(squared, output / f"H2_{suffix}.png", f"H², L = {side}, N = {size}")
        print(f"  {vec_seconds:.6g} s / {mat_seconds:.6g} s, "
              f"errors² {vec_error_squared:.3g} / {mat_error_squared:.3g}", flush=True)

    fits = []
    for key, title in (("vec", "Mnożenie H przez wektor"), ("mat", "Mnożenie H przez H")):
        alpha, beta = _plot_timings(
            [row["N"] for row in rows], [row[f"{key}_seconds"] for row in rows],
            title, output / f"time_{key}.png"
        )
        fits.append(dict(operation=key, alpha=alpha, beta=beta))
        print(f"{key}: alpha = {alpha:.6g}, beta = {beta:.4f}", flush=True)
    _write_csv(output / "fits.csv", fits)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, help="Override the results directory")
    parser.add_argument("--neighborhood", choices=("7", "27", "both"), default="27")
    parser.add_argument("--sides", type=int, nargs="+", help="Grid side lengths L, with N = L³")
    parser.add_argument("--max-rank", type=int, default=4)
    parser.add_argument("--threshold", type=float, default=1e-8)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    both = args.neighborhood == "both"
    neighborhoods = (27, 7) if both else (int(args.neighborhood),)
    for neighborhood in neighborhoods:
        if both:
            output = (args.output or Path("lab4/results_extended")) / str(neighborhood)
        elif args.output:
            output = args.output
        elif args.sides:
            output = Path("lab4/results_extended") / str(neighborhood)
        else:
            output = Path("lab4/results" if neighborhood == 27 else "lab4/results_7")
        run(output, neighborhood, args.max_rank, args.threshold, args.seed, args.sides or (4, 8, 16))
