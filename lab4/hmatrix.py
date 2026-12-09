"""Quadtree compression and arithmetic on hierarchical matrices."""

from dataclasses import replace
from itertools import product

import numpy as np
from scipy.sparse import csr_matrix

from lab3.hmatrix import HMatrixNode, leading_svd, reconstruct


def generate_3d_grid_matrix(k, neighborhood=27, seed=0):
    """Return CSR and dense matrices for an L × L × L grid."""
    if k not in (2, 3, 4):
        raise ValueError("Choose k in {2, 3, 4} and neighborhood in {7, 27}.")
    return generate_cubic_grid_matrix(2 ** k, neighborhood, seed)


def generate_cubic_grid_matrix(side, neighborhood=27, seed=0):
    """Generate the same grid topology for any positive integer side length."""
    if not isinstance(side, (int, np.integer)) or side < 1 or neighborhood not in (7, 27):
        raise ValueError("Choose a positive integer side and neighborhood in {7, 27}.")
    size = side ** 3
    grid = np.arange(size).reshape((side,) * 3)
    rows, cols = [], []
    for offset in product((-1, 0, 1), repeat=3):
        if neighborhood == 7 and sum(map(abs, offset)) > 1:
            continue
        source = tuple(slice(max(0, -d), min(side, side - d)) for d in offset)
        target = tuple(slice(max(0, d), min(side, side + d)) for d in offset)
        rows.append(grid[source].ravel())
        cols.append(grid[target].ravel())
    rows, cols = np.concatenate(rows), np.concatenate(cols)
    values = 1 - np.random.default_rng(seed).random(rows.size)
    matrix = csr_matrix((values, (rows, cols)), shape=(size, size))
    return matrix, matrix.toarray()


def _quadrants(bounds):
    r0, r1, c0, c1 = bounds
    rm, cm = (r0 + r1) // 2, (c0 + c1) // 2
    return ((r0, rm, c0, cm), (r0, rm, cm, c1),
            (rm, r1, c0, cm), (rm, r1, cm, c1))


def _is_zero(node):
    return not node.children and node.left is None and node.dense is None


def _branch(bounds, children):
    children = tuple(children)
    return HMatrixNode(bounds) if all(map(_is_zero, children)) else HMatrixNode(bounds, children)


def create_tree(matrix, max_rank=4, sv_threshold=1e-8, b_min=4, svd_limit=64):
    """Use Lab 3's truncated SVD on small nonempty blocks of a CSR matrix."""
    if max_rank < 1 or b_min < 1 or svd_limit < b_min or not np.isfinite(sv_threshold) or sv_threshold < 0:
        raise ValueError("Invalid compression parameters.")
    matrix = csr_matrix(matrix, dtype=float, copy=True)
    matrix.eliminate_zeros()
    if not all(matrix.shape) or not np.isfinite(matrix.data).all():
        raise ValueError("Expected a nonempty finite matrix.")

    def build(block, bounds):
        if block.nnz == 0:
            return HMatrixNode(bounds)
        height, width = block.shape
        if min(block.shape) <= b_min:
            return HMatrixNode(bounds, dense=block.toarray())
        if max(block.shape) <= svd_limit:
            u, sigma, vt = leading_svd(block.toarray(), max_rank + 1)
            rank = int(np.count_nonzero(sigma > sv_threshold))
            if rank <= max_rank and rank * (height + width) < height * width:
                return _factor_leaf(bounds, u[:, :rank].copy(), sigma[:rank, None] * vt[:rank])

        rm, cm = height // 2, width // 2
        blocks = (block[:rm, :cm], block[:rm, cm:], block[rm:, :cm], block[rm:, cm:])
        return _branch(bounds, (build(child, box) for child, box in zip(blocks, _quadrants(bounds))))

    return build(matrix, (0, matrix.shape[0], 0, matrix.shape[1]))


def reconstruct_matrix(root):
    """Reconstruct each leaf using Lab 3 and write directly into the result."""
    matrix = np.zeros(root.shape)
    r0, _, c0, _ = root.bounds

    def fill(node):
        if node.children:
            for child in node.children:
                fill(child)
        elif not _is_zero(node):
            ra, rb, ca, cb = node.bounds
            matrix[ra - r0:rb - r0, ca - c0:cb - c0] = reconstruct(node)

    fill(root)
    return matrix


def hmatrix_vec_mult(node, vector):
    vector = np.asarray(vector, dtype=float)
    if vector.shape != (node.shape[1],):
        raise ValueError("Expected a vector matching the column count.")
    return _vec_mult(node, vector)


def _vec_mult(node, vector):
    if node.children:
        a11, a12, a21, a22 = node.children
        mid = a11.shape[1]
        x1, x2 = vector[:mid], vector[mid:]
        return np.concatenate((_vec_mult(a11, x1) + _vec_mult(a12, x2),
                               _vec_mult(a21, x1) + _vec_mult(a22, x2)))
    if node.dense is not None:
        return node.dense @ vector
    if node.left is not None:
        return node.left @ (node.right @ vector)
    return np.zeros(node.shape[0])


def recompress_low_rank(U, V, max_rank, sv_threshold):
    """Truncate the SVD of the QR core without materializing U @ V."""
    qu, ru = np.linalg.qr(U, mode="reduced")
    qv, rv = np.linalg.qr(V.T, mode="reduced")
    u, sigma, vt = np.linalg.svd(ru @ rv.T, full_matrices=False)
    rank = min(max_rank, int(np.count_nonzero(sigma > sv_threshold)))
    return (qu @ u[:, :rank]) * sigma[:rank], vt[:rank] @ qv.T


def _factor_leaf(bounds, left, right):
    if left.shape[1] == 0:
        return HMatrixNode(bounds)
    return HMatrixNode(bounds, left=left, right=right)


def _dense_leaf(bounds, matrix):
    return HMatrixNode(bounds, dense=matrix) if np.any(matrix) else HMatrixNode(bounds)


def split_leaf_into_children(node):
    """Form four leaf views, sharing the underlying arrays."""
    if node.children:
        raise ValueError("Expected a leaf.")
    r0, _, c0, _ = node.bounds
    children = []
    for bounds in _quadrants(node.bounds):
        ra, rb, ca, cb = bounds
        rows, cols = slice(ra - r0, rb - r0), slice(ca - c0, cb - c0)
        if ra == rb or ca == cb or _is_zero(node):
            child = HMatrixNode(bounds)
        elif node.dense is not None:
            child = HMatrixNode(bounds, dense=node.dense[rows, cols])
        else:
            child = _factor_leaf(bounds, node.left[rows], node.right[:, cols])
        children.append(child)
    return tuple(children)


def _children(node):
    return node.children or split_leaf_into_children(node)


def _copy_at(node, bounds):
    # Share unchanged factors. Arithmetic only reads its input arrays.
    if node.bounds == bounds or not node.children:
        return replace(node, bounds=bounds)
    children = tuple(_copy_at(child, box) for child, box in zip(node.children, _quadrants(bounds)))
    return replace(node, bounds=bounds, children=children)


def _leaf_values(node):
    return node.dense if node.dense is not None else node.left @ node.right


def hmatrix_add(A, B, max_rank, sv_threshold):
    if A.shape != B.shape:
        raise ValueError("Addition requires equal shapes.")
    if _is_zero(A):
        return _copy_at(B, A.bounds)
    if _is_zero(B):
        return replace(A)
    if A.children or B.children:
        return _branch(A.bounds, (hmatrix_add(a, b, max_rank, sv_threshold)
                                  for a, b in zip(_children(A), _children(B))))
    if A.dense is not None or B.dense is not None:
        return _dense_leaf(A.bounds, _leaf_values(A) + _leaf_values(B))
    left = np.concatenate((A.left, B.left), axis=1)
    right = np.concatenate((A.right, B.right), axis=0)
    return _factor_leaf(A.bounds, *recompress_low_rank(left, right, max_rank, sv_threshold))


def hmatrix_mat_mult(A, B, max_rank, sv_threshold):
    if A.shape[1] != B.shape[0]:
        raise ValueError("Inner dimensions must match.")
    bounds = A.bounds[:2] + B.bounds[2:]
    if _is_zero(A) or _is_zero(B):
        return HMatrixNode(bounds)
    if A.children or B.children:
        a, b = _children(A), _children(B)
        children = (
            hmatrix_add(hmatrix_mat_mult(a[2*i], b[j], max_rank, sv_threshold),
                        hmatrix_mat_mult(a[2*i + 1], b[2 + j], max_rank, sv_threshold),
                        max_rank, sv_threshold)
            for i, j in product(range(2), repeat=2)
        )
        return _branch(bounds, children)
    if A.dense is not None and B.dense is not None:
        return _dense_leaf(bounds, A.dense @ B.dense)
    if A.dense is not None:
        left, right = A.dense @ B.left, B.right
    elif B.dense is not None:
        left, right = A.left, A.right @ B.dense
    else:
        left, right = A.left @ (A.right @ B.left), B.right
    return _factor_leaf(bounds, *recompress_low_rank(left, right, max_rank, sv_threshold))
