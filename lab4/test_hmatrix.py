import unittest

import numpy as np

from lab3.hmatrix import HMatrixNode
from lab4.hmatrix import (
    create_tree,
    generate_3d_grid_matrix,
    hmatrix_add,
    hmatrix_mat_mult,
    hmatrix_vec_mult,
    recompress_low_rank,
    reconstruct_matrix,
    split_leaf_into_children,
)


class HierarchicalArithmeticTests(unittest.TestCase):
    def test_grid_connectivity(self):
        for neighborhood, corner, interior in ((7, 4, 7), (27, 8, 27)):
            sparse, dense = generate_3d_grid_matrix(2, neighborhood)
            self.assertEqual(sparse.shape, (64, 64))
            self.assertEqual(sparse[0].nnz, corner)
            self.assertEqual(sparse[21].nnz, interior)
            expected = {0, 1, 4, 16} if neighborhood == 7 else {0, 1, 4, 5, 16, 17, 20, 21}
            self.assertEqual(set(sparse[0].indices), expected)
            self.assertTrue(np.all((sparse.data > 0) & (sparse.data <= 1)))
            np.testing.assert_array_equal(sparse.toarray(), dense)

    def test_square_and_vector_against_dense_reference(self):
        for neighborhood in (7, 27):
            sparse, dense = generate_3d_grid_matrix(2, neighborhood)
            tree = create_tree(sparse)
            x = np.arange(64) / 64
            hx = hmatrix_vec_mult(tree, x)
            np.testing.assert_allclose(hx, dense @ x, atol=1e-8)
            np.testing.assert_allclose(hx, reconstruct_matrix(tree) @ x, atol=1e-12)
            squared = hmatrix_mat_mult(tree, tree, 4, 1e-8)
            np.testing.assert_allclose(reconstruct_matrix(squared), dense @ dense, atol=1e-8)

    def test_split_factors_use_views_with_offset_bounds(self):
        u, v = np.ones((5, 1)), np.arange(7.).reshape(1, 7)
        node = HMatrixNode((4, 9, 8, 15), left=u, right=v)
        children = split_leaf_into_children(node)
        self.assertEqual([x.shape for x in children], [(2, 3), (2, 4), (3, 3), (3, 4)])
        self.assertTrue(all(np.shares_memory(x.left, u) and np.shares_memory(x.right, v)
                            for x in children))
        np.testing.assert_array_equal(reconstruct_matrix(HMatrixNode(node.bounds, children)), u @ v)

    def test_recompress_truncates_to_rank_and_threshold(self):
        u, v = recompress_low_rank(np.diag([8., 4., 1.]), np.eye(3), 1, 2)
        self.assertEqual(u.shape, (3, 1))
        np.testing.assert_allclose(u @ v, np.diag([8., 0., 0.]))
        u, v = recompress_low_rank(np.diag([8., 4., 1.]), np.eye(3), 3, 2)
        np.testing.assert_allclose(u @ v, np.diag([8., 4., 0.]))
        u, v = recompress_low_rank(np.ones((2, 5)), np.ones((5, 3)), 5, 1e-12)
        np.testing.assert_allclose(u @ v, np.full((2, 3), 5.))

    def test_mixed_depth_and_leaf_types(self):
        rng = np.random.default_rng(42)
        a = rng.normal(size=(5, 7))
        b = rng.normal(size=(7, 3))
        a_tree = create_tree(a, max_rank=1, sv_threshold=0, b_min=1)
        b_leaf = HMatrixNode((0, 7, 0, 3), left=b, right=np.eye(3))
        np.testing.assert_allclose(
            reconstruct_matrix(hmatrix_mat_mult(a_tree, b_leaf, 7, 1e-12)), a @ b, atol=1e-12
        )
        np.testing.assert_allclose(
            reconstruct_matrix(hmatrix_mat_mult(b_leaf, create_tree(a.T[:3]), 7, 1e-12)),
            b @ a.T[:3], atol=1e-12
        )
        other = HMatrixNode(a_tree.bounds, left=a, right=np.eye(7))
        np.testing.assert_allclose(
            reconstruct_matrix(hmatrix_add(a_tree, other, 7, 1e-12)), 2 * a, atol=1e-12
        )
        leaf = HMatrixNode((0, 3, 0, 1), left=np.ones((3, 1)), right=np.ones((1, 1)))
        np.testing.assert_allclose(
            reconstruct_matrix(hmatrix_mat_mult(a_tree, hmatrix_mat_mult(
                b_leaf, leaf, 7, 1e-12), 7, 1e-12)),
            a @ b @ np.ones((3, 1)), atol=1e-12
        )

    def test_low_rank_add_and_multiply(self):
        u = np.eye(6)[:, :1]
        a = HMatrixNode((0, 6, 0, 6), left=u, right=2*u.T)
        b = HMatrixNode(a.bounds, left=u, right=3*u.T)
        c = hmatrix_add(a, b, 1, 1e-12)
        np.testing.assert_allclose(reconstruct_matrix(c), 5*u @ u.T)
        np.testing.assert_allclose(reconstruct_matrix(hmatrix_mat_mult(a, b, 1, 1e-12)), 6*u @ u.T)
        zero = HMatrixNode(a.bounds)
        result = hmatrix_add(zero, a, 1, 1e-12)
        self.assertIsNot(result, a)
        np.testing.assert_array_equal(reconstruct_matrix(result), reconstruct_matrix(a))
        np.testing.assert_array_equal(reconstruct_matrix(hmatrix_mat_mult(a, zero, 1, 1e-12)), 0)


if __name__ == "__main__":
    unittest.main()
