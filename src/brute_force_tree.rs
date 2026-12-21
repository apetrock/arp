use crate::bvh::SpatialTree;
use crate::math::{Extents, Scalar, Vec3};
use crate::pairwise::test_simplex_pair;
use crate::radix_tree::{RadixTreeNode, TreeResult, TreeView, UNULL};
use crate::ray::{
    ray_collect_within_tol, ray_slop_pierce_heap, ray_slop_pierce_nearest, Ray, RayHit,
};
use crate::simplex::{
    calc_com, calc_extents, MassPoint, PermutedSimplexView, SimplexSet, SimplexView,
};

#[derive(Clone, Debug)]
pub struct BruteForceTree<const N: usize, S: Scalar = f64> {
    pub indices: Vec<usize>,
    pub internal_nodes: Vec<RadixTreeNode>,
    pub leaf_nodes: Vec<RadixTreeNode>,
    pub bvh: TreeResult<Extents<S>>,
    pub vertices: Vec<Vec3<S>>,
    pub adjacency: Vec<usize>,
    pub coms: Vec<MassPoint<S>>,
}

impl<const N: usize, S: Scalar> Default for BruteForceTree<N, S> {
    fn default() -> Self {
        Self::new()
    }
}

impl<const N: usize, S: Scalar> BruteForceTree<N, S> {
    pub const N_SIMPLEX: usize = N;

    pub fn new() -> Self {
        assert!(N == 1 || N == 2 || N == 3, "N must be 1, 2, or 3");
        Self {
            indices: Vec::new(),
            internal_nodes: Vec::new(),
            leaf_nodes: Vec::new(),
            bvh: TreeResult::default(),
            vertices: Vec::new(),
            adjacency: Vec::new(),
            coms: Vec::new(),
        }
    }

    pub fn from_mesh(vertices: &[Vec3<S>], adjacency: &[usize]) -> Self {
        let mut tree = Self::new();
        tree.update(vertices, adjacency);
        tree
    }

    pub fn from_simplex_set(set: &SimplexSet<N, S>) -> Self {
        Self::from_mesh(set.vertices(), set.adjacency())
    }

    pub fn ray_pierce(&self, ray: &Ray<S>) -> Option<RayHit<S>> {
        if self.leaf_nodes.is_empty() {
            return None;
        }
        ray_slop_pierce_nearest::<N, S, _>(
            &self.tree_view(),
            &self.permuted_view(),
            ray,
            S::ZERO,
            None,
        )
    }

    pub fn ray_collect(&self, ray: &Ray<S>, tol: S) -> Vec<RayHit<S>> {
        if self.leaf_nodes.is_empty() {
            return Vec::new();
        }
        ray_collect_within_tol::<N, S, _>(&self.tree_view(), &self.permuted_view(), ray, tol)
    }

    pub fn ray_slop_pierce(&self, ray: &Ray<S>, slop: S) -> Vec<RayHit<S>> {
        if self.leaf_nodes.is_empty() {
            return Vec::new();
        }
        ray_slop_pierce_heap::<N, S, _>(&self.tree_view(), &self.permuted_view(), ray, slop)
    }
}

impl<const N: usize, S: Scalar> SpatialTree<N, S> for BruteForceTree<N, S> {
    fn update(&mut self, vertices: &[Vec3<S>], adjacency: &[usize]) {
        self.vertices.clear();
        self.vertices.extend_from_slice(vertices);
        self.adjacency.clear();
        self.adjacency.extend_from_slice(adjacency);
        self.internal_nodes.clear();

        let n = self.adjacency.len() / N;
        self.indices = (0..n).collect();
        self.leaf_nodes = (0..n)
            .map(|i| RadixTreeNode {
                start: i,
                end: i + 1,
                split: UNULL,
                parent: UNULL,
            })
            .collect();

        if n == 0 {
            self.bvh = TreeResult::default();
            self.coms.clear();
        } else {
            let perm_view =
                PermutedSimplexView::<N, S>::new(&self.vertices, &self.adjacency, &self.indices);
            self.bvh = TreeResult {
                leaf: calc_extents(&perm_view),
                internal: Vec::new(),
            };
            self.coms = calc_com(&perm_view);
        }
    }

    fn len(&self) -> usize {
        self.indices.len()
    }

    fn vertices(&self) -> &[Vec3<S>] {
        &self.vertices
    }

    fn adjacency(&self) -> &[usize] {
        &self.adjacency
    }

    fn indices(&self) -> &[usize] {
        &self.indices
    }

    fn internal_nodes(&self) -> &[RadixTreeNode] {
        &self.internal_nodes
    }

    fn leaf_nodes(&self) -> &[RadixTreeNode] {
        &self.leaf_nodes
    }

    fn bvh(&self) -> &TreeResult<Extents<S>> {
        &self.bvh
    }

    fn get_index(&self, sorted_id: usize) -> usize {
        self.indices[sorted_id]
    }

    fn leaf_simplex(&self, sorted_id: usize) -> [Vec3<S>; N] {
        self.permuted_view().get_simplex(sorted_id)
    }

    fn get_tuple_ids(&self, sorted_id: usize) -> [usize; N] {
        self.permuted_view().get_tuple_ids(sorted_id)
    }

    fn get_com(&self, sorted_id: usize) -> Vec3<S> {
        self.coms[sorted_id].com
    }

    fn tree_view(&self) -> TreeView<'_, S> {
        TreeView::new(&self.indices, &self.internal_nodes, &self.leaf_nodes, Some(&self.bvh))
    }

    fn permuted_view(&self) -> PermutedSimplexView<'_, N, S> {
        PermutedSimplexView::new(&self.vertices, &self.adjacency, &self.indices)
    }

    fn find_nearest_with_dist<const NQ: usize>(&self, query: &[Vec3<S>; NQ]) -> Option<(usize, S)> {
        if self.leaf_nodes.is_empty() {
            return None;
        }
        let view = self.permuted_view();
        let mut best_id = 0usize;
        let mut best_dist = S::INFINITY;
        for i in 0..view.len() {
            let d = test_simplex_pair(query, &view.get_simplex(i));
            if d < best_dist {
                best_dist = d;
                best_id = view.get_index(i);
            }
        }
        Some((best_id, best_dist))
    }

    fn find_neighbors<const NQ: usize>(&self, query: &[Vec3<S>; NQ], tol: S) -> Vec<usize> {
        if self.leaf_nodes.is_empty() {
            return Vec::new();
        }
        let view = self.permuted_view();
        let mut out = Vec::new();
        for i in 0..view.len() {
            if test_simplex_pair(query, &view.get_simplex(i)) < tol {
                out.push(view.get_index(i));
            }
        }
        out
    }
}
