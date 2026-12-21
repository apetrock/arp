use crate::math::{Extents, Scalar, Vec3};
use crate::morton::{Morton64, MortonEncode, MortonHasher, MortonKey, UnitCubeHasher};
use crate::pairwise::test_simplex_pair;
use crate::radix_tree::{
    get_nearest, get_nearest_best, get_neighbors, make_bvh, make_hash_with, RadixTreeNode,
    TreeResult, TreeView,
};
use crate::simplex::{calc_com, MassPoint, PermutedSimplexView, SimplexSet, SimplexView};

pub trait SpatialTree<const N: usize, S: Scalar = f64>: Send + Sync {
    fn update(&mut self, vertices: &[Vec3<S>], adjacency: &[usize]);
    fn len(&self) -> usize;
    fn is_empty(&self) -> bool {
        self.len() == 0
    }
    fn vertices(&self) -> &[Vec3<S>];
    fn adjacency(&self) -> &[usize];
    fn indices(&self) -> &[usize];
    fn internal_nodes(&self) -> &[RadixTreeNode];
    fn leaf_nodes(&self) -> &[RadixTreeNode];
    fn bvh(&self) -> &TreeResult<Extents<S>>;
    fn get_index(&self, sorted_id: usize) -> usize;
    fn leaf_simplex(&self, sorted_id: usize) -> [Vec3<S>; N];
    fn get_tuple_ids(&self, sorted_id: usize) -> [usize; N];
    fn get_com(&self, sorted_id: usize) -> Vec3<S>;
    fn tree_view(&self) -> TreeView<'_, S>;
    fn permuted_view(&self) -> PermutedSimplexView<'_, N, S>;
    fn find_nearest_with_dist<const NQ: usize>(&self, query: &[Vec3<S>; NQ]) -> Option<(usize, S)>;
    fn find_nearest<const NQ: usize>(&self, query: &[Vec3<S>; NQ]) -> Option<usize> {
        self.find_nearest_with_dist(query).map(|(id, _)| id)
    }
    fn find_neighbors<const NQ: usize>(&self, query: &[Vec3<S>; NQ], tol: S) -> Vec<usize>;
}

#[derive(Clone, Debug)]
pub struct BvhTree<const N: usize, S: Scalar = f64, M: MortonKey = Morton64> {
    pub indices: Vec<usize>,
    pub internal_nodes: Vec<RadixTreeNode>,
    pub leaf_nodes: Vec<RadixTreeNode>,
    pub bvh: TreeResult<Extents<S>>,
    pub vertices: Vec<Vec3<S>>,
    pub adjacency: Vec<usize>,
    pub coms: Vec<MassPoint<S>>,
    pub hashes: Vec<M>,
}

impl<const N: usize, S: Scalar, M: MortonKey> Default for BvhTree<N, S, M> {
    fn default() -> Self {
        Self::new()
    }
}

impl<const N: usize, S: Scalar, M: MortonKey> BvhTree<N, S, M> {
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
            hashes: Vec::new(),
        }
    }

    pub fn from_mesh_with_hasher<H: MortonHasher<S, M>>(
        vertices: &[Vec3<S>],
        adjacency: &[usize],
        hasher: &H,
    ) -> Self {
        let mut tree = Self::new();
        tree.update_with_hasher(vertices, adjacency, hasher);
        tree
    }

    pub fn update_with_hasher<H: MortonHasher<S, M>>(
        &mut self,
        vertices: &[Vec3<S>],
        adjacency: &[usize],
        hasher: &H,
    ) {
        self.vertices.clear();
        self.vertices.extend_from_slice(vertices);
        self.adjacency.clear();
        self.adjacency.extend_from_slice(adjacency);

        if self.adjacency.len() < N {
            self.indices.clear();
            self.internal_nodes.clear();
            self.leaf_nodes.clear();
            self.hashes.clear();
            self.coms.clear();
            self.bvh = TreeResult::default();
            return;
        }

        let n = self.adjacency.len() / N;
        let identity: Vec<usize> = (0..n).collect();
        let initial_view =
            PermutedSimplexView::<N, S>::new(&self.vertices, &self.adjacency, &identity);
        let (hashes, indices, internal_nodes, leaf_nodes) = make_hash_with(&initial_view, hasher);

        self.hashes = hashes;
        self.indices = indices;
        self.internal_nodes = internal_nodes;
        self.leaf_nodes = leaf_nodes;

        let perm_view =
            PermutedSimplexView::<N, S>::new(&self.vertices, &self.adjacency, &self.indices);
        self.bvh = make_bvh(&perm_view, &self.internal_nodes, &self.leaf_nodes);
        self.coms = calc_com(&perm_view);
    }

    pub fn from_mesh(vertices: &[Vec3<S>], adjacency: &[usize]) -> Self
    where
        M: MortonEncode<S>,
    {
        Self::from_mesh_with_hasher(vertices, adjacency, &UnitCubeHasher)
    }

    pub fn from_simplex_set(set: &SimplexSet<N, S>) -> Self
    where
        M: MortonEncode<S>,
    {
        Self::from_mesh(set.vertices(), set.adjacency())
    }

    pub fn hashes(&self) -> &[M] {
        &self.hashes
    }

    pub fn tree_view(&self) -> TreeView<'_, S> {
        TreeView::new(
            &self.indices,
            &self.internal_nodes,
            &self.leaf_nodes,
            Some(&self.bvh),
        )
    }

    pub fn permuted_view(&self) -> PermutedSimplexView<'_, N, S> {
        PermutedSimplexView::new(&self.vertices, &self.adjacency, &self.indices)
    }

    pub fn find_nearest_best<const NQ: usize>(&self, query: &[Vec3<S>; NQ]) -> Option<(usize, S)> {
        let view = self.permuted_view();
        get_nearest_best::<NQ, N, S, _>(
            query,
            &view,
            &self.internal_nodes,
            &self.leaf_nodes,
            &self.bvh,
            test_simplex_pair,
        )
    }

    pub fn query_nearest_with_dist<const NQ: usize>(
        &self,
        query: &[Vec3<S>; NQ],
    ) -> Option<(usize, S)> {
        let view = self.permuted_view();
        get_nearest::<NQ, N, S, _>(
            query,
            &view,
            &self.internal_nodes,
            &self.leaf_nodes,
            &self.bvh,
            test_simplex_pair,
        )
    }

    pub fn query_neighbors<const NQ: usize>(&self, query: &[Vec3<S>; NQ], tol: S) -> Vec<usize> {
        let view = self.permuted_view();
        get_neighbors::<NQ, N, S, _>(
            query,
            &view,
            &self.internal_nodes,
            &self.leaf_nodes,
            &self.bvh,
            tol,
            test_simplex_pair,
        )
    }
}

impl<const N: usize, S: Scalar, M: MortonEncode<S>> SpatialTree<N, S> for BvhTree<N, S, M> {
    fn update(&mut self, vertices: &[Vec3<S>], adjacency: &[usize]) {
        self.update_with_hasher(vertices, adjacency, &UnitCubeHasher);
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
        BvhTree::tree_view(self)
    }

    fn permuted_view(&self) -> PermutedSimplexView<'_, N, S> {
        BvhTree::permuted_view(self)
    }

    fn find_nearest_with_dist<const NQ: usize>(&self, query: &[Vec3<S>; NQ]) -> Option<(usize, S)> {
        self.query_nearest_with_dist(query)
    }

    fn find_neighbors<const NQ: usize>(&self, query: &[Vec3<S>; NQ], tol: S) -> Vec<usize> {
        self.query_neighbors(query, tol)
    }
}
