use crate::bvh::SpatialTree;
use crate::math::{Extents, Scalar, Vec3};
use crate::pairwise::test_simplex_pair;
use crate::radix_tree::{
    get_nearest, get_neighbors, make_bvh, RadixTreeNode, TreeResult, TreeView, UNULL,
};
use crate::simplex::{calc_com, MassPoint, PermutedSimplexView, SimplexSet, SimplexView};

pub fn aabb_split<S: Scalar>(
    s: usize,
    e: usize,
    order: &mut [usize],
    centroids: &[Vec3<S>],
) -> usize {
    let mut lo = centroids[order[s]];
    let mut hi = lo;
    for &idx in &order[(s + 1)..=e] {
        let c = centroids[idx];
        lo = lo.min(c);
        hi = hi.max(c);
    }
    let d = hi - lo;
    let mut axis = if d[1] > d[0] { 1 } else { 0 };
    if d[2] > d[axis] {
        axis = 2;
    }

    let mid = s + (e - s) / 2;
    order[s..=e].select_nth_unstable_by(mid - s, |&a, &b| {
        centroids[a][axis]
            .total_cmp(&centroids[b][axis])
            .then_with(|| a.cmp(&b))
    });
    mid
}

pub fn build_aabb_radix<S: Scalar>(
    centroids: &[Vec3<S>],
) -> (Vec<usize>, Vec<RadixTreeNode>, Vec<RadixTreeNode>) {
    let n = centroids.len();
    let mut order: Vec<usize> = (0..n).collect();
    if n == 0 {
        return (order, Vec::new(), Vec::new());
    }

    let mut leaf = Vec::with_capacity(n);
    for i in 0..n {
        leaf.push(RadixTreeNode {
            start: i,
            end: i + 1,
            split: UNULL,
            parent: UNULL,
        });
    }
    if n == 1 {
        return (order, Vec::new(), leaf);
    }

    let mut internal = vec![RadixTreeNode::default(); n - 1];
    struct Frame {
        s: usize,
        e: usize,
        id: usize,
        parent: usize,
    }
    let mut stack = Vec::with_capacity(64);
    stack.push(Frame {
        s: 0,
        e: n - 1,
        id: 0,
        parent: UNULL,
    });

    while let Some(f) = stack.pop() {
        let m = aabb_split(f.s, f.e, &mut order, centroids);
        internal[f.id].start = f.s;
        internal[f.id].end = f.e;
        internal[f.id].split = m;
        internal[f.id].parent = f.parent;

        if m == f.s {
            leaf[f.s].parent = f.id;
        } else {
            stack.push(Frame {
                s: f.s,
                e: m,
                id: m,
                parent: f.id,
            });
        }

        if m + 1 == f.e {
            leaf[f.e].parent = f.id;
        } else {
            stack.push(Frame {
                s: m + 1,
                e: f.e,
                id: m + 1,
                parent: f.id,
            });
        }
    }

    (order, internal, leaf)
}

#[derive(Clone, Debug)]
pub struct AabbTree<const N: usize, S: Scalar = f64> {
    pub indices: Vec<usize>,
    pub internal_nodes: Vec<RadixTreeNode>,
    pub leaf_nodes: Vec<RadixTreeNode>,
    pub bvh: TreeResult<Extents<S>>,
    pub vertices: Vec<Vec3<S>>,
    pub adjacency: Vec<usize>,
    pub coms: Vec<MassPoint<S>>,
}

impl<const N: usize, S: Scalar> Default for AabbTree<N, S> {
    fn default() -> Self {
        Self::new()
    }
}

impl<const N: usize, S: Scalar> AabbTree<N, S> {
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

    fn simplex_centroids(&self) -> Vec<Vec3<S>> {
        let n = self.adjacency.len() / N;
        let identity: Vec<usize> = (0..n).collect();
        let view = PermutedSimplexView::<N, S>::new(&self.vertices, &self.adjacency, &identity);
        let inv_n = S::ONE / S::from_f64(N as f64);
        let mut cents = Vec::with_capacity(n);
        for i in 0..n {
            let s = view.get_simplex(i);
            let mut sum = Vec3::ZERO;
            for &p in &s {
                sum += p;
            }
            cents.push(sum * inv_n);
        }
        cents
    }
}

impl<const N: usize, S: Scalar> SpatialTree<N, S> for AabbTree<N, S> {
    fn update(&mut self, vertices: &[Vec3<S>], adjacency: &[usize]) {
        self.vertices.clear();
        self.vertices.extend_from_slice(vertices);
        self.adjacency.clear();
        self.adjacency.extend_from_slice(adjacency);

        if self.adjacency.len() < N {
            self.indices.clear();
            self.internal_nodes.clear();
            self.leaf_nodes.clear();
            self.coms.clear();
            self.bvh = TreeResult::default();
            return;
        }

        let centroids = self.simplex_centroids();
        let (indices, internal_nodes, leaf_nodes) = build_aabb_radix(&centroids);
        self.indices = indices;
        self.internal_nodes = internal_nodes;
        self.leaf_nodes = leaf_nodes;

        let perm_view =
            PermutedSimplexView::<N, S>::new(&self.vertices, &self.adjacency, &self.indices);
        self.bvh = make_bvh(&perm_view, &self.internal_nodes, &self.leaf_nodes);
        self.coms = calc_com(&perm_view);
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

    fn find_neighbors<const NQ: usize>(&self, query: &[Vec3<S>; NQ], tol: S) -> Vec<usize> {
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
