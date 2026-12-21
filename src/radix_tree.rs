use crate::math::{Extents, Scalar, Vec3};
use crate::morton::{make_hash_3d_with, MortonEncode, MortonHasher, MortonKey, UnitCubeHasher};
use crate::simplex::{calc_com, calc_extents, MassPoint, SimplexView};
use std::cmp::Ordering;
use std::collections::{BinaryHeap, VecDeque};

pub const UNULL: usize = usize::MAX;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RadixTreeNode {
    pub start: usize,
    pub end: usize,
    pub split: usize,
    pub parent: usize,
}

impl Default for RadixTreeNode {
    fn default() -> Self {
        Self {
            start: UNULL,
            end: UNULL,
            split: UNULL,
            parent: UNULL,
        }
    }
}

impl RadixTreeNode {
    #[inline]
    pub fn has_leaves(&self) -> bool {
        self.split == self.start || self.split + 1 == self.end
    }

    #[inline]
    pub fn both_leaves(&self) -> bool {
        self.split == self.start && self.split + 1 == self.end
    }

    #[inline]
    pub fn left_leaf(&self) -> bool {
        self.split == self.start
    }

    #[inline]
    pub fn right_leaf(&self) -> bool {
        self.split + 1 == self.end
    }
}

#[inline]
pub fn has_leaves(node: &RadixTreeNode) -> bool {
    node.has_leaves()
}

#[inline]
pub fn both_leaves(node: &RadixTreeNode) -> bool {
    node.both_leaves()
}

#[inline]
pub fn left_leaf(node: &RadixTreeNode) -> bool {
    node.left_leaf()
}

#[inline]
pub fn right_leaf(node: &RadixTreeNode) -> bool {
    node.right_leaf()
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct TreeResult<LeafT, NodeT = LeafT> {
    pub leaf: Vec<LeafT>,
    pub internal: Vec<NodeT>,
}

pub type NodeResult = TreeResult<RadixTreeNode>;

#[derive(Clone, Copy, Debug)]
pub struct TreeView<'a, S: Scalar = f64> {
    pub indices: &'a [usize],
    pub internal: &'a [RadixTreeNode],
    pub leaf: &'a [RadixTreeNode],
    pub bvh: Option<&'a TreeResult<Extents<S>>>,
}

impl<'a, S: Scalar> TreeView<'a, S> {
    pub fn new(
        indices: &'a [usize],
        internal: &'a [RadixTreeNode],
        leaf: &'a [RadixTreeNode],
        bvh: Option<&'a TreeResult<Extents<S>>>,
    ) -> Self {
        Self {
            indices,
            internal,
            leaf,
            bvh,
        }
    }

    pub fn leaf_count(&self) -> usize {
        self.leaf.len()
    }

    pub fn internal_count(&self) -> usize {
        self.internal.len()
    }

    pub fn is_empty(&self) -> bool {
        self.leaf.is_empty()
    }

    pub fn leaf_parent(&self, leaf_id: usize) -> usize {
        self.leaf[leaf_id].parent
    }

    pub fn internal_parent(&self, node_id: usize) -> usize {
        self.internal[node_id].parent
    }

    pub fn index(&self, sorted_leaf_id: usize) -> usize {
        self.indices[sorted_leaf_id]
    }

    pub fn has_bbox(&self) -> bool {
        self.bvh.is_some()
    }

    pub fn leaf_bbox(&self, leaf_id: usize) -> &Extents<S> {
        &self.bvh.expect("TreeView has no bbox").leaf[leaf_id]
    }

    pub fn internal_bbox(&self, node_id: usize) -> &Extents<S> {
        &self.bvh.expect("TreeView has no bbox").internal[node_id]
    }
}

#[inline]
pub fn clz_at<M: MortonKey>(i: isize, j: isize, hashes: &[M]) -> i32 {
    if j < 0 || j >= hashes.len() as isize {
        return -1;
    }
    let diff = hashes[i as usize].xor(&hashes[j as usize]);
    if diff.is_zero() {
        M::TOTAL_BITS as i32
    } else {
        diff.clz() as i32
    }
}

pub fn find_split<M: MortonKey>(start: usize, end: usize, hashes: &[M]) -> usize {
    let common_prefix_dist = clz_at(start as isize, end as isize, hashes);
    let mut split = start;
    let mut step = end - start;
    while step > 1 {
        step = (step + 1) >> 1;
        let new_split = split + step;
        if new_split < end
            && clz_at(start as isize, new_split as isize, hashes) > common_prefix_dist
        {
            split = new_split;
        }
    }
    split
}

pub fn find_range<M: MortonKey>(i: usize, hashes: &[M]) -> (usize, usize) {
    let ii = i as isize;
    let dir: isize = if (clz_at(ii, ii + 1, hashes) - clz_at(ii, ii - 1, hashes)) > 0 {
        1
    } else {
        -1
    };
    let sig_min = clz_at(ii, ii - dir, hashes);

    let mut lmax: isize = 2;
    while clz_at(ii, ii + lmax * dir, hashes) > sig_min {
        lmax *= 2;
    }

    let mut l: isize = 0;
    let mut t = lmax;
    while t >= 1 {
        t >>= 1;
        if clz_at(ii, ii + (l + t) * dir, hashes) > sig_min {
            l += t;
        }
    }
    let j = (ii + l * dir) as usize;
    if dir < 0 {
        (j, i)
    } else {
        (i, j)
    }
}

pub fn build_tree<M: MortonKey>(hashes: &[M]) -> NodeResult {
    let n = hashes.len();
    if n == 0 {
        return NodeResult::default();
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
        return NodeResult {
            leaf,
            internal: Vec::new(),
        };
    }

    let mut internal = vec![RadixTreeNode::default(); n - 1];
    for i in 0..(n - 1) {
        let (start, end) = find_range(i, hashes);
        let split = find_split(start, end, hashes);

        internal[i].start = start;
        internal[i].end = end;
        internal[i].split = split;

        if split == start {
            leaf[start].parent = i;
        } else {
            internal[split].parent = i;
        }

        if split + 1 == end {
            leaf[end].parent = i;
        } else {
            internal[split + 1].parent = i;
        }
    }

    NodeResult { leaf, internal }
}

pub fn traverse_dfs<FN, FL, FC>(
    internal_nodes: &[RadixTreeNode],
    leaf_nodes: &[RadixTreeNode],
    mut process_node: FN,
    mut process_leaf: FL,
    mut should_continue: FC,
) where
    FN: FnMut(usize, &RadixTreeNode),
    FL: FnMut(usize, usize, &RadixTreeNode),
    FC: FnMut(usize, &RadixTreeNode) -> bool,
{
    if internal_nodes.is_empty() {
        return;
    }
    let mut stack = Vec::with_capacity(64);
    stack.push(0usize);

    while let Some(cid) = stack.pop() {
        let cnode = &internal_nodes[cid];
        if cnode.split == UNULL {
            continue;
        }
        process_node(cid, cnode);
        if should_continue(cid, cnode) {
            if cnode.left_leaf() {
                process_leaf(cid, cnode.start, &leaf_nodes[cnode.start]);
            } else {
                stack.push(cnode.split);
            }
            if cnode.right_leaf() {
                process_leaf(cid, cnode.end, &leaf_nodes[cnode.end]);
            } else {
                stack.push(cnode.split + 1);
            }
        }
    }
}

pub fn traverse_bfs<FN, FL, FC>(
    internal_nodes: &[RadixTreeNode],
    leaf_nodes: &[RadixTreeNode],
    mut process_node: FN,
    mut process_leaf: FL,
    mut should_continue: FC,
) where
    FN: FnMut(usize, &RadixTreeNode),
    FL: FnMut(usize, usize, &RadixTreeNode),
    FC: FnMut(usize, &RadixTreeNode) -> bool,
{
    if internal_nodes.is_empty() {
        return;
    }
    let mut queue = VecDeque::with_capacity(64);
    queue.push_back(0usize);

    while let Some(cid) = queue.pop_front() {
        let cnode = &internal_nodes[cid];
        if cnode.split == UNULL {
            continue;
        }
        process_node(cid, cnode);
        if should_continue(cid, cnode) {
            if cnode.left_leaf() {
                process_leaf(cid, cnode.start, &leaf_nodes[cnode.start]);
            } else {
                queue.push_back(cnode.split);
            }
            if cnode.right_leaf() {
                process_leaf(cid, cnode.end, &leaf_nodes[cnode.end]);
            } else {
                queue.push_back(cnode.split + 1);
            }
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
struct MinHeapEntry<S: Scalar>(S, usize);

impl<S: Scalar> Eq for MinHeapEntry<S> {}

impl<S: Scalar> PartialOrd for MinHeapEntry<S> {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl<S: Scalar> Ord for MinHeapEntry<S> {
    fn cmp(&self, other: &Self) -> Ordering {
        other.0.total_cmp(&self.0).then_with(|| other.1.cmp(&self.1))
    }
}

pub fn traverse_best<S: Scalar, FN, FL, FP>(
    internal_nodes: &[RadixTreeNode],
    leaf_nodes: &[RadixTreeNode],
    mut process_node: FN,
    mut process_leaf: FL,
    mut compute_priority: FP,
) where
    FN: FnMut(usize, &RadixTreeNode),
    FL: FnMut(usize, usize, &RadixTreeNode),
    FP: FnMut(usize, &RadixTreeNode) -> S,
{
    if internal_nodes.is_empty() {
        return;
    }
    let mut pq = BinaryHeap::new();
    pq.push(MinHeapEntry(S::ZERO, 0));
    let mut visited = vec![false; internal_nodes.len()];

    while let Some(MinHeapEntry(_, cid)) = pq.pop() {
        if visited[cid] {
            continue;
        }
        visited[cid] = true;
        let cnode = &internal_nodes[cid];
        if cnode.split == UNULL {
            continue;
        }
        process_node(cid, cnode);

        if cnode.left_leaf() {
            process_leaf(cid, cnode.start, &leaf_nodes[cnode.start]);
        } else {
            let child = cnode.split;
            let p = compute_priority(child, &internal_nodes[child]);
            if p >= S::ZERO {
                pq.push(MinHeapEntry(p, child));
            }
        }
        if cnode.right_leaf() {
            process_leaf(cid, cnode.end, &leaf_nodes[cnode.end]);
        } else {
            let child = cnode.split + 1;
            let p = compute_priority(child, &internal_nodes[child]);
            if p >= S::ZERO {
                pq.push(MinHeapEntry(p, child));
            }
        }
    }
}

pub fn build_pyramid<Q0, Q1: Clone>(
    leaf_data: &[Q0],
    internal_nodes: &[RadixTreeNode],
    leaf_nodes: &[RadixTreeNode],
    leaf_map: impl Fn(&Q0, &Q1) -> Q1,
    node_reduce: impl Fn(&Q1, &Q1) -> Q1,
    identity: Q1,
) -> Vec<Q1> {
    if leaf_data.is_empty() || internal_nodes.is_empty() {
        return Vec::new();
    }
    let mut internal_reduce = vec![identity.clone(); internal_nodes.len()];
    for (i, item) in leaf_data.iter().enumerate() {
        let mapped = leaf_map(item, &identity);
        let mut depth = 0usize;
        let mut parent = leaf_nodes[i].parent;
        while depth < 64 && parent != UNULL {
            internal_reduce[parent] = node_reduce(&mapped, &internal_reduce[parent]);
            parent = internal_nodes[parent].parent;
            depth += 1;
        }
    }
    internal_reduce
}

pub fn build_pyramid_same<Q: Clone>(
    leaf_data: &[Q],
    internal_nodes: &[RadixTreeNode],
    leaf_nodes: &[RadixTreeNode],
    reduce_fn: impl Fn(&Q, &Q) -> Q,
    identity: Q,
) -> Vec<Q> {
    build_pyramid(
        leaf_data,
        internal_nodes,
        leaf_nodes,
        &reduce_fn,
        &reduce_fn,
        identity,
    )
}

pub fn build_pyramid_view<S: Scalar, Q0, Q1: Clone>(
    view: &TreeView<'_, S>,
    leaf_data: &[Q0],
    leaf_map: impl Fn(&Q0, &Q1) -> Q1,
    node_reduce: impl Fn(&Q1, &Q1) -> Q1,
    identity: Q1,
) -> Vec<Q1> {
    build_pyramid(
        leaf_data,
        view.internal,
        view.leaf,
        leaf_map,
        node_reduce,
        identity,
    )
}

pub fn make_hash_tree_with<S: Scalar, M: MortonKey, H: MortonHasher<S, M>>(
    points: &[Vec3<S>],
    hasher: &H,
) -> (Vec<M>, Vec<usize>, Vec<RadixTreeNode>, Vec<RadixTreeNode>) {
    let (hashes, indices) = make_hash_3d_with(points, hasher);
    if hashes.is_empty() {
        return (Vec::new(), Vec::new(), Vec::new(), Vec::new());
    }
    let NodeResult { leaf, internal } = build_tree(&hashes);
    (hashes, indices, internal, leaf)
}

pub fn make_hash_tree<S: Scalar, M: MortonEncode<S>>(
    points: &[Vec3<S>],
) -> (Vec<M>, Vec<usize>, Vec<RadixTreeNode>, Vec<RadixTreeNode>) {
    make_hash_tree_with(points, &UnitCubeHasher)
}

pub fn make_hash_with<const N: usize, S: Scalar, M: MortonKey, V: SimplexView<N, S>, H: MortonHasher<S, M>>(
    view: &V,
    hasher: &H,
) -> (Vec<M>, Vec<usize>, Vec<RadixTreeNode>, Vec<RadixTreeNode>) {
    let coms = calc_com(view);
    let points: Vec<Vec3<S>> = coms.into_iter().map(|mp| mp.com).collect();
    make_hash_tree_with(&points, hasher)
}

pub fn make_hash<const N: usize, S: Scalar, M: MortonEncode<S>, V: SimplexView<N, S>>(
    view: &V,
) -> (Vec<M>, Vec<usize>, Vec<RadixTreeNode>, Vec<RadixTreeNode>) {
    make_hash_with(view, &UnitCubeHasher)
}

pub fn make_bvh<const N: usize, S: Scalar, V: SimplexView<N, S>>(
    view: &V,
    internal_nodes: &[RadixTreeNode],
    leaf_nodes: &[RadixTreeNode],
) -> TreeResult<Extents<S>> {
    if view.is_empty() {
        return TreeResult::default();
    }
    let exts = calc_extents(view);
    let internal_reduce = build_pyramid_same(
        &exts,
        internal_nodes,
        leaf_nodes,
        |a, b| b.expand_extents(*a),
        Extents::empty(),
    );
    TreeResult {
        leaf: exts,
        internal: internal_reduce,
    }
}

pub fn make_points<const N: usize, S: Scalar, V: SimplexView<N, S>>(
    view: &V,
    internal_nodes: &[RadixTreeNode],
    leaf_nodes: &[RadixTreeNode],
) -> TreeResult<Vec3<S>> {
    if view.is_empty() {
        return TreeResult::default();
    }
    let coms = calc_com(view);
    let internal_reduce = build_pyramid(
        &coms,
        internal_nodes,
        leaf_nodes,
        |a, b| MassPoint {
            mass: a.mass + b.mass,
            com: a.com * a.mass + b.com,
        },
        |a, b| MassPoint {
            mass: a.mass + b.mass,
            com: a.com + b.com,
        },
        MassPoint::default(),
    );
    let leaf_points: Vec<Vec3<S>> = coms.into_iter().map(|mp| mp.com).collect();
    let internal_points: Vec<Vec3<S>> = internal_reduce
        .into_iter()
        .map(|mp| {
            if mp.mass > S::ZERO && mp.mass.is_finite() {
                mp.com / mp.mass
            } else {
                Vec3::ZERO
            }
        })
        .collect();
    TreeResult {
        leaf: leaf_points,
        internal: internal_points,
    }
}

#[inline]
pub fn calc_simplex_extents<const N: usize, S: Scalar>(simplex: &[Vec3<S>; N]) -> Extents<S> {
    let mut out = Extents::empty();
    for &p in simplex {
        out = out.expand_point(p);
    }
    out
}

pub fn get_nearest<const NQ: usize, const ND: usize, S: Scalar, V: SimplexView<ND, S>>(
    prim: &[Vec3<S>; NQ],
    data: &V,
    internal_nodes: &[RadixTreeNode],
    leaf_nodes: &[RadixTreeNode],
    bvh: &TreeResult<Extents<S>>,
    test_ab: impl Fn(&[Vec3<S>; NQ], &[Vec3<S>; ND]) -> S,
) -> Option<(usize, S)> {
    if leaf_nodes.is_empty() {
        return None;
    }
    let mut best_id = None;
    let mut best_dist = S::INFINITY;

    if internal_nodes.is_empty() {
        for i in 0..leaf_nodes.len() {
            let d = test_ab(prim, &data.get_simplex(i));
            if d < best_dist {
                best_dist = d;
                best_id = Some(data.get_index(i));
            }
        }
        return best_id.map(|id| (id, best_dist));
    }

    let prim_ext = calc_simplex_extents(prim);
    let mut queue = VecDeque::with_capacity(64);
    queue.push_back(0usize);

    while let Some(cid) = queue.pop_front() {
        let cnode = &internal_nodes[cid];
        if cnode.split == UNULL {
            continue;
        }
        let should = !best_dist.is_finite()
            || prim_ext.inflate(best_dist).overlap(bvh.internal[cid]);
        if !should {
            continue;
        }
        if cnode.left_leaf() {
            let leaf_id = cnode.start;
            let check_leaf = !best_dist.is_finite()
                || prim_ext.inflate(best_dist).overlap(bvh.leaf[leaf_id]);
            if check_leaf {
                let d = test_ab(prim, &data.get_simplex(leaf_id));
                if d < best_dist {
                    best_dist = d;
                    best_id = Some(data.get_index(leaf_id));
                }
            }
        } else {
            queue.push_back(cnode.split);
        }

        if cnode.right_leaf() {
            let leaf_id = cnode.end;
            let check_leaf = !best_dist.is_finite()
                || prim_ext.inflate(best_dist).overlap(bvh.leaf[leaf_id]);
            if check_leaf {
                let d = test_ab(prim, &data.get_simplex(leaf_id));
                if d < best_dist {
                    best_dist = d;
                    best_id = Some(data.get_index(leaf_id));
                }
            }
        } else {
            queue.push_back(cnode.split + 1);
        }
    }

    best_id.map(|id| (id, best_dist))
}

pub fn get_nearest_best<const NQ: usize, const ND: usize, S: Scalar, V: SimplexView<ND, S>>(
    prim: &[Vec3<S>; NQ],
    data: &V,
    internal_nodes: &[RadixTreeNode],
    leaf_nodes: &[RadixTreeNode],
    bvh: &TreeResult<Extents<S>>,
    test_ab: impl Fn(&[Vec3<S>; NQ], &[Vec3<S>; ND]) -> S,
) -> Option<(usize, S)> {
    if leaf_nodes.is_empty() {
        return None;
    }
    let mut best_id = None;
    let mut best_dist = S::INFINITY;

    if internal_nodes.is_empty() {
        for i in 0..leaf_nodes.len() {
            let d = test_ab(prim, &data.get_simplex(i));
            if d < best_dist {
                best_dist = d;
                best_id = Some(data.get_index(i));
            }
        }
        return best_id.map(|id| (id, best_dist));
    }

    let prim_ext = calc_simplex_extents(prim);
    let mut pq = BinaryHeap::new();
    let root_lb = prim_ext.min_distance_to_extents(bvh.internal[0]);
    pq.push(MinHeapEntry(root_lb, 0));

    while let Some(MinHeapEntry(lb, cid)) = pq.pop() {
        if lb > best_dist {
            break;
        }
        let cnode = &internal_nodes[cid];
        if cnode.split == UNULL {
            continue;
        }

        if cnode.left_leaf() {
            let leaf_id = cnode.start;
            let leaf_lb = prim_ext.min_distance_to_extents(bvh.leaf[leaf_id]);
            if leaf_lb <= best_dist {
                let d = test_ab(prim, &data.get_simplex(leaf_id));
                if d < best_dist {
                    best_dist = d;
                    best_id = Some(data.get_index(leaf_id));
                }
            }
        } else {
            let child = cnode.split;
            let d_lb = prim_ext.min_distance_to_extents(bvh.internal[child]);
            if d_lb <= best_dist {
                pq.push(MinHeapEntry(d_lb, child));
            }
        }

        if cnode.right_leaf() {
            let leaf_id = cnode.end;
            let leaf_lb = prim_ext.min_distance_to_extents(bvh.leaf[leaf_id]);
            if leaf_lb <= best_dist {
                let d = test_ab(prim, &data.get_simplex(leaf_id));
                if d < best_dist {
                    best_dist = d;
                    best_id = Some(data.get_index(leaf_id));
                }
            }
        } else {
            let child = cnode.split + 1;
            let d_lb = prim_ext.min_distance_to_extents(bvh.internal[child]);
            if d_lb <= best_dist {
                pq.push(MinHeapEntry(d_lb, child));
            }
        }
    }

    best_id.map(|id| (id, best_dist))
}

pub fn get_neighbors<const NQ: usize, const ND: usize, S: Scalar, V: SimplexView<ND, S>>(
    prim: &[Vec3<S>; NQ],
    data: &V,
    internal_nodes: &[RadixTreeNode],
    leaf_nodes: &[RadixTreeNode],
    bvh: &TreeResult<Extents<S>>,
    tol: S,
    test_ab: impl Fn(&[Vec3<S>; NQ], &[Vec3<S>; ND]) -> S,
) -> Vec<usize> {
    if leaf_nodes.is_empty() {
        return Vec::new();
    }
    let mut collisions = Vec::new();
    if internal_nodes.is_empty() {
        for i in 0..leaf_nodes.len() {
            if test_ab(prim, &data.get_simplex(i)) < tol {
                collisions.push(data.get_index(i));
            }
        }
        return collisions;
    }

    let ext_t = calc_simplex_extents(prim).inflate(tol);
    traverse_bfs(
        internal_nodes,
        leaf_nodes,
        |_, _| {},
        |_, leaf_id, _| {
            if ext_t.overlap(bvh.leaf[leaf_id]) && test_ab(prim, &data.get_simplex(leaf_id)) < tol
            {
                collisions.push(data.get_index(leaf_id));
            }
        },
        |node_id, _| ext_t.overlap(bvh.internal[node_id]),
    );
    collisions
}
