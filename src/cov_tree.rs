//! Quasi-pointer 6D covariance radix trees (`CovDirTree` & `Cov6Tree`).
//!
//! Both trees use breadth-first PCA covariance splits rather than Morton space-filling
//! codes, while emitting the exact same flat [`RadixTreeNode`] + `indices` + `bfs_order`
//! layout as [`crate::BvhTree`] so downstream pyramids and treecodes work uniformly.

use crate::math::{Extents, Scalar, Vec3};
use crate::radix_tree::{RadixTreeNode, TreeResult, TreeView, UNULL};

/// Metric signature $\eta = \mathrm{diag}(-1, 1, 1, 1, 1, -1)$ for oriented Lie spheres in $\mathbb{R}^{4,2}$.
pub const LIE_SIGNATURE_R42: [i8; 6] = [-1, 1, 1, 1, 1, -1];

/// Standard Euclidean signature $\eta = \mathrm{diag}(1, 1, 1, 1, 1, 1)$ in $\mathbb{R}^6$.
pub const EUCLIDEAN_SIGNATURE_6: [i8; 6] = [1, 1, 1, 1, 1, 1];

/// Force the largest-magnitude component of `v` to be positive for deterministic ± axis sign.
#[inline]
pub fn orient_largest_positive<const D: usize>(v: &mut [f64; D]) {
    if D == 0 {
        return;
    }
    let mut best_k = 0usize;
    let mut best_abs = v[0].abs();
    for (k, &val) in v.iter().enumerate().skip(1) {
        let a = val.abs();
        if a > best_abs {
            best_abs = a;
            best_k = k;
        }
    }
    if v[best_k] < 0.0 {
        for x in v.iter_mut() {
            *x = -*x;
        }
    }
}

/// Cyclic Jacobi solver returning `(leading_unit_eigenvector, max_eigenvalue)` of a
/// symmetric `D x D` matrix in `f64`. Deterministic sign convention via [`orient_largest_positive`].
#[allow(clippy::needless_range_loop)]
pub fn leading_eigenvector_sym<const D: usize>(mat: &[[f64; D]; D]) -> ([f64; D], f64) {
    let mut a = *mat;
    let mut v = [[0.0_f64; D]; D];
    for (i, row) in v.iter_mut().enumerate() {
        row[i] = 1.0;
    }

    for _sweep in 0..32 {
        let mut max_off = 0.0_f64;
        for (p, row) in a.iter().enumerate() {
            for &val in row.iter().skip(p + 1) {
                max_off = max_off.max(val.abs());
            }
        }
        if max_off <= 1e-15 {
            break;
        }

        for p in 0..D {
            for q in (p + 1)..D {
                let apq = a[p][q];
                if apq.abs() <= 1e-15 {
                    continue;
                }
                let app = a[p][p];
                let aqq = a[q][q];
                let tau = (aqq - app) / (2.0 * apq);
                let t = if tau >= 0.0 {
                    1.0 / (tau + (1.0 + tau * tau).sqrt())
                } else {
                    -1.0 / (-tau + (1.0 + tau * tau).sqrt())
                };
                let c = 1.0 / (1.0 + t * t).sqrt();
                let s = t * c;
                let h = t * apq;

                a[p][p] = app - h;
                a[q][q] = aqq + h;
                a[p][q] = 0.0;
                a[q][p] = 0.0;

                for r in 0..D {
                    if r == p || r == q {
                        continue;
                    }
                    let arp = a[r][p];
                    let arq = a[r][q];
                    a[r][p] = c * arp - s * arq;
                    a[p][r] = a[r][p];
                    a[r][q] = s * arp + c * arq;
                    a[q][r] = a[r][q];
                }

                for row in &mut v {
                    let vrp = row[p];
                    let vrq = row[q];
                    row[p] = c * vrp - s * vrq;
                    row[q] = s * vrp + c * vrq;
                }
            }
        }
    }

    let mut best_k = 0usize;
    let mut best_eig = a[0][0];
    for (k, row) in a.iter().enumerate().skip(1) {
        if row[k] > best_eig {
            best_eig = row[k];
            best_k = k;
        }
    }

    let mut axis = [0.0_f64; D];
    let mut norm_sq = 0.0_f64;
    for i in 0..D {
        axis[i] = v[i][best_k];
        norm_sq += axis[i] * axis[i];
    }
    if norm_sq < 1e-24 {
        axis[0] = 1.0;
        return (axis, best_eig);
    }
    let inv_n = 1.0 / norm_sq.sqrt();
    for x in &mut axis {
        *x *= inv_n;
    }
    orient_largest_positive(&mut axis);
    (axis, best_eig)
}

#[inline]
fn dot6(a: &[f64; 6], b: &[f64; 6]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2] + a[3] * b[3] + a[4] * b[4] + a[5] * b[5]
}

#[inline]
fn stable_partition_slice<T: Copy>(slice: &mut [T], mut pred: impl FnMut(T) -> bool) -> usize {
    let mut left = Vec::with_capacity(slice.len());
    let mut right = Vec::with_capacity(slice.len());
    for &item in slice.iter() {
        if pred(item) {
            left.push(item);
        } else {
            right.push(item);
        }
    }
    let n_left = left.len();
    slice[..n_left].copy_from_slice(&left);
    slice[n_left..].copy_from_slice(&right);
    n_left
}

/// Simplex measure: `1` for points (`N=1`), edge length (`N=2`), triangle area (`N=3`).
#[inline]
pub fn simplex_measure<const N: usize, S: Scalar>(s: &[Vec3<S>; N]) -> S {
    match N {
        1 => S::ONE,
        2 => (s[1] - s[0]).norm(),
        3 => S::HALF * (s[1] - s[0]).cross(s[2] - s[0]).norm(),
        _ => S::ONE,
    }
}

#[inline]
fn default_geometric_dir<const N: usize, S: Scalar>(s: &[Vec3<S>; N]) -> Vec3<S> {
    match N {
        1 => Vec3::UNIT_X,
        2 => s[1] - s[0],
        3 => (s[1] - s[0]).cross(s[2] - s[0]),
        _ => Vec3::UNIT_X,
    }
}

/// 6D position + direction covariance radix tree over `N`-simplices (`N = 1, 2, 3`).
///
/// Faithful port of C++ `gaudi::arp::edge_cov_tree`: splits breadth-first on the leading
/// eigenvector of the scale-balanced 6D covariance `((c - mu_c) / R, T_aligned - axis)`,
/// storing position AABBs (`bvh`), mean centers `mu_c`, dominant axes `mu_dir`, cone
/// half-angles `theta`, and simplex measures `mass`.
#[derive(Clone, Debug, Default)]
pub struct CovDirTree<const N: usize, S: Scalar = f64> {
    pub indices: Vec<usize>,
    pub internal_nodes: Vec<RadixTreeNode>,
    pub leaf_nodes: Vec<RadixTreeNode>,
    pub bfs_order: Vec<usize>,
    pub mu_c: Vec<Vec3<S>>,
    pub mu_dir: Vec<Vec3<S>>,
    pub leaf_mu_c: Vec<Vec3<S>>,
    pub leaf_mu_dir: Vec<Vec3<S>>,
    pub bvh: TreeResult<Extents<S>>,
    pub theta: Vec<S>,
    pub mass: Vec<S>,
    pub leaf_mass: Vec<S>,
    pub vertices: Vec<Vec3<S>>,
    pub adjacency: Vec<usize>,
}

/// Shorthand for a 6D covariance tree over edges (`N = 2`).
pub type CovEdgeTree<S = f64> = CovDirTree<2, S>;
/// Shorthand for a 6D covariance tree over triangles (`N = 3`).
pub type CovTriTree<S = f64> = CovDirTree<3, S>;

impl<const N: usize, S: Scalar> CovDirTree<N, S> {
    pub fn new() -> Self {
        Self {
            indices: Vec::new(),
            internal_nodes: Vec::new(),
            leaf_nodes: Vec::new(),
            bfs_order: Vec::new(),
            mu_c: Vec::new(),
            mu_dir: Vec::new(),
            leaf_mu_c: Vec::new(),
            leaf_mu_dir: Vec::new(),
            bvh: TreeResult::default(),
            theta: Vec::new(),
            mass: Vec::new(),
            leaf_mass: Vec::new(),
            vertices: Vec::new(),
            adjacency: Vec::new(),
        }
    }

    /// Build a `CovDirTree` using each simplex's default geometric direction
    /// (`UNIT_X` for points, `p1 - p0` for edges, face normal for triangles).
    pub fn from_simplices(vertices: Vec<Vec3<S>>, adjacency: Vec<usize>) -> Self {
        let mut tree = Self::new();
        tree.update(vertices, adjacency);
        tree
    }

    /// Build a `CovDirTree` using a custom direction callback `(orig_id, &[Vec3<S>; N]) -> Vec3<S>`.
    pub fn from_simplices_with_dir<F>(
        vertices: Vec<Vec3<S>>,
        adjacency: Vec<usize>,
        dir_fn: F,
    ) -> Self
    where
        F: FnMut(usize, &[Vec3<S>; N]) -> Vec3<S>,
    {
        let mut tree = Self::new();
        tree.update_with_dir(vertices, adjacency, dir_fn);
        tree
    }

    pub fn update(&mut self, vertices: Vec<Vec3<S>>, adjacency: Vec<usize>) {
        self.update_with_dir(vertices, adjacency, |_, s| default_geometric_dir(s));
    }

    pub fn update_with_dir<F>(
        &mut self,
        vertices: Vec<Vec3<S>>,
        adjacency: Vec<usize>,
        mut dir_fn: F,
    ) where
        F: FnMut(usize, &[Vec3<S>; N]) -> Vec3<S>,
    {
        assert!(N == 1 || N == 2 || N == 3, "CovDirTree stride N must be 1, 2, or 3");
        assert_eq!(adjacency.len() % N, 0, "adjacency length must be a multiple of N");

        self.vertices = vertices;
        self.adjacency = adjacency;
        self.indices.clear();
        self.internal_nodes.clear();
        self.leaf_nodes.clear();
        self.bfs_order.clear();
        self.mu_c.clear();
        self.mu_dir.clear();
        self.leaf_mu_c.clear();
        self.leaf_mu_dir.clear();
        self.bvh = TreeResult::default();
        self.theta.clear();
        self.mass.clear();
        self.leaf_mass.clear();

        let n = self.adjacency.len() / N;
        if n == 0 {
            return;
        }

        // Precompute (center, unit_dir, extents, measure) once per original primitive.
        let inv_n_verts = 1.0 / (N as f64);
        let mut raw_c = Vec::with_capacity(n);
        let mut raw_t = Vec::with_capacity(n);
        let mut raw_ext = Vec::with_capacity(n);
        let mut raw_mass = Vec::with_capacity(n);

        for orig in 0..n {
            let mut s = [Vec3::<S>::ZERO; N];
            let mut ext = Extents::<S>::empty();
            let mut c_sum = [0.0_f64; 3];
            for (k, slot) in s.iter_mut().enumerate().take(N) {
                let p = self.vertices[self.adjacency[orig * N + k]];
                *slot = p;
                ext = ext.expand_point(p);
                c_sum[0] += p[0].to_f64();
                c_sum[1] += p[1].to_f64();
                c_sum[2] += p[2].to_f64();
            }
            raw_c.push([c_sum[0] * inv_n_verts, c_sum[1] * inv_n_verts, c_sum[2] * inv_n_verts]);

            let d_s = dir_fn(orig, &s);
            let mut d = [d_s[0].to_f64(), d_s[1].to_f64(), d_s[2].to_f64()];
            let d_norm = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt();
            if d_norm > 1e-12 {
                let inv_d = 1.0 / d_norm;
                d[0] *= inv_d;
                d[1] *= inv_d;
                d[2] *= inv_d;
            } else {
                d = [1.0, 0.0, 0.0];
            }
            raw_t.push(d);
            raw_ext.push(ext);
            raw_mass.push(simplex_measure(&s));
        }

        self.indices = (0..n).collect();
        self.leaf_nodes = (0..n)
            .map(|i| RadixTreeNode {
                start: i,
                end: i + 1,
                split: UNULL,
                parent: UNULL,
            })
            .collect();

        if n > 1 {
            self.internal_nodes = vec![RadixTreeNode::default(); n - 1];
            let mut mu_c_f64 = vec![[0.0_f64; 3]; n - 1];
            let mut mu_dir_f64 = vec![[1.0_f64, 0.0, 0.0]; n - 1];

            struct Frame {
                s: usize,
                e: usize,
                id: usize,
                parent: usize,
            }
            let mut level = vec![Frame {
                s: 0,
                e: n - 1,
                id: 0,
                parent: UNULL,
            }];
            let mut next = Vec::new();
            self.bfs_order.reserve(n - 1);

            let mut states: Vec<[f64; 6]> = Vec::new();
            let mut by_prim: Vec<[f64; 6]> = vec![[0.0; 6]; n];

            while !level.is_empty() {
                next.clear();
                for f in &level {
                    self.bfs_order.push(f.id);
                    let count = f.e - f.s + 1;
                    let inv_count = 1.0 / (count as f64);

                    let mut m3 = [[0.0_f64; 3]; 3];
                    let mut mean_c = [0.0_f64; 3];
                    for i in f.s..=f.e {
                        let prim = self.indices[i];
                        let t = raw_t[prim];
                        let c = raw_c[prim];
                        for r in 0..3 {
                            mean_c[r] += c[r];
                            for col in 0..3 {
                                m3[r][col] += t[r] * t[col];
                            }
                        }
                    }
                    for r in 0..3 {
                        mean_c[r] *= inv_count;
                        for val in &mut m3[r] {
                            *val *= inv_count;
                        }
                    }
                    let (axis, _) = leading_eigenvector_sym(&m3);
                    mu_c_f64[f.id] = mean_c;
                    mu_dir_f64[f.id] = axis;

                    let mut r2 = 0.0_f64;
                    for i in f.s..=f.e {
                        let c = raw_c[self.indices[i]];
                        let dx = c[0] - mean_c[0];
                        let dy = c[1] - mean_c[1];
                        let dz = c[2] - mean_c[2];
                        r2 += dx * dx + dy * dy + dz * dz;
                    }
                    let r_rms = (r2 * inv_count).sqrt();
                    let inv_r = if r_rms > 1e-12 { 1.0 / r_rms } else { 1.0 };

                    states.clear();
                    states.reserve(count);
                    let mut cov = [[0.0_f64; 6]; 6];
                    for i in f.s..=f.e {
                        let prim = self.indices[i];
                        let c = raw_c[prim];
                        let mut t = raw_t[prim];
                        if t[0] * axis[0] + t[1] * axis[1] + t[2] * axis[2] < 0.0 {
                            t = [-t[0], -t[1], -t[2]];
                        }
                        let u = [
                            (c[0] - mean_c[0]) * inv_r,
                            (c[1] - mean_c[1]) * inv_r,
                            (c[2] - mean_c[2]) * inv_r,
                            t[0] - axis[0],
                            t[1] - axis[1],
                            t[2] - axis[2],
                        ];
                        states.push(u);
                        by_prim[prim] = u;
                        for r in 0..6 {
                            for col in 0..6 {
                                cov[r][col] += u[r] * u[col];
                            }
                        }
                    }
                    for row in &mut cov {
                        for v in row.iter_mut() {
                            *v *= inv_count;
                        }
                    }

                    let (eig_vec, eig_val) = leading_eigenvector_sym(&cov);
                    let eig_norm_sq = dot6(&eig_vec, &eig_vec);
                    let degenerate = eig_val < 1e-18 || eig_norm_sq < 1e-24;

                    let n_left = if !degenerate {
                        states.iter().filter(|u| dot6(u, &eig_vec) <= 0.0).count()
                    } else {
                        0
                    };

                    let m = if !degenerate && n_left > 0 && n_left < count {
                        stable_partition_slice(&mut self.indices[f.s..=f.e], |prim| {
                            dot6(&by_prim[prim], &eig_vec) <= 0.0
                        });
                        f.s + n_left - 1
                    } else {
                        let mut slot = 0usize;
                        if !degenerate {
                            let mut best = cov[0][0];
                            for (k, row) in cov.iter().enumerate().skip(1) {
                                if row[k] > best {
                                    best = row[k];
                                    slot = k;
                                }
                            }
                        }
                        let mid = f.s + (f.e - f.s) / 2;
                        self.indices[f.s..=f.e].select_nth_unstable_by(mid - f.s, |&a, &b| {
                            by_prim[a][slot]
                                .total_cmp(&by_prim[b][slot])
                                .then_with(|| a.cmp(&b))
                        });
                        mid
                    };

                    self.internal_nodes[f.id] = RadixTreeNode {
                        start: f.s,
                        end: f.e,
                        split: m,
                        parent: f.parent,
                    };

                    if m == f.s {
                        self.leaf_nodes[f.s].parent = f.id;
                    } else {
                        next.push(Frame {
                            s: f.s,
                            e: m,
                            id: m,
                            parent: f.id,
                        });
                    }

                    if m + 1 == f.e {
                        self.leaf_nodes[f.e].parent = f.id;
                    } else {
                        next.push(Frame {
                            s: m + 1,
                            e: f.e,
                            id: m + 1,
                            parent: f.id,
                        });
                    }
                }
                std::mem::swap(&mut level, &mut next);
            }

            self.mu_c = mu_c_f64
                .iter()
                .map(|c| Vec3::new(S::from_f64(c[0]), S::from_f64(c[1]), S::from_f64(c[2])))
                .collect();
            self.mu_dir = mu_dir_f64
                .iter()
                .map(|d| Vec3::new(S::from_f64(d[0]), S::from_f64(d[1]), S::from_f64(d[2])))
                .collect();
        }

        // Fill permuted leaves.
        self.leaf_mu_c.reserve(n);
        self.leaf_mu_dir.reserve(n);
        self.bvh.leaf.reserve(n);
        self.leaf_mass.reserve(n);
        for &prim in &self.indices {
            let c = raw_c[prim];
            let mut t = raw_t[prim];
            orient_largest_positive(&mut t);
            self.leaf_mu_c
                .push(Vec3::new(S::from_f64(c[0]), S::from_f64(c[1]), S::from_f64(c[2])));
            self.leaf_mu_dir
                .push(Vec3::new(S::from_f64(t[0]), S::from_f64(t[1]), S::from_f64(t[2])));
            self.bvh.leaf.push(raw_ext[prim]);
            self.leaf_mass.push(raw_mass[prim]);
        }

        // Reverse-BFS reduction for internal bounding boxes and scalar measures (exact even when depth > 64).
        if n > 1 {
            self.bvh.internal = vec![Extents::empty(); n - 1];
            self.mass = vec![S::ZERO; n - 1];
            for &uid in self.bfs_order.iter().rev() {
                let node = self.internal_nodes[uid];
                if node.split == UNULL {
                    continue;
                }
                let l_ext = if node.left_leaf() {
                    self.bvh.leaf[node.start]
                } else {
                    self.bvh.internal[node.split]
                };
                let r_ext = if node.right_leaf() {
                    self.bvh.leaf[node.end]
                } else {
                    self.bvh.internal[node.split + 1]
                };
                self.bvh.internal[uid] = l_ext.expand_extents(r_ext);

                let l_m = if node.left_leaf() {
                    self.leaf_mass[node.start]
                } else {
                    self.mass[node.split]
                };
                let r_m = if node.right_leaf() {
                    self.leaf_mass[node.end]
                } else {
                    self.mass[node.split + 1]
                };
                self.mass[uid] = l_m + r_m;
            }

            // Compute exact cone half-angle at each internal node around its own `mu_dir`.
            let mut theta_f64 = vec![0.0_f64; n - 1];
            for leaf_id in 0..n {
                let t = self.leaf_mu_dir[leaf_id];
                let tx = t[0].to_f64();
                let ty = t[1].to_f64();
                let tz = t[2].to_f64();
                let mut parent = self.leaf_nodes[leaf_id].parent;
                let mut steps = 0usize;
                while parent != UNULL && steps < n {
                    let axis = self.mu_dir[parent];
                    let dot = (tx * axis[0].to_f64() + ty * axis[1].to_f64() + tz * axis[2].to_f64())
                        .abs()
                        .clamp(0.0, 1.0);
                    let ang = dot.acos();
                    if ang > theta_f64[parent] {
                        theta_f64[parent] = ang;
                    }
                    parent = self.internal_nodes[parent].parent;
                    steps += 1;
                }
            }
            self.theta = theta_f64.into_iter().map(S::from_f64).collect();
        }
    }

    #[inline]
    pub fn tree_view(&self) -> TreeView<'_, S> {
        TreeView::new(
            &self.indices,
            &self.internal_nodes,
            &self.leaf_nodes,
            Some(&self.bvh),
        )
    }

    #[inline]
    pub fn r_x(&self, internal_id: usize) -> S {
        self.bvh.internal[internal_id].max_distance_to_point(self.mu_c[internal_id])
    }

    #[inline]
    pub fn leaf_r_x(&self, leaf_id: usize) -> S {
        self.bvh.leaf[leaf_id].max_distance_to_point(self.leaf_mu_c[leaf_id])
    }

    /// Chord radius `2 * sin(theta / 2)` on the unit direction hemisphere.
    #[inline]
    pub fn cone_radius(&self, internal_id: usize) -> S {
        let th = self.theta[internal_id].to_f64();
        S::from_f64(2.0 * (0.5 * th).sin())
    }

    /// Barnes-Hut traversal opening on both spatial ratio (`r_x < box_eps * dist`) and
    /// directional cone width (`r_T < cone_eps`). `box_eps <= 0` or `cone_eps <= 0` opens to all leaves.
    pub fn traverse_opening(
        &self,
        query: Vec3<S>,
        box_eps: S,
        cone_eps: S,
        mut on_far: impl FnMut(usize),
        mut on_leaf: impl FnMut(usize, usize),
    ) {
        if self.indices.is_empty() {
            return;
        }
        if self.internal_nodes.is_empty() {
            on_leaf(0, self.indices[0]);
            return;
        }

        let check_bh = box_eps > S::ZERO && cone_eps > S::ZERO;
        let mut stack = Vec::with_capacity(64);
        stack.push(0usize);

        while let Some(node_id) = stack.pop() {
            let node = self.internal_nodes[node_id];
            if node.split == UNULL {
                continue;
            }

            if check_bh {
                let dc = (query - self.mu_c[node_id]).norm();
                let rx = self.r_x(node_id);
                let rt = self.cone_radius(node_id);
                if dc > rx && rx < box_eps * dc && rt < cone_eps {
                    on_far(node_id);
                    continue;
                }
            }

            if node.left_leaf() {
                on_leaf(node.start, self.indices[node.start]);
            } else {
                stack.push(node.split);
            }

            if node.right_leaf() {
                on_leaf(node.end, self.indices[node.end]);
            } else {
                stack.push(node.split + 1);
            }
        }
    }
}

/// Normalize a 6D vector to Euclidean unit length while preserving orientation sign.
#[inline]
pub fn unit_vec6<S: Scalar>(v: [S; 6]) -> [S; 6] {
    let mut n2 = 0.0_f64;
    for &x in &v {
        let xf = x.to_f64();
        n2 += xf * xf;
    }
    if n2 < 1e-60 {
        return [S::ZERO; 6];
    }
    let inv = 1.0 / n2.sqrt();
    let mut out = [S::ZERO; 6];
    for (dst, &src) in out.iter_mut().zip(v.iter()) {
        *dst = S::from_f64(src.to_f64() * inv);
    }
    out
}

/// Apply diagonal metric signature `eta` to a 6D vector (`q_flat = eta * q`).
#[inline]
pub fn apply_signature<S: Scalar>(v: [S; 6], eta: [i8; 6]) -> [S; 6] {
    let mut out = [S::ZERO; 6];
    for i in 0..6 {
        let s = eta[i] as f64;
        out[i] = S::from_f64(v[i].to_f64() * s);
    }
    out
}

/// Indefinite or definite bilinear form `<a, b>_eta = sum_i eta_i * a_i * b_i`.
#[inline]
pub fn bilinear_dot<S: Scalar>(a: [S; 6], b: [S; 6], eta: [i8; 6]) -> S {
    let mut acc = 0.0_f64;
    for i in 0..6 {
        acc += (eta[i] as f64) * a[i].to_f64() * b[i].to_f64();
    }
    S::from_f64(acc)
}

/// Exact `(min, max)` of the linear form `s -> dot(q_flat, s)` over the 6D box `[cmin, cmax]`,
/// where `q_flat = apply_signature(q, eta)`.
#[inline]
pub fn linear_form_box_range<S: Scalar>(
    q_flat: [S; 6],
    cmin: [S; 6],
    cmax: [S; 6],
) -> (S, S) {
    let mut lo = 0.0_f64;
    let mut hi = 0.0_f64;
    for i in 0..6 {
        let coeff = q_flat[i].to_f64();
        let a = cmin[i].to_f64();
        let b = cmax[i].to_f64();
        if coeff >= 0.0 {
            lo += coeff * a;
            hi += coeff * b;
        } else {
            lo += coeff * b;
            hi += coeff * a;
        }
    }
    (S::from_f64(lo), S::from_f64(hi))
}

/// Evaluate quadratic form `q_flat^T * Q * q_flat`, where `q_flat = apply_signature(q, eta)`.
#[inline]
pub fn quad_form6<S: Scalar>(q_flat: [S; 6], q_mat: &[[S; 6]; 6]) -> S {
    let mut total = 0.0_f64;
    for i in 0..6 {
        let qi = q_flat[i].to_f64();
        let mut row_dot = 0.0_f64;
        for j in 0..6 {
            row_dot += q_mat[i][j].to_f64() * q_flat[j].to_f64();
        }
        total += qi * row_dot;
    }
    S::from_f64(total)
}

/// Contact / far-cluster opening check using an exact $\eta$-bilinear band over `[cmin, cmax]`.
/// Returns `true` when the cluster can be lumped (`sep - half > contact_floor && half < bh_eps * sep`).
#[inline]
pub fn bilinear_contact_mac<S: Scalar>(
    qhat: [S; 6],
    eta: [i8; 6],
    mu: [S; 6],
    cmin: [S; 6],
    cmax: [S; 6],
    bh_eps: S,
    contact_floor: S,
) -> bool {
    if bh_eps <= S::ZERO {
        return false;
    }
    let q_flat = apply_signature(qhat, eta);
    let sep = bilinear_dot(qhat, mu, eta).abs();
    let (lo, hi) = linear_form_box_range(q_flat, cmin, cmax);
    let half = S::HALF * (hi - lo);
    (sep - half) > contact_floor && half < bh_eps * sep
}

/// Generic 6D covariance binary tree over normalized unit vectors `hat = v / ||v||_2`
/// (with orientation sign preserved), companion vectors, and optional Chan centered quadrupoles.
///
/// Faithfully ports the spatial tree core of `albers::lie_sphere_tree` while keeping the metric
/// signature $\eta$ external so Lie spheres (`LIE_SIGNATURE_R42`), Euclidean 6-vectors, and custom
/// bilinear forms share one flat `RadixTreeNode` + `bfs_order` layout.
#[derive(Clone, Debug, Default)]
pub struct Cov6Tree<S: Scalar = f64> {
    pub indices: Vec<usize>,
    pub internal_nodes: Vec<RadixTreeNode>,
    pub leaf_nodes: Vec<RadixTreeNode>,
    pub bfs_order: Vec<usize>,
    pub mu: Vec<[S; 6]>,
    pub leaf_hat: Vec<[S; 6]>,
    pub leaf_vec: Vec<[S; 6]>,
    pub leaf_companion: Vec<[S; 6]>,
    pub hat_min: Vec<[S; 6]>,
    pub hat_max: Vec<[S; 6]>,
    pub mass: Vec<S>,
    pub leaf_mass: Vec<S>,
    pub vec_sum: Vec<[S; 6]>,
    pub companion_sum: Vec<[S; 6]>,
    pub vec_quad: Vec<[[S; 6]; 6]>,
    pub companion_quad: Vec<[[S; 6]; 6]>,
}

impl<S: Scalar> Cov6Tree<S> {
    pub fn new() -> Self {
        Self {
            indices: Vec::new(),
            internal_nodes: Vec::new(),
            leaf_nodes: Vec::new(),
            bfs_order: Vec::new(),
            mu: Vec::new(),
            leaf_hat: Vec::new(),
            leaf_vec: Vec::new(),
            leaf_companion: Vec::new(),
            hat_min: Vec::new(),
            hat_max: Vec::new(),
            mass: Vec::new(),
            leaf_mass: Vec::new(),
            vec_sum: Vec::new(),
            companion_sum: Vec::new(),
            vec_quad: Vec::new(),
            companion_quad: Vec::new(),
        }
    }

    pub fn build(
        vecs: &[[S; 6]],
        companions: &[[S; 6]],
        masses: &[S],
        compute_quad: bool,
    ) -> Self {
        let mut tree = Self::new();
        tree.update(vecs, companions, masses, compute_quad);
        tree
    }

    pub fn update(
        &mut self,
        vecs: &[[S; 6]],
        companions: &[[S; 6]],
        masses: &[S],
        compute_quad: bool,
    ) {
        let n = vecs.len();
        assert!(
            companions.is_empty() || companions.len() == n,
            "companions length ({}) must be 0 or match vecs ({n})",
            companions.len()
        );
        assert!(
            masses.is_empty() || masses.len() == n,
            "masses length ({}) must be 0 or match vecs ({n})",
            masses.len()
        );

        self.indices.clear();
        self.internal_nodes.clear();
        self.leaf_nodes.clear();
        self.bfs_order.clear();
        self.mu.clear();
        self.leaf_hat.clear();
        self.leaf_vec.clear();
        self.leaf_companion.clear();
        self.hat_min.clear();
        self.hat_max.clear();
        self.mass.clear();
        self.leaf_mass.clear();
        self.vec_sum.clear();
        self.companion_sum.clear();
        self.vec_quad.clear();
        self.companion_quad.clear();

        if n == 0 {
            return;
        }

        let all_hats: Vec<[f64; 6]> = vecs
            .iter()
            .map(|&v| {
                let mut f = [0.0_f64; 6];
                let mut n2 = 0.0_f64;
                for i in 0..6 {
                    f[i] = v[i].to_f64();
                    n2 += f[i] * f[i];
                }
                if n2 < 1e-60 {
                    [0.0; 6]
                } else {
                    let inv = 1.0 / n2.sqrt();
                    for x in &mut f {
                        *x *= inv;
                    }
                    f
                }
            })
            .collect();

        self.indices = (0..n).collect();
        self.leaf_nodes = (0..n)
            .map(|i| RadixTreeNode {
                start: i,
                end: i + 1,
                split: UNULL,
                parent: UNULL,
            })
            .collect();

        if n > 1 {
            self.internal_nodes = vec![RadixTreeNode::default(); n - 1];
            let mut mu_f64 = vec![[0.0_f64; 6]; n - 1];

            struct Frame {
                s: usize,
                e: usize,
                id: usize,
                parent: usize,
            }
            let mut level = vec![Frame {
                s: 0,
                e: n - 1,
                id: 0,
                parent: UNULL,
            }];
            let mut next = Vec::new();
            self.bfs_order.reserve(n - 1);

            while !level.is_empty() {
                next.clear();
                for f in &level {
                    self.bfs_order.push(f.id);
                    let count = f.e - f.s + 1;
                    let inv = 1.0 / (count as f64);

                    let mut mean = [0.0_f64; 6];
                    for i in f.s..=f.e {
                        let h = all_hats[self.indices[i]];
                        for k in 0..6 {
                            mean[k] += h[k];
                        }
                    }
                    let mut m_n2 = 0.0_f64;
                    for x in &mut mean {
                        *x *= inv;
                        m_n2 += (*x) * (*x);
                    }
                    if m_n2 > 1e-60 {
                        let inv_mn = 1.0 / m_n2.sqrt();
                        for x in &mut mean {
                            *x *= inv_mn;
                        }
                    }
                    mu_f64[f.id] = mean;

                    let mut cov = [[0.0_f64; 6]; 6];
                    for i in f.s..=f.e {
                        let h = all_hats[self.indices[i]];
                        let mut u = [0.0_f64; 6];
                        for k in 0..6 {
                            u[k] = h[k] - mean[k];
                        }
                        for r in 0..6 {
                            for c in 0..6 {
                                cov[r][c] += u[r] * u[c];
                            }
                        }
                    }
                    for row in &mut cov {
                        for v in row.iter_mut() {
                            *v *= inv;
                        }
                    }

                    let (eig_vec, eig_val) = leading_eigenvector_sym(&cov);
                    let degenerate = eig_val < 1e-18 || dot6(&eig_vec, &eig_vec) < 1e-24;

                    let mut n_left = 0usize;
                    if !degenerate {
                        for i in f.s..=f.e {
                            let h = all_hats[self.indices[i]];
                            let mut proj = 0.0_f64;
                            for k in 0..6 {
                                proj += (h[k] - mean[k]) * eig_vec[k];
                            }
                            if proj <= 0.0 {
                                n_left += 1;
                            }
                        }
                    }

                    let m = if !degenerate && n_left > 0 && n_left < count {
                        stable_partition_slice(&mut self.indices[f.s..=f.e], |prim| {
                            let h = all_hats[prim];
                            let mut proj = 0.0_f64;
                            for k in 0..6 {
                                proj += (h[k] - mean[k]) * eig_vec[k];
                            }
                            proj <= 0.0
                        });
                        f.s + n_left - 1
                    } else {
                        let mut slot = 0usize;
                        if !degenerate {
                            let mut best = cov[0][0];
                            for (k, row) in cov.iter().enumerate().skip(1) {
                                if row[k] > best {
                                    best = row[k];
                                    slot = k;
                                }
                            }
                        }
                        let mid = f.s + (f.e - f.s) / 2;
                        self.indices[f.s..=f.e].select_nth_unstable_by(mid - f.s, |&a, &b| {
                            all_hats[a][slot]
                                .total_cmp(&all_hats[b][slot])
                                .then_with(|| a.cmp(&b))
                        });
                        mid
                    };

                    self.internal_nodes[f.id] = RadixTreeNode {
                        start: f.s,
                        end: f.e,
                        split: m,
                        parent: f.parent,
                    };

                    if m == f.s {
                        self.leaf_nodes[f.s].parent = f.id;
                    } else {
                        next.push(Frame {
                            s: f.s,
                            e: m,
                            id: m,
                            parent: f.id,
                        });
                    }

                    if m + 1 == f.e {
                        self.leaf_nodes[f.e].parent = f.id;
                    } else {
                        next.push(Frame {
                            s: m + 1,
                            e: f.e,
                            id: m + 1,
                            parent: f.id,
                        });
                    }
                }
                std::mem::swap(&mut level, &mut next);
            }

            self.mu = mu_f64
                .into_iter()
                .map(|m| {
                    let mut out = [S::ZERO; 6];
                    for i in 0..6 {
                        out[i] = S::from_f64(m[i]);
                    }
                    out
                })
                .collect();
        }

        // Permute leaves into sorted tree order.
        let has_p = !companions.is_empty();
        self.leaf_hat.reserve(n);
        self.leaf_vec.reserve(n);
        self.leaf_companion.resize(n, [S::ZERO; 6]);
        self.leaf_mass.reserve(n);

        for (i, &prim) in self.indices.iter().enumerate() {
            let mut h_s = [S::ZERO; 6];
            for k in 0..6 {
                h_s[k] = S::from_f64(all_hats[prim][k]);
            }
            self.leaf_hat.push(h_s);
            self.leaf_vec.push(vecs[prim]);
            if has_p {
                self.leaf_companion[i] = companions[prim];
            }
            self.leaf_mass.push(if masses.is_empty() { S::ONE } else { masses[prim] });
        }

        if n > 1 {
            let ni = n - 1;
            let mut hmin = vec![[S::ZERO; 6]; ni];
            let mut hmax = vec![[S::ZERO; 6]; ni];
            let mut mass_f64 = vec![0.0_f64; ni];
            let mut s_sum_f64 = vec![[0.0_f64; 6]; ni];
            let mut p_sum_f64 = vec![[0.0_f64; 6]; ni];
            let mut s_quad_f64 = if compute_quad {
                vec![[[0.0_f64; 6]; 6]; ni]
            } else {
                Vec::new()
            };
            let mut p_quad_f64 = if compute_quad && has_p {
                vec![[[0.0_f64; 6]; 6]; ni]
            } else {
                Vec::new()
            };

            for &uid in self.bfs_order.iter().rev() {
                let node = self.internal_nodes[uid];
                if node.split == UNULL {
                    continue;
                }
                let l_leaf = node.left_leaf();
                let r_leaf = node.right_leaf();
                let l_idx = if l_leaf { node.start } else { node.split };
                let r_idx = if r_leaf { node.end } else { node.split + 1 };

                let lmin = if l_leaf { self.leaf_hat[l_idx] } else { hmin[l_idx] };
                let lmax = if l_leaf { self.leaf_hat[l_idx] } else { hmax[l_idx] };
                let rmin = if r_leaf { self.leaf_hat[r_idx] } else { hmin[r_idx] };
                let rmax = if r_leaf { self.leaf_hat[r_idx] } else { hmax[r_idx] };
                for k in 0..6 {
                    hmin[uid][k] = lmin[k].min(rmin[k]);
                    hmax[uid][k] = lmax[k].max(rmax[k]);
                }

                let ml = if l_leaf {
                    self.leaf_mass[l_idx].to_f64()
                } else {
                    mass_f64[l_idx]
                };
                let mr = if r_leaf {
                    self.leaf_mass[r_idx].to_f64()
                } else {
                    mass_f64[r_idx]
                };
                let m = ml + mr;
                mass_f64[uid] = m;

                let mut sl_sum = [0.0_f64; 6];
                let mut sr_sum = [0.0_f64; 6];
                if l_leaf {
                    let v = self.leaf_vec[l_idx];
                    for k in 0..6 {
                        sl_sum[k] = ml * v[k].to_f64();
                    }
                } else {
                    sl_sum = s_sum_f64[l_idx];
                }
                if r_leaf {
                    let v = self.leaf_vec[r_idx];
                    for k in 0..6 {
                        sr_sum[k] = mr * v[k].to_f64();
                    }
                } else {
                    sr_sum = s_sum_f64[r_idx];
                }
                for k in 0..6 {
                    s_sum_f64[uid][k] = sl_sum[k] + sr_sum[k];
                }

                let mut pl_sum = [0.0_f64; 6];
                let mut pr_sum = [0.0_f64; 6];
                if has_p {
                    if l_leaf {
                        let p = self.leaf_companion[l_idx];
                        for k in 0..6 {
                            pl_sum[k] = ml * p[k].to_f64();
                        }
                    } else {
                        pl_sum = p_sum_f64[l_idx];
                    }
                    if r_leaf {
                        let p = self.leaf_companion[r_idx];
                        for k in 0..6 {
                            pr_sum[k] = mr * p[k].to_f64();
                        }
                    } else {
                        pr_sum = p_sum_f64[r_idx];
                    }
                    for k in 0..6 {
                        p_sum_f64[uid][k] = pl_sum[k] + pr_sum[k];
                    }
                }

                if compute_quad {
                    let mut qs = [[0.0_f64; 6]; 6];
                    if !l_leaf {
                        for r in 0..6 {
                            for c in 0..6 {
                                qs[r][c] += s_quad_f64[l_idx][r][c];
                            }
                        }
                    }
                    if !r_leaf {
                        for r in 0..6 {
                            for c in 0..6 {
                                qs[r][c] += s_quad_f64[r_idx][r][c];
                            }
                        }
                    }
                    if ml > 0.0 && mr > 0.0 && m > 0.0 {
                        let coef = (ml * mr) / m;
                        let mut ds = [0.0_f64; 6];
                        for k in 0..6 {
                            ds[k] = (sr_sum[k] / mr) - (sl_sum[k] / ml);
                        }
                        for r in 0..6 {
                            for c in 0..6 {
                                qs[r][c] += coef * ds[r] * ds[c];
                            }
                        }
                    }
                    s_quad_f64[uid] = qs;

                    if has_p {
                        let mut qp = [[0.0_f64; 6]; 6];
                        if !l_leaf {
                            for r in 0..6 {
                                for c in 0..6 {
                                    qp[r][c] += p_quad_f64[l_idx][r][c];
                                }
                            }
                        }
                        if !r_leaf {
                            for r in 0..6 {
                                for c in 0..6 {
                                    qp[r][c] += p_quad_f64[r_idx][r][c];
                                }
                            }
                        }
                        if ml > 0.0 && mr > 0.0 && m > 0.0 {
                            let coef = (ml * mr) / m;
                            let mut dp = [0.0_f64; 6];
                            for k in 0..6 {
                                dp[k] = (pr_sum[k] / mr) - (pl_sum[k] / ml);
                            }
                            for r in 0..6 {
                                for c in 0..6 {
                                    qp[r][c] += coef * dp[r] * dp[c];
                                }
                            }
                        }
                        p_quad_f64[uid] = qp;
                    }
                }
            }

            self.hat_min = hmin;
            self.hat_max = hmax;
            self.mass = mass_f64.into_iter().map(S::from_f64).collect();
            self.vec_sum = s_sum_f64
                .into_iter()
                .map(|a| {
                    let mut out = [S::ZERO; 6];
                    for k in 0..6 {
                        out[k] = S::from_f64(a[k]);
                    }
                    out
                })
                .collect();
            self.companion_sum = p_sum_f64
                .into_iter()
                .map(|a| {
                    let mut out = [S::ZERO; 6];
                    for k in 0..6 {
                        out[k] = S::from_f64(a[k]);
                    }
                    out
                })
                .collect();
            if compute_quad {
                self.vec_quad = s_quad_f64
                    .into_iter()
                    .map(|m| {
                        let mut out = [[S::ZERO; 6]; 6];
                        for r in 0..6 {
                            for c in 0..6 {
                                out[r][c] = S::from_f64(m[r][c]);
                            }
                        }
                        out
                    })
                    .collect();
                if has_p {
                    self.companion_quad = p_quad_f64
                        .into_iter()
                        .map(|m| {
                            let mut out = [[S::ZERO; 6]; 6];
                            for r in 0..6 {
                                for c in 0..6 {
                                    out[r][c] = S::from_f64(m[r][c]);
                                }
                            }
                            out
                        })
                        .collect();
                }
            }
        }
    }

    #[inline]
    pub fn tree_view(&self) -> TreeView<'_, S> {
        TreeView::new(&self.indices, &self.internal_nodes, &self.leaf_nodes, None)
    }

    /// Bilinear-form Barnes-Hut traversal over `Cov6Tree` (e.g. `LIE_SIGNATURE_R42`).
    /// Opens to leaves whenever `bh_eps <= 0`, near contact, or cluster band includes 0.
    pub fn traverse_contact_opening(
        &self,
        query: [S; 6],
        eta: [i8; 6],
        bh_eps: S,
        contact_floor: S,
        mut on_far: impl FnMut(usize),
        mut on_leaf: impl FnMut(usize, usize),
    ) {
        if self.indices.is_empty() {
            return;
        }
        if self.internal_nodes.is_empty() {
            on_leaf(0, self.indices[0]);
            return;
        }

        let qhat = unit_vec6(query);
        let mut stack = Vec::with_capacity(64);
        stack.push(0usize);

        while let Some(node_id) = stack.pop() {
            let node = self.internal_nodes[node_id];
            if node.split == UNULL {
                continue;
            }

            if bilinear_contact_mac(
                qhat,
                eta,
                self.mu[node_id],
                self.hat_min[node_id],
                self.hat_max[node_id],
                bh_eps,
                contact_floor,
            ) {
                on_far(node_id);
                continue;
            }

            if node.left_leaf() {
                on_leaf(node.start, self.indices[node.start]);
            } else {
                stack.push(node.split);
            }

            if node.right_leaf() {
                on_leaf(node.end, self.indices[node.end]);
            } else {
                stack.push(node.split + 1);
            }
        }
    }
}
