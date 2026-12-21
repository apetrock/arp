#![allow(dead_code)]

use arp::pairwise::{brute_force_neighbors, brute_force_nearest, test_simplex_pair};
use arp::{PermutedSimplexView, SimplexView, SpatialTree, Vec3};
use std::collections::{BTreeMap, BTreeSet};

pub struct SplitMix64 {
    state: u64,
}

impl SplitMix64 {
    pub fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    pub fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    pub fn next_f64(&mut self) -> f64 {
        let bits = self.next_u64() >> 11;
        (bits as f64) * (1.0 / ((1u64 << 53) as f64))
    }

    pub fn next_f64_in(&mut self, lo: f64, hi: f64) -> f64 {
        lo + (hi - lo) * self.next_f64()
    }

    pub fn next_usize(&mut self, upper: usize) -> usize {
        (self.next_u64() as usize) % upper
    }
}

pub struct TestMesh {
    pub vertices: Vec<Vec3>,
    pub point_adj: Vec<usize>,
    pub edge_adj: Vec<usize>,
    pub tri_adj: Vec<usize>,
}

fn build_mesh_from_faces(vertices: Vec<Vec3>, faces: &[[usize; 3]]) -> TestMesh {
    let point_adj: Vec<usize> = (0..vertices.len()).collect();
    let mut tri_adj = Vec::with_capacity(faces.len() * 3);
    let mut edges = BTreeSet::new();
    for &[a, b, c] in faces {
        tri_adj.extend_from_slice(&[a, b, c]);
        for (u, v) in [(a, b), (b, c), (c, a)] {
            let key = if u < v { (u, v) } else { (v, u) };
            edges.insert(key);
        }
    }
    let mut edge_adj = Vec::with_capacity(edges.len() * 2);
    for (u, v) in edges {
        edge_adj.push(u);
        edge_adj.push(v);
    }
    TestMesh {
        vertices,
        point_adj,
        edge_adj,
        tri_adj,
    }
}

pub fn make_icosphere(subdiv: usize) -> TestMesh {
    let t = (1.0 + 5.0_f64.sqrt()) * 0.5;
    let raw = [
        [-1.0, t, 0.0],
        [1.0, t, 0.0],
        [-1.0, -t, 0.0],
        [1.0, -t, 0.0],
        [0.0, -1.0, t],
        [0.0, 1.0, t],
        [0.0, -1.0, -t],
        [0.0, 1.0, -t],
        [t, 0.0, -1.0],
        [t, 0.0, 1.0],
        [-t, 0.0, -1.0],
        [-t, 0.0, 1.0],
    ];
    let mut verts: Vec<Vec3> = raw
        .iter()
        .map(|&p| Vec3::new(p[0], p[1], p[2]).normalized())
        .collect();
    let mut faces: Vec<[usize; 3]> = vec![
        [0, 11, 5],
        [0, 5, 1],
        [0, 1, 7],
        [0, 7, 10],
        [0, 10, 11],
        [1, 5, 9],
        [5, 11, 4],
        [11, 10, 2],
        [10, 7, 6],
        [7, 1, 8],
        [3, 9, 4],
        [3, 4, 2],
        [3, 2, 6],
        [3, 6, 8],
        [3, 8, 9],
        [4, 9, 5],
        [2, 4, 11],
        [6, 2, 10],
        [8, 6, 7],
        [9, 8, 1],
    ];

    for _ in 0..subdiv {
        let mut mid_cache: BTreeMap<(usize, usize), usize> = BTreeMap::new();
        let mut next_faces = Vec::with_capacity(faces.len() * 4);
        let mut get_mid = |u: usize, v: usize, verts: &mut Vec<Vec3>| -> usize {
            let key = if u < v { (u, v) } else { (v, u) };
            if let Some(&idx) = mid_cache.get(&key) {
                return idx;
            }
            let p = ((verts[u] + verts[v]) * 0.5).normalized();
            let idx = verts.len();
            verts.push(p);
            mid_cache.insert(key, idx);
            idx
        };
        for [a, b, c] in faces {
            let ab = get_mid(a, b, &mut verts);
            let bc = get_mid(b, c, &mut verts);
            let ca = get_mid(c, a, &mut verts);
            next_faces.push([a, ab, ca]);
            next_faces.push([b, bc, ab]);
            next_faces.push([c, ca, bc]);
            next_faces.push([ab, bc, ca]);
        }
        faces = next_faces;
    }

    build_mesh_from_faces(verts, &faces)
}

pub fn make_torus(major_segs: usize, minor_segs: usize, r_major: f64, r_minor: f64) -> TestMesh {
    let mut verts = Vec::with_capacity(major_segs * minor_segs);
    for i in 0..major_segs {
        let u = (i as f64 / major_segs as f64) * std::f64::consts::TAU;
        let cu = u.cos();
        let su = u.sin();
        for j in 0..minor_segs {
            let v = (j as f64 / minor_segs as f64) * std::f64::consts::TAU;
            let cv = v.cos();
            let sv = v.sin();
            let ring = r_major + r_minor * cv;
            verts.push(Vec3::new(ring * cu, ring * su, r_minor * sv));
        }
    }
    let mut faces = Vec::with_capacity(major_segs * minor_segs * 2);
    for i in 0..major_segs {
        let i1 = (i + 1) % major_segs;
        for j in 0..minor_segs {
            let j1 = (j + 1) % minor_segs;
            let v00 = i * minor_segs + j;
            let v10 = i1 * minor_segs + j;
            let v11 = i1 * minor_segs + j1;
            let v01 = i * minor_segs + j1;
            faces.push([v00, v10, v11]);
            faces.push([v00, v11, v01]);
        }
    }
    build_mesh_from_faces(verts, &faces)
}

pub fn random_points_in_bounds(vertices: &[Vec3], count: usize, seed: u64) -> Vec<Vec3> {
    let mut lo = vertices[0];
    let mut hi = vertices[0];
    for &v in vertices {
        lo = lo.min(v);
        hi = hi.max(v);
    }
    let mut rng = SplitMix64::new(seed);
    let mut pts = Vec::with_capacity(count);
    for _ in 0..count {
        pts.push(Vec3::new(
            rng.next_f64_in(lo.x(), hi.x()),
            rng.next_f64_in(lo.y(), hi.y()),
            rng.next_f64_in(lo.z(), hi.z()),
        ));
    }
    pts
}

pub fn unpermuted_view<'a, const N: usize>(
    vertices: &'a [Vec3],
    adjacency: &'a [usize],
    identity: &'a [usize],
) -> PermutedSimplexView<'a, N> {
    PermutedSimplexView::new(vertices, adjacency, identity)
}

pub fn assert_nearest_equivalence<const N: usize, T: SpatialTree<N>>(
    tree: &T,
    vertices: &[Vec3],
    adj: &[usize],
    queries: &[Vec3],
    eps: f64,
) {
    let n_simplices = adj.len() / N;
    let identity: Vec<usize> = (0..n_simplices).collect();
    let view = unpermuted_view::<N>(vertices, adj, &identity);

    for &q in queries {
        let query = [q];
        let (bid, bdist) = tree
            .find_nearest_with_dist(&query)
            .expect("tree returned None on non-empty mesh");
        let (ref_id, ref_dist) = brute_force_nearest(&query, &view)
            .expect("brute force returned None on non-empty mesh");

        let exact_bdist = test_simplex_pair(&query, &view.get_simplex(bid));
        let exact_ref = test_simplex_pair(&query, &view.get_simplex(ref_id));
        assert!(
            (ref_dist - exact_ref).abs() < eps,
            "brute dist mismatch: ref_dist={ref_dist}, exact_ref={exact_ref}"
        );
        assert!(
            (bdist - exact_bdist).abs() < eps,
            "returned dist mismatch: bdist={bdist}, exact_bdist={exact_bdist}"
        );
        assert!(
            (exact_bdist - exact_ref).abs() < eps,
            "nearest distance mismatch: bid={bid} (d={exact_bdist}), ref_id={ref_id} (d={exact_ref})"
        );
    }
}

pub fn assert_neighbors_equivalence<const N: usize, T: SpatialTree<N>>(
    tree: &T,
    vertices: &[Vec3],
    adj: &[usize],
    queries: &[Vec3],
    tol: f64,
) {
    let n_simplices = adj.len() / N;
    let identity: Vec<usize> = (0..n_simplices).collect();
    let view = unpermuted_view::<N>(vertices, adj, &identity);

    for &q in queries {
        let query = [q];
        let mut got = tree.find_neighbors(&query, tol);
        let mut expected = brute_force_neighbors(&query, &view, tol);
        got.sort_unstable();
        got.dedup();
        expected.sort_unstable();
        expected.dedup();
        assert_eq!(got, expected, "neighbor set mismatch for query {q:?}, tol={tol}");
    }
}
