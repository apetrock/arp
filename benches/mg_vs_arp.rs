use std::cmp::Ordering;
use std::collections::hash_map::Entry;
use std::collections::{BTreeSet, BinaryHeap, HashMap, VecDeque};
use std::hint::black_box;
use std::time::Duration;

use arp::radix_tree::{build_pyramid_same, make_hash_tree, traverse_dfs, UNULL};
use arp::{
    AabbProximityIndex, BvhProximityIndex, BvhTree, Extents, Morton64, Vec3 as ArpVec3,
};
use asawa::math::point_point_dist;
use asawa::{
    ccd_edge_edge_interval, ccd_vertex_face_interval, BruteForceIndex, MgConfig, MgHierarchy,
    MgLevel, MgProximityIndex, ProximityIndex, Shell, Vec3,
};
use criterion::{criterion_group, criterion_main, BenchmarkId, Criterion};

#[derive(Clone, Copy, Debug, PartialEq)]
struct OrdF64(f64);

impl Eq for OrdF64 {}

impl Ord for OrdF64 {
    fn cmp(&self, other: &Self) -> Ordering {
        self.0.total_cmp(&other.0)
    }
}

impl PartialOrd for OrdF64 {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
struct BvhPqItem {
    lb: OrdF64,
    cid: usize,
}

impl Ord for BvhPqItem {
    fn cmp(&self, other: &Self) -> Ordering {
        other.lb.cmp(&self.lb).then_with(|| self.cid.cmp(&other.cid))
    }
}

impl PartialOrd for BvhPqItem {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

#[inline]
fn to_arp(p: Vec3) -> ArpVec3<f64> {
    ArpVec3::new(p.x(), p.y(), p.z())
}

fn make_pinched_figure8_torus(nu: usize, nv: usize, minor_r: f64, gap: f64) -> Shell {
    let mut torus = Shell::torus(nu, nv, 1.0, minor_r);
    let a = minor_r + 0.5 * gap;
    let rx = 1.15_f64;
    let ry = 1.65_f64;
    let tau = 2.0 * std::f64::consts::PI;

    for i in 0..nu {
        let u = tau * (i as f64) / (nu as f64);
        let cu = u.cos();
        let su = u.sin();
        let s2 = su * su;
        let r = a + (rx - a) * s2;
        let xc = cu * r;
        let yc = ry * su;
        let dx = -su * r + cu * (rx - a) * 2.0 * su * cu;
        let dy = ry * cu;
        let len = (dx * dx + dy * dy).sqrt();
        let nx = dy / len;
        let ny = -dx / len;

        for j in 0..nv {
            let v = tau * (j as f64) / (nv as f64);
            let cv = v.cos();
            let sv = v.sin();
            torus.positions[i * nv + j] =
                Vec3::new(xc + minor_r * cv * nx, yc + minor_r * cv * ny, minor_r * sv);
        }
    }
    torus
}

fn figure8_waist_disp(positions: &[Vec3], gap: f64) -> Vec<Vec3> {
    positions
        .iter()
        .map(|p| {
            let dir = if p.0[0] >= 0.0 { -1.0 } else { 1.0 };
            let w = (-p.0[1] * p.0[1] / 0.35).exp();
            Vec3::new(dir * gap * w, 0.0, 0.0)
        })
        .collect()
}

fn bounded_bfs_l0(l0: &MgLevel, start: usize, r_excl: usize) -> HashMap<usize, usize> {
    let mut dist = HashMap::new();
    dist.insert(start, 0usize);
    if r_excl == 0 {
        return dist;
    }
    let mut q = VecDeque::new();
    q.push_back((start, 0usize));
    while let Some((u, d)) = q.pop_front() {
        if d >= r_excl {
            continue;
        }
        for &v in &l0.adj_idx[l0.adj_ptr[u]..l0.adj_ptr[u + 1]] {
            if let Entry::Vacant(e) = dist.entry(v) {
                e.insert(d + 1);
                q.push_back((v, d + 1));
            }
        }
    }
    dist
}

fn arp_bvh_nearest_distant(
    tree: &BvhTree<1>,
    l0: &MgLevel,
    q: usize,
    r_excl: usize,
) -> Option<(usize, f64)> {
    let excl = bounded_bfs_l0(l0, q, r_excl);
    let qp = l0.positions[q];
    let q_arp = to_arp(qp);

    if tree.leaf_nodes.is_empty() {
        return None;
    }
    if tree.internal_nodes.is_empty() {
        let mut best: Option<(usize, f64)> = None;
        for &vid in &tree.indices {
            if excl.contains_key(&vid) {
                continue;
            }
            let d = point_point_dist(qp, l0.positions[vid]);
            if best.is_none_or(|(bi, bd)| d < bd || (d == bd && vid < bi)) {
                best = Some((vid, d));
            }
        }
        return best;
    }

    let mut pq = BinaryHeap::new();
    let root_lb = tree.bvh.internal[0].min_distance_to_point(q_arp);
    pq.push(BvhPqItem {
        lb: OrdF64(root_lb),
        cid: 0,
    });
    let mut best: Option<(usize, f64)> = None;

    while let Some(BvhPqItem { lb, cid }) = pq.pop() {
        if best.is_some_and(|(_, bd)| lb.0 > bd) {
            break;
        }
        let cnode = &tree.internal_nodes[cid];
        if cnode.split == UNULL {
            continue;
        }

        if cnode.left_leaf() {
            let vid = tree.indices[cnode.start];
            if !excl.contains_key(&vid) {
                let d = point_point_dist(qp, l0.positions[vid]);
                if best.is_none_or(|(bi, bd)| d < bd || (d == bd && vid < bi)) {
                    best = Some((vid, d));
                }
            }
        } else {
            let child = cnode.split;
            let clb = tree.bvh.internal[child].min_distance_to_point(q_arp);
            if best.is_none_or(|(_, bd)| clb <= bd) {
                pq.push(BvhPqItem {
                    lb: OrdF64(clb),
                    cid: child,
                });
            }
        }

        if cnode.right_leaf() {
            let vid = tree.indices[cnode.end];
            if !excl.contains_key(&vid) {
                let d = point_point_dist(qp, l0.positions[vid]);
                if best.is_none_or(|(bi, bd)| d < bd || (d == bd && vid < bi)) {
                    best = Some((vid, d));
                }
            }
        } else {
            let child = cnode.split + 1;
            let clb = tree.bvh.internal[child].min_distance_to_point(q_arp);
            if best.is_none_or(|(_, bd)| clb <= bd) {
                pq.push(BvhPqItem {
                    lb: OrdF64(clb),
                    cid: child,
                });
            }
        }
    }

    best
}

fn arp_bvh_ee_ccd(
    l0: &MgLevel,
    edges: &[[usize; 2]],
    disp: &[Vec3],
    r_excl: usize,
    tol: f64,
) -> Vec<(usize, usize)> {
    let mut exts = Vec::with_capacity(edges.len());
    let mut coms = Vec::with_capacity(edges.len());
    for &[u, v] in edges {
        let p0 = l0.positions[u];
        let p1 = l0.positions[v];
        let q0 = p0 + disp[u];
        let q1 = p1 + disp[v];
        let ext = Extents::empty()
            .expand_point(to_arp(p0))
            .expand_point(to_arp(p1))
            .expand_point(to_arp(q0))
            .expand_point(to_arp(q1));
        coms.push(ext.center());
        exts.push(ext);
    }

    let (_, indices, internal_nodes, leaf_nodes) = make_hash_tree::<f64, Morton64>(&coms);
    let leaf_exts: Vec<Extents<f64>> = indices.iter().map(|&idx| exts[idx]).collect();
    let internal_exts = build_pyramid_same(
        &leaf_exts,
        &internal_nodes,
        &leaf_nodes,
        |a, b| a.expand_extents(*b),
        Extents::empty(),
    );

    let mut lazy_bfs: Vec<Option<HashMap<usize, usize>>> = vec![None; l0.positions.len()];
    let mut hits = Vec::new();
    let pad = tol + 1e-12;

    for (i, &ext_i) in exts.iter().enumerate() {
        let [u1, v1] = edges[i];
        let query_ext = ext_i.inflate(pad);
        let mut candidates = Vec::new();
        if internal_nodes.is_empty() {
            for &j in &indices {
                if j > i && query_ext.overlap(exts[j]) {
                    candidates.push(j);
                }
            }
        } else {
            traverse_dfs(
                &internal_nodes,
                &leaf_nodes,
                |_, _| {},
                |_, leaf_id, _| {
                    let j = indices[leaf_id];
                    if j > i && query_ext.overlap(leaf_exts[leaf_id]) {
                        candidates.push(j);
                    }
                },
                |cid, _| query_ext.overlap(internal_exts[cid]),
            );
        }

        for j in candidates {
            let [u2, v2] = edges[j];
            if u1 == u2 || u1 == v2 || v1 == u2 || v1 == v2 {
                continue;
            }
            if ccd_edge_edge_interval(
                l0.positions[u1],
                l0.positions[v1],
                disp[u1],
                disp[v1],
                l0.positions[u2],
                l0.positions[v2],
                disp[u2],
                disp[v2],
                tol,
                0.0,
                1.0,
            )
            .is_none()
            {
                continue;
            }
            if r_excl > 0 {
                let bu = lazy_bfs[u1].get_or_insert_with(|| bounded_bfs_l0(l0, u1, r_excl));
                if bu.contains_key(&u2) || bu.contains_key(&v2) {
                    continue;
                }
                let bv = lazy_bfs[v1].get_or_insert_with(|| bounded_bfs_l0(l0, v1, r_excl));
                if bv.contains_key(&u2) || bv.contains_key(&v2) {
                    continue;
                }
            }
            hits.push((i, j));
        }
    }

    hits.sort_unstable();
    hits.dedup();
    hits
}

fn arp_bvh_vf_ccd(
    l0: &MgLevel,
    faces: &[[usize; 3]],
    disp: &[Vec3],
    r_excl: usize,
    tol: f64,
) -> Vec<(usize, usize)> {
    let mut exts = Vec::with_capacity(faces.len());
    let mut coms = Vec::with_capacity(faces.len());
    for &[a, b, c] in faces {
        let pa = l0.positions[a];
        let pb = l0.positions[b];
        let pc = l0.positions[c];
        let ext = Extents::empty()
            .expand_point(to_arp(pa))
            .expand_point(to_arp(pb))
            .expand_point(to_arp(pc))
            .expand_point(to_arp(pa + disp[a]))
            .expand_point(to_arp(pb + disp[b]))
            .expand_point(to_arp(pc + disp[c]));
        coms.push(ext.center());
        exts.push(ext);
    }

    let (_, indices, internal_nodes, leaf_nodes) = make_hash_tree::<f64, Morton64>(&coms);
    let leaf_exts: Vec<Extents<f64>> = indices.iter().map(|&idx| exts[idx]).collect();
    let internal_exts = build_pyramid_same(
        &leaf_exts,
        &internal_nodes,
        &leaf_nodes,
        |a, b| a.expand_extents(*b),
        Extents::empty(),
    );

    let mut lazy_bfs: Vec<Option<HashMap<usize, usize>>> = vec![None; l0.positions.len()];
    let mut hits = Vec::new();
    let pad = tol + 1e-12;

    for v in 0..l0.positions.len() {
        let pv = l0.positions[v];
        let dv = disp[v];
        let v_ext = Extents::empty()
            .expand_point(to_arp(pv))
            .expand_point(to_arp(pv + dv))
            .inflate(pad);

        let mut candidates = Vec::new();
        if internal_nodes.is_empty() {
            for &fi in &indices {
                if v_ext.overlap(exts[fi]) {
                    candidates.push(fi);
                }
            }
        } else {
            traverse_dfs(
                &internal_nodes,
                &leaf_nodes,
                |_, _| {},
                |_, leaf_id, _| {
                    if v_ext.overlap(leaf_exts[leaf_id]) {
                        candidates.push(indices[leaf_id]);
                    }
                },
                |cid, _| v_ext.overlap(internal_exts[cid]),
            );
        }

        for fi in candidates {
            let [f0, f1, f2] = faces[fi];
            if v == f0 || v == f1 || v == f2 {
                continue;
            }
            if ccd_vertex_face_interval(
                pv,
                dv,
                l0.positions[f0],
                l0.positions[f1],
                l0.positions[f2],
                disp[f0],
                disp[f1],
                disp[f2],
                tol,
                0.0,
                1.0,
            )
            .is_none()
            {
                continue;
            }
            if r_excl > 0 {
                let bv = lazy_bfs[v].get_or_insert_with(|| bounded_bfs_l0(l0, v, r_excl));
                if bv.contains_key(&f0) || bv.contains_key(&f1) || bv.contains_key(&f2) {
                    continue;
                }
            }
            hits.push((v, fi));
        }
    }

    hits.sort_unstable();
    hits.dedup();
    hits
}

fn configure_group<'a>(
    c: &'a mut Criterion,
    name: &str,
) -> criterion::BenchmarkGroup<'a, criterion::measurement::WallTime> {
    let mut g = c.benchmark_group(name);
    g.sample_size(20);
    g.warm_up_time(Duration::from_millis(500));
    g.measurement_time(Duration::from_secs(2));
    g
}

fn bench_proximity_build_and_refit(c: &mut Criterion) {
    let mut g = configure_group(c, "proximity_build_and_refit");
    for subdiv in [4usize, 5usize] {
        let shell = Shell::icosphere(Vec3::ZERO, 1.0, subdiv);
        let verts = &shell.positions;
        let (face_adj, _) = shell.face_vert_ids_and_map();
        let faces = face_adj.len() / 3;
        let deformed: Vec<Vec3> = verts
            .iter()
            .enumerate()
            .map(|(i, &p)| Vec3::new(p.x() * 1.05, p.y() * 0.96, p.z() + 0.03 * (i as f64).sin()))
            .collect();

        g.bench_with_input(BenchmarkId::new("arp_bvh_build", faces), &faces, |b, _| {
            b.iter(|| {
                let mut idx = BvhProximityIndex::<3>::default();
                idx.update(black_box(verts), black_box(&face_adj));
                idx
            });
        });

        g.bench_with_input(BenchmarkId::new("arp_aabb_build", faces), &faces, |b, _| {
            b.iter(|| {
                let mut idx = AabbProximityIndex::<3>::default();
                idx.update(black_box(verts), black_box(&face_adj));
                idx
            });
        });

        g.bench_with_input(BenchmarkId::new("mg_cold_build", faces), &faces, |b, _| {
            b.iter(|| {
                let mut idx = MgProximityIndex::<3>::default();
                idx.update(black_box(verts), black_box(&face_adj));
                idx
            });
        });

        let mut mg_pre = MgProximityIndex::<3>::default();
        mg_pre.update(verts, &face_adj);
        g.bench_with_input(BenchmarkId::new("mg_incremental_refit", faces), &faces, |b, _| {
            b.iter(|| {
                mg_pre.update(black_box(&deformed), black_box(&face_adj));
            });
        });
    }
    g.finish();
}

fn bench_proximity_queries(c: &mut Criterion) {
    let mut g = configure_group(c, "proximity_queries_100");
    let queries: Vec<Vec3> = (0..100)
        .map(|k| {
            let a = (k as f64) * 0.73;
            let b = (k as f64) * 1.19;
            Vec3::new(1.02 * a.cos() * b.sin(), 1.02 * a.sin() * b.sin(), 1.02 * b.cos())
        })
        .collect();
    let tol = 0.18;

    for subdiv in [4usize, 5usize] {
        let shell = Shell::icosphere(Vec3::ZERO, 1.0, subdiv);
        let verts = &shell.positions;
        let (face_adj, _) = shell.face_vert_ids_and_map();
        let faces = face_adj.len() / 3;

        let mut bf = BruteForceIndex::<3>::new();
        let mut bvh = BvhProximityIndex::<3>::default();
        let mut aabb = AabbProximityIndex::<3>::default();
        let mut mg = MgProximityIndex::<3>::default();
        bf.update(verts, &face_adj);
        bvh.update(verts, &face_adj);
        aabb.update(verts, &face_adj);
        mg.update(verts, &face_adj);

        g.bench_with_input(BenchmarkId::new("brute_force", faces), &faces, |b, _| {
            b.iter(|| {
                let mut acc = 0usize;
                for &q in &queries {
                    acc += bf.find_point_neighbors(black_box(q), tol).len();
                    acc += bf.find_nearest_point(black_box(q)).unwrap().0;
                }
                acc
            });
        });

        g.bench_with_input(BenchmarkId::new("arp_bvh", faces), &faces, |b, _| {
            b.iter(|| {
                let mut acc = 0usize;
                for &q in &queries {
                    acc += bvh.find_point_neighbors(black_box(q), tol).len();
                    acc += bvh.find_nearest_point(black_box(q)).unwrap().0;
                }
                acc
            });
        });

        g.bench_with_input(BenchmarkId::new("arp_aabb", faces), &faces, |b, _| {
            b.iter(|| {
                let mut acc = 0usize;
                for &q in &queries {
                    acc += aabb.find_point_neighbors(black_box(q), tol).len();
                    acc += aabb.find_nearest_point(black_box(q)).unwrap().0;
                }
                acc
            });
        });

        g.bench_with_input(BenchmarkId::new("mg", faces), &faces, |b, _| {
            b.iter(|| {
                let mut acc = 0usize;
                for &q in &queries {
                    acc += mg.find_point_neighbors(black_box(q), tol).len();
                    acc += mg.find_nearest_point(black_box(q)).unwrap().0;
                }
                acc
            });
        });
    }
    g.finish();
}

fn bench_topo_distant_nn(c: &mut Criterion) {
    let mut g = configure_group(c, "topo_distant_nn_50q");
    let r_excl = 8usize;
    let gap = 0.03_f64;

    for (nu, nv) in [(48usize, 16usize), (96, 32)] {
        let torus = make_pinched_figure8_torus(nu, nv, 0.22, gap);
        let mg = MgHierarchy::from_shell(&torus, MgConfig::default());
        let l0 = &mg.levels[0];
        let n = l0.positions.len();

        let arp_verts: Vec<ArpVec3<f64>> = l0.positions.iter().copied().map(to_arp).collect();
        let vert_adj: Vec<usize> = (0..n).collect();
        let tree_verts = BvhTree::<1>::from_mesh(&arp_verts, &vert_adj);

        let step = (n / 48).max(1);
        let mut queries: Vec<usize> = (0..n).step_by(step).take(48).collect();
        queries.push(nv / 2);
        queries.push((nu / 2) * nv + nv / 2);

        // Verify 3-way parity once outside the benchmark loop.
        for &q in &queries {
            let mg_r = mg.nearest_topologically_distant(q, r_excl).0.unwrap();
            let arp_r = arp_bvh_nearest_distant(&tree_verts, l0, q, r_excl).unwrap();
            assert_eq!(mg_r.0, arp_r.0);
            assert!((mg_r.1 - arp_r.1).abs() < 1e-12);
        }

        g.bench_with_input(BenchmarkId::new("mg_hierarchy", n), &n, |b, _| {
            b.iter(|| {
                let mut acc = 0usize;
                for &q in &queries {
                    acc += mg
                        .nearest_topologically_distant(black_box(q), r_excl)
                        .0
                        .map_or(0, |x| x.0);
                }
                acc
            });
        });

        g.bench_with_input(BenchmarkId::new("arp_bvh_plus_bfs", n), &n, |b, _| {
            b.iter(|| {
                let mut acc = 0usize;
                for &q in &queries {
                    acc += arp_bvh_nearest_distant(&tree_verts, l0, black_box(q), r_excl)
                        .map_or(0, |x| x.0);
                }
                acc
            });
        });

        g.bench_with_input(BenchmarkId::new("brute_force_plus_bfs", n), &n, |b, _| {
            b.iter(|| {
                let mut acc = 0usize;
                for &q in &queries {
                    let excl = bounded_bfs_l0(l0, black_box(q), r_excl);
                    let qp = l0.positions[q];
                    let mut best: Option<(usize, f64)> = None;
                    for (y, &py) in l0.positions.iter().enumerate() {
                        if excl.contains_key(&y) {
                            continue;
                        }
                        let d = point_point_dist(qp, py);
                        if best.is_none_or(|(bi, bd)| d < bd || (d == bd && y < bi)) {
                            best = Some((y, d));
                        }
                    }
                    acc += best.map_or(0, |x| x.0);
                }
                acc
            });
        });
    }
    g.finish();
}

fn bench_tight_inclusion_ccd(c: &mut Criterion) {
    let mut g = configure_group(c, "tight_inclusion_ccd");
    let r_excl = 8usize;
    let gap = 0.03_f64;

    for (nu, nv) in [(48usize, 16usize), (96, 32)] {
        let torus = make_pinched_figure8_torus(nu, nv, 0.22, gap);
        let mg = MgHierarchy::from_shell(&torus, MgConfig::default());
        let l0 = &mg.levels[0];
        let n = l0.positions.len();
        let disp = figure8_waist_disp(&l0.positions, gap);
        let (e_flat, _) = torus.edge_vert_ids_and_map();
        let (f_flat, _) = torus.face_vert_ids_and_map();
        let edges: Vec<[usize; 2]> = e_flat.as_chunks::<2>().0.to_vec();
        let faces: Vec<[usize; 3]> = f_flat.as_chunks::<3>().0.to_vec();

        // Verify exact EE and VF hit-set parity against arp swept-AABB BVH before timing.
        let mg_ee: BTreeSet<(usize, usize)> = mg
            .self_ccd_edge_edge(&edges, &disp, r_excl, 0.0)
            .0
            .into_iter()
            .map(|h| (h.edge_a, h.edge_b))
            .collect();
        let arp_ee: BTreeSet<(usize, usize)> = arp_bvh_ee_ccd(l0, &edges, &disp, r_excl, 0.0)
            .into_iter()
            .collect();
        assert_eq!(mg_ee, arp_ee, "EE CCD parity mismatch V={n}");

        let mg_vf: BTreeSet<(usize, usize)> = mg
            .self_ccd_vertex_face(&faces, &disp, r_excl, 0.0)
            .0
            .into_iter()
            .map(|h| (h.vert, h.face))
            .collect();
        let arp_vf: BTreeSet<(usize, usize)> = arp_bvh_vf_ccd(l0, &faces, &disp, r_excl, 0.0)
            .into_iter()
            .collect();
        assert_eq!(mg_vf, arp_vf, "VF CCD parity mismatch V={n}");

        g.bench_with_input(BenchmarkId::new("mg_ee_ccd", n), &n, |b, _| {
            b.iter(|| mg.self_ccd_edge_edge(black_box(&edges), black_box(&disp), r_excl, 0.0).0.len());
        });

        g.bench_with_input(BenchmarkId::new("mg_ee_ccd_with_build", n), &n, |b, _| {
            b.iter(|| {
                let h = MgHierarchy::from_shell(black_box(&torus), MgConfig::default());
                h.self_ccd_edge_edge(black_box(&edges), black_box(&disp), r_excl, 0.0).0.len()
            });
        });

        g.bench_with_input(BenchmarkId::new("arp_bvh_ee_ccd", n), &n, |b, _| {
            b.iter(|| arp_bvh_ee_ccd(l0, black_box(&edges), black_box(&disp), r_excl, 0.0).len());
        });

        g.bench_with_input(BenchmarkId::new("mg_vf_ccd", n), &n, |b, _| {
            b.iter(|| mg.self_ccd_vertex_face(black_box(&faces), black_box(&disp), r_excl, 0.0).0.len());
        });

        g.bench_with_input(BenchmarkId::new("mg_vf_ccd_with_build", n), &n, |b, _| {
            b.iter(|| {
                let h = MgHierarchy::from_shell(black_box(&torus), MgConfig::default());
                h.self_ccd_vertex_face(black_box(&faces), black_box(&disp), r_excl, 0.0).0.len()
            });
        });

        g.bench_with_input(BenchmarkId::new("arp_bvh_vf_ccd", n), &n, |b, _| {
            b.iter(|| arp_bvh_vf_ccd(l0, black_box(&faces), black_box(&disp), r_excl, 0.0).len());
        });
    }
    g.finish();
}

criterion_group!(
    benches,
    bench_proximity_build_and_refit,
    bench_proximity_queries,
    bench_topo_distant_nn,
    bench_tight_inclusion_ccd
);
criterion_main!(benches);
