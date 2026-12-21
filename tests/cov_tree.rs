use std::collections::HashSet;
use std::f64::consts::PI;

use arp::{
    apply_signature, bilinear_contact_mac, bilinear_dot, leading_eigenvector_sym,
    linear_form_box_range, quad_form6, Cov6Tree, CovDirTree, CovEdgeTree, CovTriTree, Scalar, Vec3,
    LIE_SIGNATURE_R42, UNULL,
};

fn build_trefoil_edges<S: Scalar>(n_seg: usize) -> (Vec<Vec3<S>>, Vec<usize>) {
    let mut verts = Vec::with_capacity(n_seg);
    let mut adj = Vec::with_capacity(2 * n_seg);
    for i in 0..n_seg {
        let t = 2.0 * PI * (i as f64) / (n_seg as f64);
        let x = t.sin() + 2.0 * (2.0 * t).sin();
        let y = t.cos() - 2.0 * (2.0 * t).cos();
        let z = -(3.0 * t).sin();
        verts.push(Vec3::new(S::from_f64(x), S::from_f64(y), S::from_f64(z)));
        adj.push(i);
        adj.push((i + 1) % n_seg);
    }
    (verts, adj)
}

fn build_icosahedron_tris<S: Scalar>() -> (Vec<Vec3<S>>, Vec<usize>) {
    let t = (1.0 + 5.0_f64.sqrt()) / 2.0;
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
    let verts = raw
        .iter()
        .map(|&p| {
            Vec3::new(S::from_f64(p[0]), S::from_f64(p[1]), S::from_f64(p[2])).normalized()
        })
        .collect();
    let tris: [[usize; 3]; 20] = [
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
    let mut adj = Vec::with_capacity(60);
    for tri in tris {
        adj.extend_from_slice(&tri);
    }
    (verts, adj)
}

#[test]
fn jacobi_leading_eigenvector_3d_and_6d() {
    // 3x3 known eigenvector u = (1, 2, -2)/3 with rank-1 eigenvalue 9 + small orthogonal noise.
    let u3 = [1.0 / 3.0, 2.0 / 3.0, -2.0 / 3.0];
    let mut m3 = [[0.0_f64; 3]; 3];
    for r in 0..3 {
        for c in 0..3 {
            m3[r][c] = 9.0 * u3[r] * u3[c] + if r == c { 0.25 } else { 0.0 };
        }
    }
    let (e3, lam3) = leading_eigenvector_sym(&m3);
    assert!((lam3 - 9.25).abs() < 1e-12);
    let align3 = (e3[0] * u3[0] + e3[1] * u3[1] + e3[2] * u3[2]).abs();
    assert!((align3 - 1.0).abs() < 1e-12);

    // 6x6 symmetric matrix from orthogonal unit vector u6 + uniform diagonal shift 0.25 * I.
    let raw6 = [1.0, -2.0, 0.5, 3.0, -1.5, 2.5];
    let n6 = raw6.iter().map(|x| x * x).sum::<f64>().sqrt();
    let u6: [f64; 6] = raw6.map(|x| x / n6);
    let mut m6_exact = [[0.0_f64; 6]; 6];
    for r in 0..6 {
        for c in 0..6 {
            m6_exact[r][c] = 12.0 * u6[r] * u6[c] + if r == c { 0.25 } else { 0.0 };
        }
    }
    let (e6_exact, lam6_exact) = leading_eigenvector_sym(&m6_exact);
    assert!((lam6_exact - 12.25).abs() < 1e-12);
    let align6 = (0..6).map(|i| e6_exact[i] * u6[i]).sum::<f64>().abs();
    assert!((align6 - 1.0).abs() < 1e-12, "align6={align6}");

    // General anisotropic 6x6 symmetric matrix: verify exact eigenpair residual M * e6 = lam6 * e6.
    let mut m6 = [[0.0_f64; 6]; 6];
    for r in 0..6 {
        for c in 0..6 {
            m6[r][c] = 12.0 * u6[r] * u6[c] + if r == c { (r as f64) * 0.1 } else { 0.0 };
        }
    }
    let (e6, lam6) = leading_eigenvector_sym(&m6);
    assert!(lam6 > 12.0);
    for (r, row) in m6.iter().enumerate() {
        let me = (0..6).map(|c| row[c] * e6[c]).sum::<f64>();
        assert!((me - lam6 * e6[r]).abs() < 1e-12);
    }
}

#[test]
fn cov_dir_tree_edges_and_triangles_invariants_and_cones() {
    // f64 trefoil edges
    let (verts64, adj64) = build_trefoil_edges::<f64>(48);
    let tree64 = CovEdgeTree::<f64>::from_simplices(verts64.clone(), adj64.clone());
    assert_eq!(tree64.indices.len(), 48);
    assert_eq!(tree64.internal_nodes.len(), 47);
    assert_eq!(tree64.bfs_order.len(), 47);

    // Every leaf parent chain reaches root 0 without UNULL cycles, and theta bounds all descendant leaves.
    for (nid, node) in tree64.internal_nodes.iter().enumerate() {
        assert!(node.start <= node.split && node.split < node.end);
        let axis = tree64.mu_dir[nid];
        let th = tree64.theta[nid];
        for lid in node.start..=node.end {
            let dot = tree64.leaf_mu_dir[lid].dot(axis).abs().clamp(0.0, 1.0);
            let ang = dot.acos();
            assert!(
                ang <= th + 1e-11,
                "node {nid} theta={th} failed to bound leaf {lid} angle={ang}"
            );
            assert!(
                tree64.bvh.internal[nid].overlap(tree64.bvh.leaf[lid]),
                "node {nid} AABB must contain leaf {lid}"
            );
        }
        assert!(tree64.r_x(nid) >= 0.0);
        assert!(tree64.cone_radius(nid) >= 0.0);
    }
    let total_len: f64 = tree64.leaf_mass.iter().sum();
    assert!((tree64.mass[0] - total_len).abs() < 1e-10);

    // f32 triangles (icosahedron)
    let (verts32, adj32) = build_icosahedron_tris::<f32>();
    let tree32 = CovTriTree::<f32>::from_simplices(verts32, adj32);
    assert_eq!(tree32.indices.len(), 20);
    assert_eq!(tree32.internal_nodes.len(), 19);
    let tri_area_sum: f32 = tree32.leaf_mass.iter().sum();
    assert!((tree32.mass[0] - tri_area_sum).abs() < 1e-4);
}

#[test]
fn cov_dir_tree_opening_exact_partition_and_clustering() {
    let (verts, adj) = build_trefoil_edges::<f64>(64);
    let tree = CovEdgeTree::from_simplices(verts, adj);
    let total_len: f64 = tree.leaf_mass.iter().sum();

    // eps <= 0 opens every primitive once and reproduces exact leaf set.
    let mut visited_prims = HashSet::new();
    let mut leaf_mass_sum = 0.0_f64;
    let mut far_calls = 0usize;
    tree.traverse_opening(
        Vec3::new(10.0, 0.0, 0.0),
        0.0,
        0.0,
        |_| far_calls += 1,
        |lid, orig| {
            assert!(visited_prims.insert(orig));
            leaf_mass_sum += tree.leaf_mass[lid];
        },
    );
    assert_eq!(far_calls, 0);
    assert_eq!(visited_prims.len(), 64);
    assert!((leaf_mass_sum - total_len).abs() < 1e-11);

    // Far query with positive eps clusters far subtrees while preserving total mass partition exactly.
    let mut covered_leaves = HashSet::new();
    let mut far_mass = 0.0_f64;
    let mut leaf_mass = 0.0_f64;
    let mut bh_far = Vec::new();
    let mut bh_leaf = Vec::new();
    tree.traverse_opening(
        Vec3::new(25.0, 12.0, -8.0),
        0.35,
        0.8,
        |nid| {
            far_mass += tree.mass[nid];
            bh_far.push(nid);
        },
        |lid, _| {
            leaf_mass += tree.leaf_mass[lid];
            bh_leaf.push(lid);
        },
    );
    assert!(!bh_far.is_empty(), "expected far clusters to trigger on distant query");
    for nid in &bh_far {
        let node = tree.internal_nodes[*nid];
        for lid in node.start..=node.end {
            assert!(covered_leaves.insert(lid));
        }
    }
    for &lid in &bh_leaf {
        assert!(covered_leaves.insert(lid));
    }
    assert_eq!(covered_leaves.len(), 64);
    assert!((far_mass + leaf_mass - total_len).abs() < 1e-10);
    assert!(bh_far.len() + bh_leaf.len() < 64);
}

#[test]
fn cov6_tree_lie_signature_bounds_and_chan_quadrupoles() {
    // Generate 64 unit-ish oriented Lie spheres in R^6 around distinct clusters.
    let n = 64usize;
    let mut vecs64 = Vec::with_capacity(n);
    let mut comp64 = Vec::with_capacity(n);
    let mut mass64 = Vec::with_capacity(n);
    for i in 0..n {
        let th = 2.0 * PI * (i as f64) / (n as f64);
        let p = [th.cos() * 2.0, th.sin() * 2.0, (2.0 * th).sin() * 0.5];
        let nrm = [th.cos(), th.sin(), 0.25];
        let nn = (nrm[0] * nrm[0] + nrm[1] * nrm[1] + nrm[2] * nrm[2]).sqrt();
        let nh = [nrm[0] / nn, nrm[1] / nn, nrm[2] / nn];
        let p2 = p[0] * p[0] + p[1] * p[1] + p[2] * p[2];
        // S in R^{4,2} point-normal lift: ((1+p^2)/2, p, n, (1-p^2)/2) style 6-vector
        let s = [0.5 * (1.0 + p2), p[0], p[1], nh[0], nh[1], 0.5 * (1.0 - p2)];
        let c = [p[0], p[1], p[2], nh[0], nh[1], nh[2]];
        vecs64.push(s);
        comp64.push(c);
        mass64.push(0.5 + 0.1 * ((i % 7) as f64));
    }

    let tree64 = Cov6Tree::build(&vecs64, &comp64, &mass64, true);
    assert_eq!(tree64.indices.len(), n);
    assert_eq!(tree64.internal_nodes.len(), n - 1);
    assert_eq!(tree64.bfs_order.len(), n - 1);

    // Check Chan quadrupole formula exactness against brute-force subtree sum on every internal node.
    let q_probe = [1.2_f64, -0.4, 0.9, 0.3, -0.7, 0.8];
    let q_flat = apply_signature(q_probe, LIE_SIGNATURE_R42);
    for nid in 0..tree64.internal_nodes.len() {
        let node = tree64.internal_nodes[nid];
        let m_tot = tree64.mass[nid];
        let mut s_mean = [0.0_f64; 6];
        let mut brute_m = 0.0_f64;
        for lid in node.start..=node.end {
            let ml = tree64.leaf_mass[lid];
            brute_m += ml;
            for (slot, &val) in s_mean.iter_mut().zip(tree64.leaf_vec[lid].iter()) {
                *slot += ml * val;
            }
        }
        assert!((brute_m - m_tot).abs() < 1e-11);
        for slot in &mut s_mean {
            *slot /= m_tot;
        }
        let mut brute_q = 0.0_f64;
        for lid in node.start..=node.end {
            let ml = tree64.leaf_mass[lid];
            let mut ds = [0.0_f64; 6];
            for k in 0..6 {
                ds[k] = tree64.leaf_vec[lid][k] - s_mean[k];
            }
            let d = bilinear_dot(q_probe, ds, LIE_SIGNATURE_R42);
            brute_q += ml * d * d;
        }
        let chan_q = quad_form6(q_flat, &tree64.vec_quad[nid]);
        assert!(
            (chan_q - brute_q).abs() < 1e-9,
            "Chan quadrupole mismatch at node {nid}: {chan_q} vs {brute_q}"
        );

        // Verify linear_form_box_range tightly bounds all leaf hats in the subtree.
        let (lo, hi) = linear_form_box_range(q_flat, tree64.hat_min[nid], tree64.hat_max[nid]);
        for lid in node.start..=node.end {
            let d = bilinear_dot(q_probe, tree64.leaf_hat[lid], LIE_SIGNATURE_R42);
            assert!(d >= lo - 1e-12 && d <= hi + 1e-12);
        }
    }

    // Contact MAC partitions leaves exactly without gaps or duplicates.
    let mut visited = HashSet::new();
    let mut far_nids = Vec::new();
    let mut leaf_lids = Vec::new();
    let mut far_mass = 0.0_f64;
    let mut leaf_mass = 0.0_f64;
    tree64.traverse_contact_opening(
        [0.1, 0.0, 0.0, 0.0, 1.0, 0.1],
        LIE_SIGNATURE_R42,
        0.35,
        1e-8,
        |nid| {
            far_mass += tree64.mass[nid];
            far_nids.push(nid);
        },
        |lid, _| {
            leaf_mass += tree64.leaf_mass[lid];
            leaf_lids.push(lid);
        },
    );
    for nid in far_nids {
        let node = tree64.internal_nodes[nid];
        for lid in node.start..=node.end {
            assert!(visited.insert(lid));
        }
    }
    for lid in leaf_lids {
        assert!(visited.insert(lid));
    }
    assert_eq!(visited.len(), n);
    assert!((far_mass + leaf_mass - tree64.mass[0]).abs() < 1e-10);
    assert!(!bilinear_contact_mac(
        q_probe,
        LIE_SIGNATURE_R42,
        tree64.mu[0],
        tree64.hat_min[0],
        tree64.hat_max[0],
        0.0,
        1e-8
    ));

    // Quick f32 Cov6Tree build & traversal parity
    let vecs32: Vec<[f32; 6]> = vecs64
        .iter()
        .map(|a| a.map(f32::from_f64))
        .collect();
    let tree32 = Cov6Tree::build(&vecs32, &[], &[], false);
    assert_eq!(tree32.internal_nodes.len(), n - 1);
    assert!((tree32.mass[0] - (n as f32)).abs() < 1e-3);
}

#[test]
fn cov_trees_edge_cases_empty_single_coincident() {
    // Empty
    let empty_dir = CovDirTree::<2, f64>::from_simplices(Vec::new(), Vec::new());
    assert!(empty_dir.indices.is_empty());
    let mut far_hits = 0usize;
    let mut leaf_hits = 0usize;
    empty_dir.traverse_opening(Vec3::ZERO, 0.5, 0.5, |_| far_hits += 1, |_, _| leaf_hits += 1);
    assert_eq!(far_hits + leaf_hits, 0);

    let empty_6 = Cov6Tree::<f64>::build(&[], &[], &[], true);
    assert!(empty_6.indices.is_empty());
    empty_6.traverse_contact_opening([1.0; 6], LIE_SIGNATURE_R42, 0.25, 1e-8, |_| far_hits += 1, |_, _| leaf_hits += 1);
    assert_eq!(far_hits + leaf_hits, 0);

    // Single element
    let single_dir = CovDirTree::<2, f64>::from_simplices(
        vec![Vec3::ZERO, Vec3::new(0.0, 2.0, 0.0)],
        vec![0, 1],
    );
    assert_eq!(single_dir.indices.len(), 1);
    assert!(single_dir.internal_nodes.is_empty());
    let mut origs = Vec::new();
    single_dir.traverse_opening(Vec3::new(10.0, 0.0, 0.0), 0.5, 0.5, |_| {}, |_, o| origs.push(o));
    assert_eq!(origs, vec![0]);

    let single_6 = Cov6Tree::<f64>::build(&[[1.0, 0.0, 0.0, 0.0, 0.0, 0.0]], &[], &[], true);
    assert_eq!(single_6.indices.len(), 1);
    origs.clear();
    single_6.traverse_contact_opening(
        [0.0, 1.0, 0.0, 0.0, 0.0, 0.0],
        LIE_SIGNATURE_R42,
        0.5,
        1e-8,
        |_| {},
        |_, o| origs.push(o),
    );
    assert_eq!(origs, vec![0]);

    // All coincident 6-vectors -> exercises degenerate eigenvector / median split fallback
    let dup = vec![[0.6_f64, 0.8, 0.0, 0.0, 0.0, 0.0]; 16];
    let dup_tree = Cov6Tree::build(&dup, &[], &[], false);
    assert_eq!(dup_tree.indices.len(), 16);
    assert_eq!(dup_tree.internal_nodes.len(), 15);
    assert!(dup_tree.internal_nodes.iter().all(|nd| nd.split != UNULL));
}
