use arp::{
    AabbProximityIndex, BruteForceProximityIndex, BvhProximityIndex,
};
use asawa::{
    count_self_intersections, BruteForceIndex, Dynamic, DynamicConfig, MgProximityIndex,
    ProximityIndex, Shell, Vec3,
};
use std::collections::BTreeSet;

fn assert_same_neighbors(a: Vec<usize>, b: Vec<usize>, label: &str) {
    let sa: BTreeSet<usize> = a.into_iter().collect();
    let sb: BTreeSet<usize> = b.into_iter().collect();
    assert_eq!(sa, sb, "neighbor mismatch for {label}");
}

#[test]
fn asawa_proximity_index_parity_edges_and_faces() {
    let shell = Shell::icosphere(Vec3::ZERO, 1.0, 2);
    let verts = &shell.positions;
    let (edge_adj, _) = shell.edge_vert_ids_and_map();
    let (face_adj, _) = shell.face_vert_ids_and_map();

    let mut bf2 = BruteForceIndex::<2>::new();
    let mut bvh2 = BvhProximityIndex::<2>::default();
    let mut aabb2 = AabbProximityIndex::<2>::default();
    let mut bft2 = BruteForceProximityIndex::<2>::default();
    let mut mg2 = MgProximityIndex::<2>::default();
    bf2.update(verts, &edge_adj);
    bvh2.update(verts, &edge_adj);
    aabb2.update(verts, &edge_adj);
    bft2.update(verts, &edge_adj);
    mg2.update(verts, &edge_adj);

    let mut bf3 = BruteForceIndex::<3>::new();
    let mut bvh3 = BvhProximityIndex::<3>::default();
    let mut aabb3 = AabbProximityIndex::<3>::default();
    let mut bft3 = BruteForceProximityIndex::<3>::default();
    let mut mg3 = MgProximityIndex::<3>::default();
    bf3.update(verts, &face_adj);
    bvh3.update(verts, &face_adj);
    aabb3.update(verts, &face_adj);
    bft3.update(verts, &face_adj);
    mg3.update(verts, &face_adj);

    let queries = [
        Vec3::new(0.2, 0.3, 0.9),
        Vec3::new(-0.7, 0.1, 0.4),
        Vec3::new(0.0, 0.0, 0.0),
        Vec3::new(1.1, -0.4, -0.2),
    ];
    let tol = 0.5;

    for &q in &queries {
        assert_same_neighbors(
            bf2.find_point_neighbors(q, tol),
            bvh2.find_point_neighbors(q, tol),
            "point-edge bvh",
        );
        assert_same_neighbors(
            bf2.find_point_neighbors(q, tol),
            aabb2.find_point_neighbors(q, tol),
            "point-edge aabb",
        );
        assert_same_neighbors(
            bf2.find_point_neighbors(q, tol),
            bft2.find_point_neighbors(q, tol),
            "point-edge bft",
        );
        assert_same_neighbors(
            bf2.find_point_neighbors(q, tol),
            mg2.find_point_neighbors(q, tol),
            "point-edge mg",
        );

        assert_same_neighbors(
            bf3.find_point_neighbors(q, tol),
            bvh3.find_point_neighbors(q, tol),
            "point-face bvh",
        );
        assert_same_neighbors(
            bf3.find_point_neighbors(q, tol),
            aabb3.find_point_neighbors(q, tol),
            "point-face aabb",
        );
        assert_same_neighbors(
            bf3.find_point_neighbors(q, tol),
            bft3.find_point_neighbors(q, tol),
            "point-face bft",
        );
        assert_same_neighbors(
            bf3.find_point_neighbors(q, tol),
            mg3.find_point_neighbors(q, tol),
            "point-face mg",
        );

        let (_, d_bf2) = bf2.find_nearest_point(q).unwrap();
        let (_, d_bvh2) = bvh2.find_nearest_point(q).unwrap();
        let (_, d_aabb2) = aabb2.find_nearest_point(q).unwrap();
        let (_, d_mg2) = mg2.find_nearest_point(q).unwrap();
        assert!((d_bf2 - d_bvh2).abs() < 1e-8);
        assert!((d_bf2 - d_aabb2).abs() < 1e-8);
        assert!((d_bf2 - d_mg2).abs() < 1e-8);

        let (_, d_bf3) = bf3.find_nearest_point(q).unwrap();
        let (_, d_bvh3) = bvh3.find_nearest_point(q).unwrap();
        let (_, d_aabb3) = aabb3.find_nearest_point(q).unwrap();
        let (_, d_mg3) = mg3.find_nearest_point(q).unwrap();
        assert!((d_bf3 - d_bvh3).abs() < 1e-8);
        assert!((d_bf3 - d_aabb3).abs() < 1e-8);
        assert!((d_bf3 - d_mg3).abs() < 1e-8);
    }

    for e in 0..(edge_adj.len() / 2).min(10) {
        let a = verts[edge_adj[2 * e]];
        let b = verts[edge_adj[2 * e + 1]];
        assert_same_neighbors(
            bf2.find_edge_neighbors(a, b, tol),
            bvh2.find_edge_neighbors(a, b, tol),
            "edge-edge bvh",
        );
        assert_same_neighbors(
            bf2.find_edge_neighbors(a, b, tol),
            aabb2.find_edge_neighbors(a, b, tol),
            "edge-edge aabb",
        );
        assert_same_neighbors(
            bf2.find_edge_neighbors(a, b, tol),
            mg2.find_edge_neighbors(a, b, tol),
            "edge-edge mg",
        );
        assert_same_neighbors(
            bf3.find_edge_neighbors(a, b, tol),
            bvh3.find_edge_neighbors(a, b, tol),
            "edge-face bvh",
        );
        assert_same_neighbors(
            bf3.find_edge_neighbors(a, b, tol),
            mg3.find_edge_neighbors(a, b, tol),
            "edge-face mg",
        );
    }

    // Exercise fast O(M) incremental envelope refresh (`update` with identical topology).
    let deformed: Vec<Vec3> = verts
        .iter()
        .enumerate()
        .map(|(i, &p)| Vec3::new(p.0[0] * 1.12, p.0[1] * 0.9, p.0[2] + 0.05 * (i as f64).sin()))
        .collect();
    bf2.update(&deformed, &edge_adj);
    mg2.update(&deformed, &edge_adj);
    bf3.update(&deformed, &face_adj);
    mg3.update(&deformed, &face_adj);
    for &q in &queries {
        assert_same_neighbors(
            bf2.find_point_neighbors(q, tol),
            mg2.find_point_neighbors(q, tol),
            "deformed point-edge mg",
        );
        assert_same_neighbors(
            bf3.find_point_neighbors(q, tol),
            mg3.find_point_neighbors(q, tol),
            "deformed point-face mg",
        );
        assert!((bf2.find_nearest_point(q).unwrap().1 - mg2.find_nearest_point(q).unwrap().1).abs() < 1e-8);
        assert!((bf3.find_nearest_point(q).unwrap().1 - mg3.find_nearest_point(q).unwrap().1).abs() < 1e-8);
    }
}

#[test]
fn asawa_dynamic_remesh_with_bvh_and_aabb_backends() {
    let make_kissing = || {
        let s1 = Shell::icosphere(Vec3::new(-1.02, 0.0, 0.0), 1.0, 2);
        let s2 = Shell::icosphere(Vec3::new(1.02, 0.0, 0.0), 1.0, 2);
        Shell::combine(&s1, &s2)
    };

    let cfg = DynamicConfig::default();

    // Run with Morton BvhTree backend
    let mut dyn_bvh = Dynamic::with_indices(
        make_kissing(),
        cfg.clone(),
        Box::new(BvhProximityIndex::<2>::default()),
        Box::new(BvhProximityIndex::<3>::default()),
    );
    for _ in 0..4 {
        dyn_bvh.step();
    }
    let rep_bvh = dyn_bvh.shell.check_invariants(true);
    assert!(rep_bvh.ok, "bvh dynamic invariants failed: {rep_bvh:?}");
    assert_eq!(count_self_intersections(&dyn_bvh.shell), 0);

    // Run with half-space AabbTree backend
    let mut dyn_aabb = Dynamic::with_indices(
        make_kissing(),
        cfg.clone(),
        Box::new(AabbProximityIndex::<2>::default()),
        Box::new(AabbProximityIndex::<3>::default()),
    );
    for _ in 0..4 {
        dyn_aabb.step();
    }
    let rep_aabb = dyn_aabb.shell.check_invariants(true);
    assert!(rep_aabb.ok, "aabb dynamic invariants failed: {rep_aabb:?}");
    assert_eq!(count_self_intersections(&dyn_aabb.shell), 0);

    // Run with pure-CPU Multigrid backend
    let mut dyn_mg = Dynamic::with_indices(
        make_kissing(),
        cfg,
        Box::new(MgProximityIndex::<2>::default()),
        Box::new(MgProximityIndex::<3>::default()),
    );
    for _ in 0..4 {
        dyn_mg.step();
    }
    let rep_mg = dyn_mg.shell.check_invariants(true);
    assert!(rep_mg.ok, "mg dynamic invariants failed: {rep_mg:?}");
    assert_eq!(count_self_intersections(&dyn_mg.shell), 0);
}
