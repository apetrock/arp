mod common;

use arp::pairwise::{
    brute_force_nearest, test_point_line, test_point_point, test_point_tri, test_simplex_pair,
};
use arp::radix_tree::{build_pyramid_view, traverse_bfs};
use arp::{BvhTree, SimplexSet, SimplexView, SpatialTree, Vec3, UNULL};
use common::{
    assert_nearest_equivalence, assert_neighbors_equivalence, make_icosphere,
    random_points_in_bounds, unpermuted_view, SplitMix64,
};

#[test]
fn bvh_small_grid_traverse() {
    let mut verts = Vec::new();
    let mut adj = Vec::new();
    for x in 0..4 {
        for y in 0..4 {
            for z in 0..4 {
                adj.push(verts.len());
                verts.push(Vec3::new(x as f64, y as f64, z as f64));
            }
        }
    }

    let pts = SimplexSet::<1>::new(verts, adj);
    let bvh = BvhTree::<1>::from_simplex_set(&pts);

    let mut node_count = 0usize;
    let mut leaf_count = 0usize;
    traverse_bfs(
        bvh.internal_nodes(),
        bvh.leaf_nodes(),
        |_, _| node_count += 1,
        |_, _, _| leaf_count += 1,
        |_, _| true,
    );

    assert_eq!(node_count, bvh.internal_nodes().len());
    assert_eq!(leaf_count, bvh.leaf_nodes().len());
}

#[test]
fn bvh_point_to_point() {
    let mesh = make_icosphere(2);
    let bvh = BvhTree::<1>::from_mesh(&mesh.vertices, &mesh.point_adj);
    let queries = random_points_in_bounds(&mesh.vertices, 15, 1337);
    assert_nearest_equivalence::<1, _>(&bvh, &mesh.vertices, &mesh.point_adj, &queries, 1e-6);
}

#[test]
fn bvh_point_to_edge() {
    let mesh = make_icosphere(2);
    let bvh = BvhTree::<2>::from_mesh(&mesh.vertices, &mesh.edge_adj);
    let queries = random_points_in_bounds(&mesh.vertices, 15, 1338);
    assert_nearest_equivalence::<2, _>(&bvh, &mesh.vertices, &mesh.edge_adj, &queries, 1e-6);
}

#[test]
fn bvh_point_to_tri() {
    let mesh = make_icosphere(2);
    let bvh = BvhTree::<3>::from_mesh(&mesh.vertices, &mesh.tri_adj);
    let queries = random_points_in_bounds(&mesh.vertices, 15, 1339);
    assert_nearest_equivalence::<3, _>(&bvh, &mesh.vertices, &mesh.tri_adj, &queries, 1e-6);
}

#[test]
fn bvh_tree_construction_edge_and_tri() {
    let mesh = make_icosphere(2);
    let bvh_e = BvhTree::<2>::from_mesh(&mesh.vertices, &mesh.edge_adj);
    assert!(!bvh_e.indices().is_empty());
    assert!(!bvh_e.internal_nodes().is_empty());
    assert!(!bvh_e.leaf_nodes().is_empty());
    assert_eq!(BvhTree::<2>::N_SIMPLEX, 2);

    let bvh_t = BvhTree::<3>::from_mesh(&mesh.vertices, &mesh.tri_adj);
    assert!(!bvh_t.indices().is_empty());
    assert!(!bvh_t.internal_nodes().is_empty());
    assert!(!bvh_t.leaf_nodes().is_empty());
    assert_eq!(BvhTree::<3>::N_SIMPLEX, 3);
}

#[test]
fn bvh_brute_vs_bvh_point() {
    let mesh = make_icosphere(2);
    let bvh = BvhTree::<1>::from_mesh(&mesh.vertices, &mesh.point_adj);
    let view = bvh.permuted_view();

    let delta = 1e-4;
    let mut rng = SplitMix64::new(42);
    for _ in 0..20 {
        let walk_idx = rng.next_usize(view.len());
        let pt = view.get_simplex(walk_idx);
        let expected_id = view.get_index(walk_idx);
        let q = [pt[0] + Vec3::UNIT_Z * delta];

        let bvh_id = bvh.find_nearest(&q).unwrap();
        let (brute_id, brute_dist) = brute_force_nearest(&q, &view).unwrap();
        assert_eq!(bvh_id, expected_id);
        assert_eq!(brute_id, expected_id);
        assert!((brute_dist - delta).abs() < 1e-6);
        assert!((test_point_point(&q, &pt) - delta).abs() < 1e-10);
    }
}

#[test]
fn bvh_brute_vs_bvh_edge() {
    let mesh = make_icosphere(2);
    let bvh = BvhTree::<2>::from_mesh(&mesh.vertices, &mesh.edge_adj);
    let view = bvh.permuted_view();

    let mut rng = SplitMix64::new(42);
    for _ in 0..20 {
        let walk_idx = rng.next_usize(view.len());
        let edge = view.get_simplex(walk_idx);
        let expected_id = view.get_index(walk_idx);
        let q = [(edge[0] + edge[1]) * 0.5];

        let bvh_id = bvh.find_nearest(&q).unwrap();
        let (brute_id, brute_dist) = brute_force_nearest(&q, &view).unwrap();
        assert_eq!(bvh_id, expected_id);
        assert_eq!(brute_id, expected_id);
        assert!(brute_dist < 1e-10);
        assert!(test_point_line(&q, &edge) < 1e-10);
    }
}

#[test]
fn bvh_brute_vs_bvh_tri() {
    let mesh = make_icosphere(2);
    let bvh = BvhTree::<3>::from_mesh(&mesh.vertices, &mesh.tri_adj);
    let view = bvh.permuted_view();

    let delta = 1e-4;
    let mut rng = SplitMix64::new(42);
    for _ in 0..20 {
        let walk_idx = rng.next_usize(view.len());
        let tri = view.get_simplex(walk_idx);
        let expected_id = view.get_index(walk_idx);
        let centroid = (tri[0] + tri[1] + tri[2]) / 3.0;
        let n = (tri[1] - tri[0]).cross(tri[2] - tri[0]).normalized();
        let q = [centroid + n * delta];

        let bvh_id = bvh.find_nearest(&q).unwrap();
        let (brute_id, brute_dist) = brute_force_nearest(&q, &view).unwrap();
        assert_eq!(bvh_id, expected_id);
        assert_eq!(brute_id, expected_id);
        assert!((brute_dist - delta).abs() < 1e-6);
        assert!((test_point_tri(&q, &tri) - delta).abs() < 1e-10);
    }
}

#[test]
fn bvh_empty_and_single_simplex() {
    let empty = BvhTree::<3>::from_mesh(&[], &[]);
    assert!(empty.is_empty());
    assert_eq!(empty.find_nearest(&[Vec3::ZERO]), None);
    assert!(empty.find_neighbors(&[Vec3::ZERO], 1.0).is_empty());

    let verts = vec![
        Vec3::new(0.0, 0.0, 0.0),
        Vec3::new(1.0, 0.0, 0.0),
        Vec3::new(0.0, 1.0, 0.0),
    ];
    let adj = vec![0, 1, 2];
    let single = BvhTree::<3>::from_mesh(&verts, &adj);
    assert_eq!(single.len(), 1);
    assert!(single.internal_nodes().is_empty());
    let (id, d) = single
        .find_nearest_with_dist(&[Vec3::new(0.2, 0.2, 2.0)])
        .unwrap();
    assert_eq!(id, 0);
    assert!((d - 2.0).abs() < 1e-10);
    assert_eq!(single.find_neighbors(&[Vec3::new(0.2, 0.2, 0.5)], 1.0), vec![0]);
    assert!(single
        .find_neighbors(&[Vec3::new(0.2, 0.2, 2.0)], 1.0)
        .is_empty());
}

#[test]
fn bvh_coincident_points_dedup() {
    let verts = vec![Vec3::new(1.0, 2.0, 3.0); 12];
    let adj: Vec<usize> = (0..12).collect();
    let bvh = BvhTree::<1>::from_mesh(&verts, &adj);
    assert_eq!(bvh.len(), 12);
    for w in bvh.hashes().windows(2) {
        assert!(w[0] < w[1]);
    }
    let neighbors = bvh.find_neighbors(&[Vec3::new(1.0, 2.0, 3.0)], 0.01);
    assert_eq!(neighbors.len(), 12);
}

#[test]
fn bvh_nearest_best_matches_bfs_and_brute() {
    let mesh = make_icosphere(2);
    let bvh = BvhTree::<3>::from_mesh(&mesh.vertices, &mesh.tri_adj);
    let queries = random_points_in_bounds(&mesh.vertices, 25, 0xCAFE);
    let id_map: Vec<usize> = (0..(mesh.tri_adj.len() / 3)).collect();
    let view = unpermuted_view::<3>(&mesh.vertices, &mesh.tri_adj, &id_map);

    for q in queries {
        let query = [q];
        let (_, bfs_dist) = bvh.find_nearest_with_dist(&query).unwrap();
        let (best_id, best_dist) = bvh.find_nearest_best(&query).unwrap();
        let (_, brute_dist) = brute_force_nearest(&query, &view).unwrap();
        assert!((best_dist - test_simplex_pair(&query, &view.get_simplex(best_id))).abs() < 1e-12);
        assert!((bfs_dist - brute_dist).abs() < 1e-9);
        assert!((best_dist - brute_dist).abs() < 1e-9);
    }
}

#[test]
fn bvh_fixed_radius_neighbors_matches_brute() {
    let mesh = make_icosphere(2);
    let bvh_e = BvhTree::<2>::from_mesh(&mesh.vertices, &mesh.edge_adj);
    let bvh_t = BvhTree::<3>::from_mesh(&mesh.vertices, &mesh.tri_adj);
    let queries = random_points_in_bounds(&mesh.vertices, 20, 0xBEEF);

    assert_neighbors_equivalence::<2, _>(&bvh_e, &mesh.vertices, &mesh.edge_adj, &queries, 0.45);
    assert_neighbors_equivalence::<3, _>(&bvh_t, &mesh.vertices, &mesh.tri_adj, &queries, 0.45);
}

#[test]
fn bvh_edge_to_edge_and_edge_to_tri_neighbors() {
    let mesh = make_icosphere(1);
    let bvh_e = BvhTree::<2>::from_mesh(&mesh.vertices, &mesh.edge_adj);
    let bvh_t = BvhTree::<3>::from_mesh(&mesh.vertices, &mesh.tri_adj);

    let e_ids: Vec<usize> = (0..(mesh.edge_adj.len() / 2)).collect();
    let t_ids: Vec<usize> = (0..(mesh.tri_adj.len() / 3)).collect();
    let ev = unpermuted_view::<2>(&mesh.vertices, &mesh.edge_adj, &e_ids);
    let tv = unpermuted_view::<3>(&mesh.vertices, &mesh.tri_adj, &t_ids);

    let tol = 0.55;
    for idx in 0..ev.len().min(12) {
        let q = ev.get_simplex(idx);

        let mut got_e = bvh_e.find_neighbors(&q, tol);
        let mut exp_e: Vec<usize> = (0..ev.len())
            .filter(|&j| test_simplex_pair(&q, &ev.get_simplex(j)) < tol)
            .collect();
        got_e.sort_unstable();
        exp_e.sort_unstable();
        assert_eq!(got_e, exp_e);

        let mut got_t = bvh_t.find_neighbors(&q, tol);
        let mut exp_t: Vec<usize> = (0..tv.len())
            .filter(|&j| test_simplex_pair(&q, &tv.get_simplex(j)) < tol)
            .collect();
        got_t.sort_unstable();
        exp_t.sort_unstable();
        assert_eq!(got_t, exp_t);
    }
}

#[test]
fn bvh_tree_view_and_build_pyramid() {
    let mesh = make_icosphere(1);
    let bvh = BvhTree::<3>::from_mesh(&mesh.vertices, &mesh.tri_adj);
    let view = bvh.tree_view();
    assert!(view.has_bbox());
    assert_eq!(view.leaf_count(), bvh.len());
    assert_eq!(view.internal_count(), bvh.len() - 1);
    assert_eq!(view.internal_parent(0), UNULL);

    let ones = vec![1usize; view.leaf_count()];
    let counts = build_pyramid_view(&view, &ones, |a, b| a + b, |a, b| a + b, 0usize);
    assert_eq!(counts.len(), view.internal_count());
    assert_eq!(counts[0], view.leaf_count());
}
