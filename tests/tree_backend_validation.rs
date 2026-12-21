mod common;

use arp::math::Extents;
use arp::radix_tree::{left_leaf, right_leaf};
use arp::{AabbTree, BruteForceTree, BvhTree, SpatialTree, UNULL};
use common::{
    assert_nearest_equivalence, assert_neighbors_equivalence, make_icosphere, make_torus,
    random_points_in_bounds, TestMesh,
};
use std::collections::BTreeSet;

fn run_all_backends_nearest<const N: usize>(
    mesh: &TestMesh,
    adj: &[usize],
    queries: &[arp::Vec3],
) {
    let bvh = BvhTree::<N>::from_mesh(&mesh.vertices, adj);
    let aabb = AabbTree::<N>::from_mesh(&mesh.vertices, adj);
    let bf = BruteForceTree::<N>::from_mesh(&mesh.vertices, adj);

    assert_nearest_equivalence::<N, _>(&bvh, &mesh.vertices, adj, queries, 1e-6);
    assert_nearest_equivalence::<N, _>(&aabb, &mesh.vertices, adj, queries, 1e-6);
    assert_nearest_equivalence::<N, _>(&bf, &mesh.vertices, adj, queries, 1e-6);
}

fn run_all_backend_validation(mesh: &TestMesh, n_queries: usize, seed: u64) {
    let queries = random_points_in_bounds(&mesh.vertices, n_queries, seed);
    run_all_backends_nearest::<1>(mesh, &mesh.point_adj, &queries);
    run_all_backends_nearest::<2>(mesh, &mesh.edge_adj, &queries);
    run_all_backends_nearest::<3>(mesh, &mesh.tri_adj, &queries);
}

#[test]
fn tree_backend_3way_sphere() {
    let mesh = make_icosphere(2);
    run_all_backend_validation(&mesh, 40, 0x5EED);
}

#[test]
fn tree_backend_3way_torus() {
    let mesh = make_torus(16, 12, 1.5, 0.5);
    run_all_backend_validation(&mesh, 40, 0xB16B_00B5);
}

#[test]
fn tree_backend_3way_dense_icosphere() {
    let mesh = make_icosphere(3);
    run_all_backend_validation(&mesh, 30, 0x1337);
}

#[test]
fn tree_backend_brute_force_tree_nearest() {
    let mesh = make_icosphere(2);
    let queries = random_points_in_bounds(&mesh.vertices, 20, 42);
    let tree = BruteForceTree::<3>::from_mesh(&mesh.vertices, &mesh.tri_adj);
    assert_nearest_equivalence::<3, _>(&tree, &mesh.vertices, &mesh.tri_adj, &queries, 1e-6);
}

#[test]
fn tree_backend_3way_neighbors_equivalence() {
    let mesh = make_icosphere(2);
    let queries = random_points_in_bounds(&mesh.vertices, 25, 0x9999);
    let tol = 0.55;

    assert_neighbors_equivalence::<1, _>(
        &BvhTree::<1>::from_mesh(&mesh.vertices, &mesh.point_adj),
        &mesh.vertices,
        &mesh.point_adj,
        &queries,
        tol,
    );
    assert_neighbors_equivalence::<1, _>(
        &AabbTree::<1>::from_mesh(&mesh.vertices, &mesh.point_adj),
        &mesh.vertices,
        &mesh.point_adj,
        &queries,
        tol,
    );
    assert_neighbors_equivalence::<1, _>(
        &BruteForceTree::<1>::from_mesh(&mesh.vertices, &mesh.point_adj),
        &mesh.vertices,
        &mesh.point_adj,
        &queries,
        tol,
    );

    assert_neighbors_equivalence::<2, _>(
        &BvhTree::<2>::from_mesh(&mesh.vertices, &mesh.edge_adj),
        &mesh.vertices,
        &mesh.edge_adj,
        &queries,
        tol,
    );
    assert_neighbors_equivalence::<2, _>(
        &AabbTree::<2>::from_mesh(&mesh.vertices, &mesh.edge_adj),
        &mesh.vertices,
        &mesh.edge_adj,
        &queries,
        tol,
    );

    assert_neighbors_equivalence::<3, _>(
        &BvhTree::<3>::from_mesh(&mesh.vertices, &mesh.tri_adj),
        &mesh.vertices,
        &mesh.tri_adj,
        &queries,
        tol,
    );
    assert_neighbors_equivalence::<3, _>(
        &AabbTree::<3>::from_mesh(&mesh.vertices, &mesh.tri_adj),
        &mesh.vertices,
        &mesh.tri_adj,
        &queries,
        tol,
    );
}

fn box_contains(outer: &Extents, inner: &Extents) -> bool {
    for k in 0..3 {
        if inner.min[k] < outer.min[k] - 1e-9 || inner.max[k] > outer.max[k] + 1e-9 {
            return false;
        }
    }
    true
}

#[test]
fn aabb_tree_topology_and_containment_invariants() {
    let mesh = make_icosphere(2);
    let tree = AabbTree::<3>::from_mesh(&mesh.vertices, &mesh.tri_adj);
    let n = tree.len();
    assert!(n > 1);
    assert_eq!(tree.leaf_nodes().len(), n);
    assert_eq!(tree.internal_nodes().len(), n - 1);

    let seen: BTreeSet<usize> = tree.indices().iter().copied().collect();
    assert_eq!(seen.len(), n);
    assert_eq!(tree.internal_nodes()[0].parent, UNULL);

    for (id, node) in tree.internal_nodes().iter().enumerate() {
        assert_ne!(node.start, UNULL);
        assert!(node.split >= node.start && node.split < node.end);

        if left_leaf(node) {
            assert_eq!(tree.leaf_nodes()[node.start].parent, id);
        } else {
            assert_eq!(tree.internal_nodes()[node.split].parent, id);
        }

        if right_leaf(node) {
            assert_eq!(tree.leaf_nodes()[node.end].parent, id);
        } else {
            assert_eq!(tree.internal_nodes()[node.split + 1].parent, id);
        }

        let parent_box = &tree.bvh().internal[id];
        let left_box = if left_leaf(node) {
            &tree.bvh().leaf[node.start]
        } else {
            &tree.bvh().internal[node.split]
        };
        let right_box = if right_leaf(node) {
            &tree.bvh().leaf[node.end]
        } else {
            &tree.bvh().internal[node.split + 1]
        };
        assert!(box_contains(parent_box, left_box));
        assert!(box_contains(parent_box, right_box));
    }
}
