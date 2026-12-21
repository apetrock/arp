use arp::radix_tree::make_hash;
use arp::simplex::{calc_com, calc_extents, map_simplices};
use arp::{FlatSimplexView, Morton64, PermutedSimplexView, SimplexView, Vec3};

fn simplex_eq<const N: usize>(a: &[Vec3; N], b: &[Vec3; N], eps: f64) -> bool {
    let mut matched = [false; N];
    for &va in a {
        for (j, m) in matched.iter_mut().enumerate() {
            if !*m && (va - b[j]).norm() < eps {
                *m = true;
                break;
            }
        }
    }
    matched.iter().all(|&m| m)
}

#[test]
fn calc_com_simplex_view_edges() {
    let vertices = vec![
        Vec3::new(0.0, 0.0, 0.0),
        Vec3::new(2.0, 0.0, 0.0),
        Vec3::new(0.0, 0.0, 0.0),
        Vec3::new(0.0, 4.0, 0.0),
    ];
    let adjacency = vec![0, 1, 2, 3];
    let identity = vec![0, 1];
    let psv = PermutedSimplexView::<2>::new(&vertices, &adjacency, &identity);

    let coms = calc_com(&psv);
    assert_eq!(coms.len(), 2);
    assert!((coms[0].com - Vec3::new(1.0, 0.0, 0.0)).norm() < 1e-10);
    assert!((coms[1].com - Vec3::new(0.0, 2.0, 0.0)).norm() < 1e-10);
}

#[test]
fn calc_com_simplex_view_triangles() {
    let vertices = vec![
        Vec3::new(0.0, 0.0, 0.0),
        Vec3::new(3.0, 0.0, 0.0),
        Vec3::new(0.0, 3.0, 0.0),
    ];
    let adjacency = vec![0, 1, 2];
    let identity = vec![0];
    let psv = PermutedSimplexView::<3>::new(&vertices, &adjacency, &identity);

    let coms = calc_com(&psv);
    assert_eq!(coms.len(), 1);
    assert!((coms[0].com - Vec3::new(1.0, 1.0, 0.0)).norm() < 1e-10);
    assert!((coms[0].mass - 4.5).abs() < 1e-10);
}

#[test]
fn calc_extents_simplex_view_edges() {
    let vertices = vec![
        Vec3::new(0.0, 0.0, 0.0),
        Vec3::new(2.0, 1.0, 0.0),
        Vec3::new(5.0, 5.0, 5.0),
        Vec3::new(7.0, 7.0, 7.0),
    ];
    let adjacency = vec![0, 1, 2, 3];
    let identity = vec![0, 1];
    let psv = PermutedSimplexView::<2>::new(&vertices, &adjacency, &identity);

    let extents = calc_extents(&psv);
    assert_eq!(extents.len(), 2);
    assert!((extents[0].min - Vec3::new(0.0, 0.0, 0.0)).norm() < 1e-10);
    assert!((extents[0].max - Vec3::new(2.0, 1.0, 0.0)).norm() < 1e-10);
    assert!((extents[1].min - Vec3::new(5.0, 5.0, 5.0)).norm() < 1e-10);
    assert!((extents[1].max - Vec3::new(7.0, 7.0, 7.0)).norm() < 1e-10);
}

#[test]
fn calc_extents_simplex_view_triangles() {
    let vertices = vec![
        Vec3::new(0.0, 0.0, 0.0),
        Vec3::new(3.0, 0.0, 0.0),
        Vec3::new(1.0, 2.0, 1.0),
    ];
    let adjacency = vec![0, 1, 2];
    let identity = vec![0];
    let psv = PermutedSimplexView::<3>::new(&vertices, &adjacency, &identity);

    let extents = calc_extents(&psv);
    assert_eq!(extents.len(), 1);
    assert!((extents[0].min - Vec3::new(0.0, 0.0, 0.0)).norm() < 1e-10);
    assert!((extents[0].max - Vec3::new(3.0, 2.0, 1.0)).norm() < 1e-10);
}

#[test]
fn map_simplex_view() {
    let vertices = vec![
        Vec3::new(0.0, 0.0, 0.0),
        Vec3::new(2.0, 0.0, 0.0),
        Vec3::new(0.0, 0.0, 0.0),
        Vec3::new(0.0, 4.0, 0.0),
    ];
    let adjacency = vec![0, 1, 2, 3];
    let identity = vec![0, 1];
    let psv = PermutedSimplexView::<2>::new(&vertices, &adjacency, &identity);

    let lengths = map_simplices(&psv, 0.0_f64, |edge, _| (edge[1] - edge[0]).norm());
    assert_eq!(lengths.len(), 2);
    assert!((lengths[0] - 2.0).abs() < 1e-10);
    assert!((lengths[1] - 4.0).abs() < 1e-10);
}

#[test]
fn calc_com_flat_matches_permuted() {
    let flat_data = vec![
        Vec3::new(0.0, 0.0, 0.0),
        Vec3::new(2.0, 0.0, 0.0),
        Vec3::new(0.0, 0.0, 0.0),
        Vec3::new(0.0, 4.0, 0.0),
        Vec3::new(1.0, 1.0, 1.0),
        Vec3::new(3.0, 3.0, 3.0),
    ];
    let adj = vec![0, 1, 2, 3, 4, 5];
    let id = vec![0, 1, 2];
    let flat = FlatSimplexView::<2>::new(&flat_data);
    let psv = PermutedSimplexView::<2>::new(&flat_data, &adj, &id);

    let flat_coms = calc_com(&flat);
    let perm_coms = calc_com(&psv);
    assert_eq!(flat_coms.len(), perm_coms.len());
    for (a, b) in flat_coms.iter().zip(perm_coms.iter()) {
        assert!((a.mass - b.mass).abs() < 1e-10);
        assert!((a.com - b.com).norm() < 1e-10);
    }
}

#[test]
fn mesh_topology_triangle_view() {
    let verts = vec![
        Vec3::new(0.0, 0.0, 0.0),
        Vec3::new(1.0, 0.0, 0.0),
        Vec3::new(0.5, 1.0, 0.0),
        Vec3::new(1.5, 1.0, 0.0),
    ];
    let adj_tris = vec![0, 1, 2, 0, 2, 3];
    let identity = vec![0, 1];
    let tri_view = PermutedSimplexView::<3>::new(&verts, &adj_tris, &identity);

    assert_eq!(tri_view.len(), 2);
    let t0 = tri_view.get_simplex(0);
    assert!((t0[0] - verts[0]).norm() < 1e-10);
    assert!((t0[1] - verts[1]).norm() < 1e-10);
    assert!((t0[2] - verts[2]).norm() < 1e-10);

    let t1 = tri_view.get_simplex(1);
    assert!((t1[0] - verts[0]).norm() < 1e-10);
    assert!((t1[1] - verts[2]).norm() < 1e-10);
    assert!((t1[2] - verts[3]).norm() < 1e-10);
}

#[test]
fn mesh_topology_edge_view() {
    let verts = vec![
        Vec3::new(0.0, 0.0, 0.0),
        Vec3::new(1.0, 0.0, 0.0),
        Vec3::new(0.5, 1.0, 0.0),
        Vec3::new(1.5, 1.0, 0.0),
    ];
    let adj_edges = vec![0, 1, 1, 2, 2, 0, 0, 2, 2, 3, 3, 0];
    let identity = vec![0, 1, 2, 3, 4, 5];
    let edge_view = PermutedSimplexView::<2>::new(&verts, &adj_edges, &identity);

    assert_eq!(edge_view.len(), 6);
    let e0 = edge_view.get_simplex(0);
    assert!((e0[0] - verts[0]).norm() < 1e-10);
    assert!((e0[1] - verts[1]).norm() < 1e-10);

    let e5 = edge_view.get_simplex(5);
    assert!((e5[0] - verts[3]).norm() < 1e-10);
    assert!((e5[1] - verts[0]).norm() < 1e-10);
}

#[test]
fn mesh_topology_shared_verts_different_adjacency() {
    let verts = vec![
        Vec3::new(0.0, 0.0, 0.0),
        Vec3::new(1.0, 0.0, 0.0),
        Vec3::new(0.5, 1.0, 0.0),
        Vec3::new(1.5, 1.0, 0.0),
    ];
    let adj_tris = vec![0, 1, 2, 0, 2, 3];
    let adj_edges = vec![0, 1, 1, 2, 2, 0, 0, 2, 2, 3, 3, 0];
    let tri_id = vec![0, 1];
    let edge_id = vec![0, 1, 2, 3, 4, 5];

    let tri_view = PermutedSimplexView::<3>::new(&verts, &adj_tris, &tri_id);
    let edge_view = PermutedSimplexView::<2>::new(&verts, &adj_edges, &edge_id);

    let tri_coms = calc_com(&tri_view);
    assert_eq!(tri_coms.len(), 2);
    let c0 = (verts[0] + verts[1] + verts[2]) / 3.0;
    let c1 = (verts[0] + verts[2] + verts[3]) / 3.0;
    assert!((tri_coms[0].com - c0).norm() < 1e-10);
    assert!((tri_coms[1].com - c1).norm() < 1e-10);

    let edge_coms = calc_com(&edge_view);
    assert_eq!(edge_coms.len(), 6);
    let m0 = (verts[0] + verts[1]) * 0.5;
    assert!((edge_coms[0].com - m0).norm() < 1e-10);
}

#[test]
fn mesh_topology_morton_permutation_preserves_simplices() {
    let verts = vec![
        Vec3::new(0.0, 0.0, 0.0),
        Vec3::new(1.0, 0.0, 0.0),
        Vec3::new(0.5, 1.0, 0.0),
        Vec3::new(1.5, 1.0, 0.0),
    ];
    let adj_edges = vec![0, 1, 1, 2, 2, 0, 0, 2, 2, 3, 3, 0];
    let identity = vec![0, 1, 2, 3, 4, 5];
    let unpermuted = PermutedSimplexView::<2>::new(&verts, &adj_edges, &identity);

    let (_hashes, perm, _internal, _leaf) = make_hash::<2, f64, Morton64, _>(&unpermuted);
    let permuted = PermutedSimplexView::<2>::new(&verts, &adj_edges, &perm);

    assert_eq!(permuted.len(), unpermuted.len());
    let n = unpermuted.len();
    let mut matched = vec![false; n];
    for i in 0..n {
        let orig = unpermuted.get_simplex(i);
        let mut found = false;
        for (j, m) in matched.iter_mut().enumerate() {
            if !*m && simplex_eq(&orig, &permuted.get_simplex(j), 1e-10) {
                *m = true;
                found = true;
                break;
            }
        }
        assert!(found);
    }
    assert!(matched.iter().all(|&m| m));
}

#[test]
fn mesh_topology_triangle_permutation_preserves_simplices() {
    let verts = vec![
        Vec3::new(0.0, 0.0, 0.0),
        Vec3::new(1.0, 0.0, 0.0),
        Vec3::new(0.5, 1.0, 0.0),
        Vec3::new(1.5, 1.0, 0.0),
    ];
    let adj_tris = vec![0, 1, 2, 0, 2, 3];
    let identity = vec![0, 1];
    let unpermuted = PermutedSimplexView::<3>::new(&verts, &adj_tris, &identity);

    let (_hashes, perm, _internal, _leaf) = make_hash::<3, f64, Morton64, _>(&unpermuted);
    let permuted = PermutedSimplexView::<3>::new(&verts, &adj_tris, &perm);

    assert_eq!(permuted.len(), unpermuted.len());
    let n = unpermuted.len();
    let mut matched = vec![false; n];
    for i in 0..n {
        let orig = unpermuted.get_simplex(i);
        let mut found = false;
        for (j, m) in matched.iter_mut().enumerate() {
            if !*m && simplex_eq(&orig, &permuted.get_simplex(j), 1e-10) {
                *m = true;
                found = true;
                break;
            }
        }
        assert!(found);
    }
    assert!(matched.iter().all(|&m| m));
}

#[test]
fn mesh_topology_vertex_degenerate_case() {
    let verts = vec![
        Vec3::new(0.0, 0.0, 0.0),
        Vec3::new(1.0, 0.0, 0.0),
        Vec3::new(0.0, 1.0, 0.0),
        Vec3::new(0.0, 0.0, 1.0),
    ];
    let adj_pts = vec![0, 1, 2, 3];
    let identity = vec![0, 1, 2, 3];
    let pt_view = PermutedSimplexView::<1>::new(&verts, &adj_pts, &identity);

    assert_eq!(pt_view.len(), 4);
    for (i, &v) in verts.iter().enumerate() {
        let pt = pt_view.get_simplex(i);
        assert!((pt[0] - v).norm() < 1e-10);
    }
}
