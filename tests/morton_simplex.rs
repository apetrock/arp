use arp::morton::{
    expand_bits_32, expand_bits_64, make_hash_3d_128, morton32, morton64, morton_3d,
    morton_3d_128, morton_3d_128_fast, morton_3d_128_ref, morton_3d_64, morton_3d_64_fast,
    morton_3d_64_ref,
};
use arp::radix_tree::{build_tree, make_bvh, make_hash, make_points};
use arp::{
    BvhTree, FlatSimplexView, Morton32, Morton64, MortonAxis, PermutedSimplexView, SpatialTree,
    Vec3,
};

#[test]
fn make_hash_simplex_view() {
    let vertices = vec![
        Vec3::new(0.0, 0.0, 0.0),
        Vec3::new(1.0, 0.0, 0.0),
        Vec3::new(1.0, 1.0, 0.0),
        Vec3::new(0.0, 1.0, 0.0),
    ];
    let adjacency = vec![0, 1, 1, 2, 2, 3, 3, 0];
    let identity = vec![0, 1, 2, 3];
    let psv = PermutedSimplexView::<2>::new(&vertices, &adjacency, &identity);

    let (_hashes, indices, internal_nodes, leaf_nodes) = make_hash::<2, f64, Morton64, _>(&psv);

    assert_eq!(indices.len(), 4);
    assert_eq!(leaf_nodes.len(), 4);
    assert_eq!(internal_nodes.len(), 3);

    let mut seen = [false; 4];
    for idx in indices {
        assert!(idx < 4);
        seen[idx] = true;
    }
    assert!(seen.iter().all(|&s| s));
}

#[test]
fn make_bvh_simplex_view() {
    let vertices = vec![
        Vec3::new(0.0, 0.0, 0.0),
        Vec3::new(2.0, 0.0, 0.0),
        Vec3::new(4.0, 0.0, 0.0),
        Vec3::new(6.0, 0.0, 0.0),
    ];
    let adjacency = vec![0, 1, 2, 3];
    let identity = vec![0, 1];
    let psv = PermutedSimplexView::<2>::new(&vertices, &adjacency, &identity);

    let (_hashes, indices, internal_nodes, leaf_nodes) = make_hash::<2, f64, Morton64, _>(&psv);
    let sorted_psv = PermutedSimplexView::<2>::new(&vertices, &adjacency, &indices);
    let bvh = make_bvh(&sorted_psv, &internal_nodes, &leaf_nodes);

    assert_eq!(bvh.leaf.len(), 2);
    assert_eq!(bvh.internal.len(), 1);
    let root_ext = bvh.internal[0];
    assert!(root_ext.min.x() <= 1e-10);
    assert!(root_ext.max.x() >= 6.0 - 1e-10);
}

#[test]
fn make_points_simplex_view() {
    let vertices = vec![
        Vec3::new(0.0, 0.0, 0.0),
        Vec3::new(2.0, 0.0, 0.0),
        Vec3::new(4.0, 0.0, 0.0),
        Vec3::new(6.0, 0.0, 0.0),
    ];
    let adjacency = vec![0, 1, 2, 3];
    let identity = vec![0, 1];
    let psv = PermutedSimplexView::<2>::new(&vertices, &adjacency, &identity);

    let (_hashes, indices, internal_nodes, leaf_nodes) = make_hash::<2, f64, Morton64, _>(&psv);
    let sorted_psv = PermutedSimplexView::<2>::new(&vertices, &adjacency, &indices);
    let points = make_points(&sorted_psv, &internal_nodes, &leaf_nodes);

    assert_eq!(points.leaf.len(), 2);
    assert_eq!(points.internal.len(), 1);

    let found_first = points
        .leaf
        .iter()
        .any(|&p| (p - Vec3::new(1.0, 0.0, 0.0)).norm() < 1e-10);
    let found_second = points
        .leaf
        .iter()
        .any(|&p| (p - Vec3::new(5.0, 0.0, 0.0)).norm() < 1e-10);
    assert!(found_first);
    assert!(found_second);
}

#[test]
fn bvh_tree_basic() {
    let vertices = vec![
        Vec3::new(0.0, 0.0, 0.0),
        Vec3::new(1.0, 0.0, 0.0),
        Vec3::new(2.0, 0.0, 0.0),
        Vec3::new(3.0, 0.0, 0.0),
    ];
    let adjacency = vec![0, 1, 1, 2, 2, 3];
    let tree = BvhTree::<2>::from_mesh(&vertices, &adjacency);

    assert_eq!(tree.indices().len(), 3);
    let com = tree.get_com(0);
    let valid_com = (com - Vec3::new(0.5, 0.0, 0.0)).norm() < 1e-10
        || (com - Vec3::new(1.5, 0.0, 0.0)).norm() < 1e-10
        || (com - Vec3::new(2.5, 0.0, 0.0)).norm() < 1e-10;
    assert!(valid_com);
}

#[test]
fn make_hash_flat_simplex_view() {
    let flat_data = vec![
        Vec3::new(0.0, 0.0, 0.0),
        Vec3::new(1.0, 0.0, 0.0),
        Vec3::new(0.5, 0.5, 0.0),
        Vec3::new(1.5, 0.5, 0.0),
        Vec3::new(1.0, 1.0, 1.0),
        Vec3::new(2.0, 1.0, 1.0),
    ];
    let sv = FlatSimplexView::<2>::new(&flat_data);
    let (_hashes, indices, internal_nodes, leaf_nodes) = make_hash::<2, f64, Morton64, _>(&sv);

    assert_eq!(indices.len(), 3);
    assert_eq!(leaf_nodes.len(), 3);
    assert_eq!(internal_nodes.len(), 2);

    let mut seen = [false; 3];
    for idx in indices {
        assert!(idx < 3);
        seen[idx] = true;
    }
    assert!(seen.iter().all(|&s| s));
}

#[test]
fn make_bvh_flat_simplex_view() {
    let flat_data = vec![
        Vec3::new(0.0, 0.0, 0.0),
        Vec3::new(1.0, 0.0, 0.0),
        Vec3::new(2.0, 2.0, 2.0),
        Vec3::new(3.0, 3.0, 3.0),
    ];
    let sv = FlatSimplexView::<2>::new(&flat_data);
    let (_hashes, _indices, internal_nodes, leaf_nodes) = make_hash::<2, f64, Morton64, _>(&sv);
    let bvh = make_bvh(&sv, &internal_nodes, &leaf_nodes);

    assert_eq!(bvh.leaf.len(), 2);
    assert_eq!(bvh.internal.len(), 1);
}

#[test]
fn expand_bits_32_known_values() {
    assert_eq!(expand_bits_32(0x3FF), 0x0924_9249);
    assert_eq!(expand_bits_32(0x001), 0x0000_0001);
    assert_eq!(expand_bits_32(0x200), 0x0800_0000);
}

#[test]
fn expand_bits_64_known_values() {
    assert_eq!(expand_bits_64(0x1f_ffff), 0x1249_2492_4924_9249);
    assert_eq!(expand_bits_64(0x00_0001), 0x0000_0000_0000_0001);
    assert_eq!(expand_bits_64(0x10_0000), 0x1000_0000_0000_0000);
}

#[test]
fn expand_bits_32_named_masks_match_inline() {
    let mut v: u32 = 0x3FF;
    v = v.wrapping_mul(morton32::MUL1) & morton32::MASK1;
    v = v.wrapping_mul(morton32::MUL2) & morton32::MASK2;
    v = v.wrapping_mul(morton32::MUL3) & morton32::MASK3;
    v = v.wrapping_mul(morton32::MUL4) & morton32::MASK4;
    assert_eq!(v, 0x0924_9249);
}

#[test]
fn expand_bits_64_named_masks_match_inline() {
    let mut v: u64 = 0x1f_ffff;
    v &= morton64::MASK0;
    v = (v | (v << 32)) & morton64::MASK1;
    v = (v | (v << 16)) & morton64::MASK2;
    v = (v | (v << 8)) & morton64::MASK3;
    v = (v | (v << 4)) & morton64::MASK4;
    v = (v | (v << 2)) & morton64::MASK5;
    assert_eq!(v, 0x1249_2492_4924_9249);
}

#[test]
fn expand_bits_32_bit_positions() {
    for bit in 0..10u32 {
        assert_eq!(expand_bits_32(1u32 << bit), 1u32 << (bit * 3));
    }
}

#[test]
fn expand_bits_64_bit_positions() {
    for bit in 0..21u32 {
        assert_eq!(expand_bits_64(1u64 << bit), 1u64 << (bit * 3));
    }
}

#[test]
fn morton_3d_ordering_matches_64() {
    let pts = [
        [0.0, 0.0, 0.0],
        [0.25, 0.25, 0.25],
        [0.5, 0.5, 0.5],
        [0.75, 0.75, 0.75],
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, 0.0, 1.0],
    ];
    let h32: Vec<u32> = pts.iter().map(|p| morton_3d(p[0], p[1], p[2])).collect();
    let h64: Vec<Morton64> = pts.iter().map(|p| morton_3d_64(p[0], p[1], p[2])).collect();

    for i in 0..pts.len() {
        for j in (i + 1)..pts.len() {
            assert_eq!(h32[i] < h32[j], h64[i] < h64[j]);
        }
    }
}

#[test]
fn morton_3d_64_axis_monotonicity() {
    let steps = 16;
    for i in 0..(steps - 1) {
        let t0 = i as f64 / steps as f64;
        let t1 = (i + 1) as f64 / steps as f64;
        assert!(morton_3d_64(t0, 0.0, 0.0) < morton_3d_64(t1, 0.0, 0.0));
        assert!(morton_3d_64(0.0, t0, 0.0) < morton_3d_64(0.0, t1, 0.0));
        assert!(morton_3d_64(0.0, 0.0, t0) < morton_3d_64(0.0, 0.0, t1));
    }
}

#[test]
fn morton_fast_path_parity_32_64_128() {
    let pts = [
        [0.0, 0.0, 0.0],
        [0.1, 0.2, 0.3],
        [0.25, 0.5, 0.75],
        [0.333, 0.666, 0.999],
        [0.5, 0.5, 0.5],
        [0.9, 0.1, 0.4],
        [1.0, 1.0, 1.0],
    ];
    for p in pts {
        let h32_fast = morton_3d(p[0], p[1], p[2]);
        let h32_ref = Morton32::from_unit_vec3(Vec3::new(p[0], p[1], p[2]));
        assert_eq!(h32_fast as u64, h32_ref.to_u64());

        assert_eq!(
            morton_3d_64_fast(p[0], p[1], p[2]),
            morton_3d_64_ref(p[0], p[1], p[2])
        );
        assert_eq!(
            morton_3d_128_fast(p[0], p[1], p[2]),
            morton_3d_128_ref(p[0], p[1], p[2])
        );
    }
}

#[test]
fn morton_3d_128_axis_monotonicity() {
    let steps = 16;
    for i in 0..(steps - 1) {
        let t0 = i as f64 / steps as f64;
        let t1 = (i + 1) as f64 / steps as f64;
        assert!(morton_3d_128(t0, 0.0, 0.0) < morton_3d_128(t1, 0.0, 0.0));
        assert!(morton_3d_128(0.0, t0, 0.0) < morton_3d_128(0.0, t1, 0.0));
        assert!(morton_3d_128(0.0, 0.0, t0) < morton_3d_128(0.0, 0.0, t1));
    }
}

#[test]
fn morton128_hash_tree_invariants() {
    let points = vec![
        Vec3::new(0.0, 0.0, 0.0),
        Vec3::new(0.1, 0.2, 0.3),
        Vec3::new(0.4, 0.5, 0.6),
        Vec3::new(0.8, 0.2, 0.1),
        Vec3::new(0.9, 0.9, 0.1),
        Vec3::new(0.2, 0.8, 0.9),
        Vec3::new(0.7, 0.4, 0.2),
        Vec3::new(1.0, 1.0, 1.0),
    ];

    let (hashes, indices) = make_hash_3d_128(&points);
    assert_eq!(hashes.len(), points.len());
    assert_eq!(indices.len(), points.len());

    let tree = build_tree(&hashes);
    assert_eq!(tree.leaf.len(), points.len());
    assert_eq!(tree.internal.len(), points.len() - 1);

    for i in 1..hashes.len() {
        assert!(hashes[i - 1] < hashes[i]);
    }
}

#[test]
fn morton_roundtrip_deinterleave_and_bump() {
    let q = (12345u64, 54321u64, 98765u64);
    let m = Morton64::from_quantized(q.0, q.1, q.2);
    assert_eq!(m.deinterleave(MortonAxis::X), q.0);
    assert_eq!(m.deinterleave(MortonAxis::Y), q.1);
    assert_eq!(m.deinterleave(MortonAxis::Z), q.2);

    let bumped = m.bump(MortonAxis::Z, 1);
    assert!(bumped > m);
    assert_eq!(bumped.deinterleave(MortonAxis::Z), q.2 + 1);
    assert_eq!(bumped.bump(MortonAxis::Z, -1), m);
}
