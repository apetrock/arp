mod common;

use arp::morton::{
    enforce_strict_monotonicity, float_to_sortable_u32, interleave_u32_to_96,
    morton_3d_128_ieee_f32_indexed, morton_3d_96, morton_3d_96_ieee_f32, sortable_u32_to_float,
    IeeeF32Morton128IndexedHasher, IeeeF32Morton96Hasher, Morton128, Morton32, Morton64,
    Morton96, MortonCode, MortonEncode,
};
use arp::pairwise::{brute_force_neighbors, brute_force_nearest, test_simplex_pair};
use arp::ray::{ray_pierce_tree, ray_slop_pierce_tree, Ray};
use arp::{AabbTree, BruteForceTree, BvhTree, PermutedSimplexView, SpatialTree, Vec3};
use common::{make_icosphere, random_points_in_bounds, SplitMix64};

fn make_f32_icosphere(subdiv: usize) -> (Vec<Vec3<f32>>, Vec<usize>, Vec<usize>, Vec<usize>) {
    let m64 = make_icosphere(subdiv);
    let verts: Vec<Vec3<f32>> = m64
        .vertices
        .into_iter()
        .map(|v| Vec3::new(v.x() as f32, v.y() as f32, v.z() as f32))
        .collect();
    (verts, m64.point_adj, m64.edge_adj, m64.tri_adj)
}

fn verify_f32_bvh_variant<const N: usize, M: MortonEncode<f32>>(
    verts: &[Vec3<f32>],
    adj: &[usize],
    queries: &[Vec3<f32>],
    tol: f32,
) {
    let bvh = BvhTree::<N, f32, M>::from_mesh(verts, adj);
    let aabb = AabbTree::<N, f32>::from_mesh(verts, adj);
    let bf = BruteForceTree::<N, f32>::from_mesh(verts, adj);

    for w in bvh.hashes().windows(2) {
        assert!(w[0] < w[1], "Morton hashes not strictly increasing");
    }

    for &q in queries {
        let query = [q];
        let (_, d_bvh) = bvh.find_nearest_with_dist(&query).unwrap();
        let (_, d_best) = bvh.find_nearest_best(&query).unwrap();
        let (_, d_aabb) = aabb.find_nearest_with_dist(&query).unwrap();
        let (_, d_bf) = bf.find_nearest_with_dist(&query).unwrap();
        assert!((d_bvh - d_bf).abs() < 1e-5, "bvh={d_bvh}, bf={d_bf}");
        assert!((d_best - d_bf).abs() < 1e-5, "best={d_best}, bf={d_bf}");
        assert!((d_aabb - d_bf).abs() < 1e-5, "aabb={d_aabb}, bf={d_bf}");

        let mut nb_bvh = bvh.find_neighbors(&query, tol);
        let mut nb_bf = bf.find_neighbors(&query, tol);
        nb_bvh.sort_unstable();
        nb_bf.sort_unstable();
        assert_eq!(nb_bvh, nb_bf);
    }
}

#[test]
fn f32_morton32_64_96_128_3way_equivalence() {
    let (verts, point_adj, edge_adj, tri_adj) = make_f32_icosphere(2);
    let q64 = random_points_in_bounds(&make_icosphere(2).vertices, 20, 0xF32B_1234);
    let queries: Vec<Vec3<f32>> = q64
        .into_iter()
        .map(|v| Vec3::new(v.x() as f32, v.y() as f32, v.z() as f32))
        .collect();
    let tol = 0.45_f32;

    verify_f32_bvh_variant::<1, Morton32>(&verts, &point_adj, &queries, tol);
    verify_f32_bvh_variant::<1, Morton64>(&verts, &point_adj, &queries, tol);
    verify_f32_bvh_variant::<1, Morton96>(&verts, &point_adj, &queries, tol);
    verify_f32_bvh_variant::<1, Morton128>(&verts, &point_adj, &queries, tol);

    verify_f32_bvh_variant::<2, Morton32>(&verts, &edge_adj, &queries, tol);
    verify_f32_bvh_variant::<2, Morton64>(&verts, &edge_adj, &queries, tol);
    verify_f32_bvh_variant::<2, Morton96>(&verts, &edge_adj, &queries, tol);
    verify_f32_bvh_variant::<2, Morton128>(&verts, &edge_adj, &queries, tol);

    verify_f32_bvh_variant::<3, Morton32>(&verts, &tri_adj, &queries, tol);
    verify_f32_bvh_variant::<3, Morton64>(&verts, &tri_adj, &queries, tol);
    verify_f32_bvh_variant::<3, Morton96>(&verts, &tri_adj, &queries, tol);
    verify_f32_bvh_variant::<3, Morton128>(&verts, &tri_adj, &queries, tol);

    // f32 ray pierce + slop check on BvhTree<3, f32, Morton96> vs BruteForceTree<3, f32>
    let bvh96 = BvhTree::<3, f32, Morton96>::from_mesh(&verts, &tri_adj);
    let bf = BruteForceTree::<3, f32>::from_mesh(&verts, &tri_adj);
    for &d in &queries {
        if d.norm() < 0.1_f32 {
            continue;
        }
        let ray = Ray::<f32>::new(Vec3::ZERO, d);
        let h_bvh = ray_pierce_tree(&bvh96, &ray).unwrap();
        let h_bf = ray_pierce_tree(&bf, &ray).unwrap();
        assert_eq!(h_bvh.id, h_bf.id);
        assert!((h_bvh.t_ray - h_bf.t_ray).abs() < 1e-4_f32);

        let slop_bvh = ray_slop_pierce_tree(&bvh96, &ray, 0.08_f32);
        let slop_bf = ray_slop_pierce_tree(&bf, &ray, 0.08_f32);
        assert_eq!(slop_bvh.len(), slop_bf.len());
    }
}

#[test]
fn ieee_f32_sortable_u32_monotonicity() {
    let vals = [
        -1e6_f32,
        -1.0_f32,
        -1e-6_f32,
        -f32::from_bits(1),
        -0.0_f32,
        0.0_f32,
        f32::from_bits(1),
        1e-6_f32,
        0.25_f32,
        1.0_f32,
        1e6_f32,
    ];
    let keys: Vec<u32> = vals.iter().map(|&v| float_to_sortable_u32(v)).collect();
    assert_eq!(keys[4], keys[5], "-0.0 and +0.0 must map identically");
    assert!((sortable_u32_to_float(keys[4])).abs() == 0.0);

    for (i, &v) in vals.iter().enumerate() {
        let round = sortable_u32_to_float(keys[i]);
        assert_eq!(round, v);
        if i != 4 {
            for j in (i + 1)..vals.len() {
                if vals[i] < vals[j] {
                    assert!(keys[i] < keys[j], "order failed for {} < {}", vals[i], vals[j]);
                }
            }
        }
    }

    let q = (0x1234_5678_u32, 0x9ABC_DEF0_u32, 0x0F1E_2D3C_u32);
    let m_fast = interleave_u32_to_96(q.0, q.1, q.2);
    let m_ref = Morton96::from_quantized(q.0 as u64, q.1 as u64, q.2 as u64);
    assert_eq!(m_fast, m_ref);
}

#[test]
fn ieee_f32_morton96_and_morton128_multiscale_near_far() {
    // Dense near-field triangles around origin at scale ~1e-4 combined with
    // far-field triangles at ~1e4 (dynamic range 10^8, well beyond uniform 10-bit quantization).
    let mut rng = SplitMix64::new(0x7777);
    let mut verts: Vec<Vec3<f32>> = Vec::new();
    let mut tri_adj: Vec<usize> = Vec::new();

    for i in 0..80 {
        let s = if i < 40 { 1e-4_f32 } else { 1e4_f32 };
        let cx = rng.next_f64_in(-1.0, 1.0) as f32 * s;
        let cy = rng.next_f64_in(-1.0, 1.0) as f32 * s;
        let cz = rng.next_f64_in(-1.0, 1.0) as f32 * s;
        let e = if i < 40 { 1e-5_f32 } else { 5.0_f32 };
        let base = verts.len();
        verts.push(Vec3::new(cx, cy, cz));
        verts.push(Vec3::new(cx + e, cy, cz));
        verts.push(Vec3::new(cx, cy + e, cz));
        tri_adj.extend_from_slice(&[base, base + 1, base + 2]);
    }
    // Add an exact duplicate near-field triangle to stress tie-breaking without collision bugs.
    let dup_base = verts.len();
    verts.push(verts[0]);
    verts.push(verts[1]);
    verts.push(verts[2]);
    tri_adj.extend_from_slice(&[dup_base, dup_base + 1, dup_base + 2]);

    let tree96 = BvhTree::<3, f32, Morton96>::from_mesh_with_hasher(
        &verts,
        &tri_adj,
        &IeeeF32Morton96Hasher,
    );
    let tree128 = BvhTree::<3, f32, Morton128>::from_mesh_with_hasher(
        &verts,
        &tri_adj,
        &IeeeF32Morton128IndexedHasher,
    );
    for w in tree96.hashes().windows(2) {
        assert!(w[0] < w[1]);
    }
    for w in tree128.hashes().windows(2) {
        assert!(w[0] < w[1]);
    }
    // Check that IeeeF32Morton128IndexedHasher stores the original simplex index in words[3].
    for (sorted_pos, &orig_idx) in tree128.indices().iter().enumerate() {
        assert_eq!(tree128.hashes()[sorted_pos].words[3], orig_idx as u32);
    }

    let id_map: Vec<usize> = (0..(tri_adj.len() / 3)).collect();
    let view = PermutedSimplexView::<3, f32>::new(&verts, &tri_adj, &id_map);

    let near_queries = [
        Vec3::new(0.0_f32, 0.0, 0.0),
        Vec3::new(5e-5_f32, -5e-5, 2e-5),
        Vec3::new(-1e-4_f32, 1e-4, 0.0),
    ];
    for q in near_queries {
        let query = [q];
        let (_, d96) = tree96.query_nearest_with_dist(&query).unwrap();
        let (_, d96_best) = tree96.find_nearest_best(&query).unwrap();
        let (_, d128) = tree128.query_nearest_with_dist(&query).unwrap();
        let (_, d128_best) = tree128.find_nearest_best(&query).unwrap();
        let (_, d_bf) = brute_force_nearest(&query, &view).unwrap();
        assert!((d96 - d_bf).abs() < 1e-7_f32);
        assert!((d96_best - d_bf).abs() < 1e-7_f32);
        assert!((d128 - d_bf).abs() < 1e-7_f32);
        assert!((d128_best - d_bf).abs() < 1e-7_f32);

        let mut nb96 = tree96.query_neighbors(&query, 2e-4_f32);
        let mut nb128 = tree128.query_neighbors(&query, 2e-4_f32);
        let mut nb_bf = brute_force_neighbors(&query, &view, 2e-4_f32);
        nb96.sort_unstable();
        nb128.sort_unstable();
        nb_bf.sort_unstable();
        assert_eq!(nb96, nb_bf);
        assert_eq!(nb128, nb_bf);
    }

    // Sanity-check IEEE hash values themselves are purely bitwise without needing normalize passes.
    assert!(
        morton_3d_96_ieee_f32(Vec3::new(-1.0_f32, -1.0, -1.0))
            < morton_3d_96_ieee_f32(Vec3::new(1.0_f32, 1.0, 1.0))
    );
    assert_eq!(
        morton_3d_128_ieee_f32_indexed(Vec3::new(0.5_f32, 0.25, -0.5), 42).words[3],
        42
    );
}

#[test]
fn arbitrary_width_morton_192_and_256() {
    type Morton192 = MortonCode<6>;
    type Morton256 = MortonCode<8>;

    assert_eq!(Morton192::TOTAL_BITS, 192);
    assert_eq!(Morton192::BITS_PER_AXIS, 64);
    assert_eq!(Morton256::TOTAL_BITS, 256);
    assert_eq!(Morton256::BITS_PER_AXIS, 85);

    // Axis monotonicity for > 63 bits/axis without bit-shift overflow.
    for i in 0..15 {
        let t0 = i as f64 / 16.0;
        let t1 = (i + 1) as f64 / 16.0;
        assert!(
            Morton256::encode_unit(Vec3::new(t0, 0.25, 0.5))
                < Morton256::encode_unit(Vec3::new(t1, 0.25, 0.5))
        );
        assert!(
            Morton192::encode_unit(Vec3::new(0.1_f32, t0 as f32, 0.5_f32))
                < Morton192::encode_unit(Vec3::new(0.1_f32, t1 as f32, 0.5_f32))
        );
    }

    let p = Vec3::new(0.125_f64, 0.375, 0.875);
    let m256 = Morton256::encode_unit(p);
    let back: Vec3<f64> = m256.decode_unit();
    assert!((back - p).norm() < 1e-12);

    // Full BVH query validation over f64 + 256-bit and f32 + 192-bit Morton trees.
    let mesh64 = make_icosphere(1);
    let q64 = random_points_in_bounds(&mesh64.vertices, 15, 0x256);
    let bvh256 = BvhTree::<3, f64, Morton256>::from_mesh(&mesh64.vertices, &mesh64.tri_adj);
    let bf64 = BruteForceTree::<3, f64>::from_mesh(&mesh64.vertices, &mesh64.tri_adj);
    for q in q64 {
        let (_, d_bvh) = bvh256.find_nearest_with_dist(&[q]).unwrap();
        let (_, d_bf) = bf64.find_nearest_with_dist(&[q]).unwrap();
        assert!((d_bvh - d_bf).abs() < 1e-12);
    }

    let (v32, _, _, t32) = make_f32_icosphere(1);
    let bvh192 = BvhTree::<3, f32, Morton192>::from_mesh(&v32, &t32);
    let bf32 = BruteForceTree::<3, f32>::from_mesh(&v32, &t32);
    let q32 = [Vec3::new(0.3_f32, -0.4, 0.2), Vec3::new(-0.9_f32, 0.1, 0.5)];
    for q in q32 {
        let (_, d_bvh) = bvh192.find_nearest_with_dist(&[q]).unwrap();
        let (_, d_bf) = bf32.find_nearest_with_dist(&[q]).unwrap();
        assert!((d_bvh - d_bf).abs() < 1e-5_f32);
    }
}

#[test]
fn morton96_top_saturation_no_wrap() {
    let max_m96 = Morton96 {
        words: [u32::MAX, u32::MAX, u32::MAX],
    };
    assert_eq!(max_m96.checked_bump_next(), None);
    let mut keys = vec![max_m96; 6];
    enforce_strict_monotonicity(&mut keys);
    for w in keys.windows(2) {
        assert!(w[0] < w[1], "saturated bump wrapped: {:?} >= {:?}", w[0], w[1]);
    }
    assert_eq!(morton_3d_96(1.0, 1.0, 1.0), max_m96);
}

#[test]
fn std_array_interop() {
    let raw_pts: Vec<[f32; 3]> = vec![
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [2.0, 2.0, 2.0],
    ];
    let verts: Vec<Vec3<f32>> = raw_pts.iter().copied().map(Vec3::from).collect();
    let tri_adj = vec![0, 1, 2];
    let tree = BvhTree::<3, f32, Morton96>::from_mesh(&verts, &tri_adj);

    let q: [f32; 3] = [0.25, 0.25, 0.5];
    let (id, dist) = tree.find_nearest_with_dist(&[q.into()]).unwrap();
    assert_eq!(id, 0);
    assert!((dist - 0.5).abs() < 1e-6);

    let got_simplex: [[f32; 3]; 3] = tree.leaf_simplex(0).map(Into::into);
    assert_eq!(got_simplex[0], raw_pts[0]);

    let d = test_simplex_pair(&[Vec3::from(q)], &[verts[0], verts[1], verts[2]]);
    assert!((d - 0.5).abs() < 1e-6);
}
