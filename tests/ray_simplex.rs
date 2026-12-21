mod common;

use arp::pairwise::point_triangle_dist;
use arp::ray::{
    disk_triangle_hit_2d, ray_aabb_overlaps, ray_collect_tree, ray_distance_to_point,
    ray_hits_make_min_heap, ray_hits_pop_min, ray_pierce_tree, ray_pierce_triangle,
    ray_point_within_tol, ray_slop_intersects_bbox, ray_slop_intersects_triangle,
    ray_slop_pierce_tree,
};
use arp::{AabbTree, BruteForceTree, BvhTree, Extents, Ray, RayHit, SpatialTree, Vec2, Vec3};
use common::{make_icosphere, random_points_in_bounds};

fn expect_same_pierce<const N: usize, A: SpatialTree<N>, B: SpatialTree<N>>(
    a: &A,
    b: &B,
    ray: &Ray,
    eps: f64,
) {
    let hit_a = ray_pierce_tree(a, ray).expect("tree A missed");
    let hit_b = ray_pierce_tree(b, ray).expect("tree B missed");
    assert_eq!(hit_a.id, hit_b.id);
    assert!((hit_a.t_ray - hit_b.t_ray).abs() < eps);
    if N == 3 {
        assert!((hit_a.local.u - hit_b.local.u).abs() < eps);
        assert!((hit_a.local.v - hit_b.local.v).abs() < eps);
    }
}

fn sort_slop_hits(hits: &mut [RayHit]) {
    hits.sort_by(|a, b| {
        a.id.cmp(&b.id)
            .then_with(|| a.t_ray.total_cmp(&b.t_ray))
    });
}

fn expect_same_slop_hits(a_in: &[RayHit], b_in: &[RayHit], eps: f64) {
    let mut a = a_in.to_vec();
    let mut b = b_in.to_vec();
    sort_slop_hits(&mut a);
    sort_slop_hits(&mut b);
    assert_eq!(a.len(), b.len());
    for (ha, hb) in a.iter().zip(b.iter()) {
        assert_eq!(ha.id, hb.id);
        assert!((ha.t_ray - hb.t_ray).abs() < eps);
    }
}

fn expect_slop_contact(ray: &Ray, slop: f64, v0: Vec3, v1: Vec3, v2: Vec3, slop_tol: f64) {
    let hit = ray_slop_intersects_triangle(ray, slop, v0, v1, v2, 0).expect("expected slop hit");
    let ray_gap = ray_distance_to_point(ray, hit.point);
    assert!(ray_gap <= slop + slop_tol, "ray_gap={ray_gap} > {slop}+{slop_tol}");
    let (claim_gap, _) = point_triangle_dist(hit.point, v0, v1, v2);
    assert!(claim_gap < 1e-2, "claim_gap={claim_gap}");
}

#[test]
fn disk_triangle_hit_2d_origin_inside() {
    let p0 = Vec2::new(0.0, 0.0);
    let p1 = Vec2::new(2.0, 0.0);
    let p2 = Vec2::new(0.0, 2.0);
    let hit = disk_triangle_hit_2d(0.5_f64, p0, p1, p2, 5.0, 5.0, 5.0, 0.0, 100.0);
    assert!(hit.hit);
    assert!((hit.s - 4.5).abs() < 1e-5);
    assert!(hit.u.abs() < 1e-5);
    assert!(hit.w.abs() < 1e-5);
}

#[test]
fn disk_triangle_hit_2d_vertex_grazing() {
    let p0 = Vec2::new(1.0, 0.0);
    let p1 = Vec2::new(2.0, 0.0);
    let p2 = Vec2::new(1.0, 1.0);
    let hit = disk_triangle_hit_2d(1.0_f64, p0, p1, p2, 10.0, 10.0, 10.0, 0.0, 100.0);
    assert!(hit.hit);
    assert!((hit.s - 10.0).abs() < 1e-5);
    assert!((hit.u - 1.0).abs() < 1e-5);
    assert!(hit.w.abs() < 1e-5);
}

#[test]
fn disk_triangle_hit_2d_constant_s_edge_interior() {
    let p0 = Vec2::new(1.0, 0.0);
    let p1 = Vec2::new(0.0, 1.0);
    let p2 = Vec2::new(3.0, 3.0);
    let sr = 2.0_f64.sqrt();
    let hit = disk_triangle_hit_2d(sr, p0, p1, p2, 5.0, 5.0, 5.0, 0.0, 100.0);
    assert!(hit.hit);
    assert!((hit.u - 0.5).abs() < 1e-4);
    assert!((hit.w - 0.5).abs() < 1e-4);
    assert!(hit.s < 4.0);
}

#[test]
fn disk_triangle_hit_2d_miss() {
    let p0 = Vec2::new(5.0, 0.0);
    let p1 = Vec2::new(6.0, 0.0);
    let p2 = Vec2::new(5.0, 1.0);
    let hit = disk_triangle_hit_2d(0.5, p0, p1, p2, 10.0, 10.0, 10.0, 0.0, 100.0);
    assert!(!hit.hit);
}

#[test]
fn ray_slop_bbox_thin_hit() {
    let ray = Ray::with_bounds(Vec3::new(0.0, 0.0, -1.0), Vec3::new(0.0, 0.0, 1.0), 0.0, 100.0);
    let box_ext = Extents::new(Vec3::new(-1.0, -1.0, 0.0), Vec3::new(1.0, 1.0, 1.0));
    assert!(ray_slop_intersects_bbox(&ray, 0.0, &box_ext));
}

#[test]
fn ray_slop_bbox_slop_only_hit() {
    let ray = Ray::with_bounds(Vec3::new(2.0, 0.0, 0.5), Vec3::new(0.0, 0.0, 1.0), 0.0, 100.0);
    let box_ext = Extents::new(Vec3::new(-1.0, -1.0, 0.0), Vec3::new(1.0, 1.0, 1.0));
    assert!(!ray_aabb_overlaps(&ray, &box_ext));
    assert!(ray_slop_intersects_bbox(&ray, 1.5, &box_ext));
}

#[test]
fn ray_slop_bbox_parallel_miss() {
    let ray = Ray::with_bounds(Vec3::new(0.0, 5.0, 0.5), Vec3::new(1.0, 0.0, 0.0), 0.0, 100.0);
    let box_ext = Extents::new(Vec3::new(-1.0, -1.0, 0.0), Vec3::new(1.0, 1.0, 1.0));
    assert!(!ray_aabb_overlaps(&ray, &box_ext));
    assert!(!ray_slop_intersects_bbox(&ray, 0.5, &box_ext));
}

#[test]
fn ray_pierce_triangle_analytic() {
    let v0 = Vec3::new(0.0, 0.0, 0.0);
    let v1 = Vec3::new(1.0, 0.0, 0.0);
    let v2 = Vec3::new(0.0, 1.0, 0.0);
    let ray = Ray::<f64>::new(Vec3::new(0.2, 0.2, 1.0), Vec3::new(0.0, 0.0, -1.0));

    let hit = ray_pierce_triangle(&ray, v0, v1, v2, 0).expect("expected hit");
    assert!((hit.t_ray - 1.0).abs() < 1e-5);
    assert!((hit.local.u - 0.2).abs() < 1e-4);
    assert!((hit.local.v - 0.2).abs() < 1e-4);
    assert!(hit.point.z().abs() < 1e-5);
}

#[test]
fn ray_pierce_triangle_miss_parallel() {
    let ray = Ray::new(Vec3::new(0.0, 0.0, 1.0), Vec3::new(1.0, 0.0, 0.0));
    let hit = ray_pierce_triangle(
        &ray,
        Vec3::new(0.0, 0.0, 0.0),
        Vec3::new(1.0, 0.0, 0.0),
        Vec3::new(0.0, 1.0, 0.0),
        0,
    );
    assert!(hit.is_none());
}

#[test]
fn ray_point_within_tol_collect() {
    let ray = Ray::<f64>::new(Vec3::new(0.0, 0.0, 0.0), Vec3::new(0.0, 0.0, 1.0));
    let hit = ray_point_within_tol(&ray, Vec3::new(0.1, 0.0, 0.5), 0.2, 7).expect("expected hit");
    assert_eq!(hit.id, 7);
    assert!((hit.t_ray - 0.5).abs() < 1e-6);
}

#[test]
fn ray_pierce_tri_backend_equivalence() {
    let verts = vec![
        Vec3::new(0.0, 0.0, 0.0),
        Vec3::new(1.0, 0.0, 0.0),
        Vec3::new(0.0, 1.0, 0.0),
    ];
    let adj = vec![0, 1, 2];
    let bf = BruteForceTree::<3>::from_mesh(&verts, &adj);
    let morton = BvhTree::<3>::from_mesh(&verts, &adj);
    let legacy = AabbTree::<3>::from_mesh(&verts, &adj);

    let ray = Ray::new(Vec3::new(0.25, 0.25, 2.0), Vec3::new(0.0, 0.0, -1.0));
    expect_same_pierce(&bf, &morton, &ray, 1e-5);
    expect_same_pierce(&bf, &legacy, &ray, 1e-5);
    expect_same_pierce(&morton, &legacy, &ray, 1e-5);

    let m_hit = ray_pierce_tree(&morton, &ray).unwrap();
    assert_eq!(m_hit.id, 0);
}

#[test]
fn ray_collect_points_backend_equivalence() {
    let verts = vec![
        Vec3::new(0.05, 0.0, 0.0),
        Vec3::new(-0.05, 0.0, 0.0),
        Vec3::new(0.0, 0.05, 1.0),
        Vec3::new(0.0, -0.05, 1.0),
        Vec3::new(5.0, 5.0, 5.0),
    ];
    let adj = vec![0, 1, 2, 3, 4];
    let bf = BruteForceTree::<1>::from_mesh(&verts, &adj);
    let morton = BvhTree::<1>::from_mesh(&verts, &adj);

    let ray = Ray::<f64>::new(Vec3::new(0.0, 0.0, 0.0), Vec3::new(0.0, 0.0, 1.0));
    let tol = 0.08;
    let bf_hits = bf.ray_collect(&ray, tol);
    let bv_hits = ray_collect_tree(&morton, &ray, tol);

    assert_eq!(bf_hits.len(), bv_hits.len());
    assert!(bf_hits.len() >= 2);
}

#[test]
fn ray_slop_pierce_triangle_grazing() {
    let v0 = Vec3::new(0.0, 0.0, 0.0);
    let v1 = Vec3::new(1.0, 0.0, 0.0);
    let v2 = Vec3::new(0.0, 1.0, 0.0);
    let ray = Ray::<f64>::new(Vec3::new(0.2, 0.2, 1.0), Vec3::new(0.0, 0.0, -1.0));

    let slop = ray_slop_intersects_triangle(&ray, 0.05_f64, v0, v1, v2, 0).expect("slop hit");
    assert!((slop.t_ray - 1.0).abs() < 0.1);
    assert!(slop.point.z() < 0.05);
    expect_slop_contact(&ray, 0.05, v0, v1, v2, 1e-3);
}

#[test]
fn ray_slop_pierce_triangle_large_tmax() {
    let v0 = Vec3::new(0.0, 0.0, 0.0);
    let v1 = Vec3::new(1.0, 0.0, 0.0);
    let v2 = Vec3::new(0.0, 1.0, 0.0);
    let ray = Ray::with_bounds(Vec3::new(0.2, 0.2, 1.0), Vec3::new(0.0, 0.0, -1.0), 0.0_f64, 1e6);

    let slop = ray_slop_intersects_triangle(&ray, 0.05_f64, v0, v1, v2, 0).expect("slop hit");
    assert!((slop.t_ray - 1.0).abs() < 0.1);
}

#[test]
fn ray_slop_pierce_triangle_cylinder_entry() {
    let v0 = Vec3::new(0.0, 0.0, 5.0);
    let v1 = Vec3::new(1.0, 0.0, 5.0);
    let v2 = Vec3::new(0.0, 0.0, 10.0);
    let ray = Ray::with_bounds(Vec3::new(0.5, 0.0, 15.0), Vec3::new(0.0, 0.0, -1.0), 0.0, 100.0);

    let slop = ray_slop_intersects_triangle(&ray, 0.5, v0, v1, v2, 0).expect("slop hit");
    assert!(slop.t_ray < 6.0);
    assert!(slop.point.z() > 9.0);
    expect_slop_contact(&ray, 0.5, v0, v1, v2, 1e-3);
}

#[test]
fn ray_slop_parallel_plane_hit() {
    let v0 = Vec3::new(0.0, 0.0, 0.0);
    let v1 = Vec3::new(100.0, 0.0, 0.0);
    let v2 = Vec3::new(0.0, 100.0, 0.0);
    let ray = Ray::with_bounds(Vec3::new(-50.0, 0.02, 0.0), Vec3::new(1.0, 0.0, 0.0), 0.0, 200.0);
    let slop = 0.05;

    assert!(ray_pierce_triangle(&ray, v0, v1, v2, 0).is_none());
    let hit = ray_slop_intersects_triangle(&ray, slop, v0, v1, v2, 0).expect("slop hit");
    expect_slop_contact(&ray, slop, v0, v1, v2, 1e-3);
    assert!(hit.point.z().abs() < 0.05);
}

#[test]
fn ray_slop_null_basis_stable() {
    let v0 = Vec3::new(0.0, 0.0, 0.0);
    let v1 = Vec3::new(1.0, 0.0, 0.0);
    let v2 = Vec3::new(0.0, 1.0, 0.0);
    let slop = 0.05;
    let dirs = [
        Vec3::new(0.0, 0.0, 1.0),
        Vec3::new(0.0, 0.0, -1.0),
        Vec3::new(1.0, 0.0, 0.0),
        Vec3::new(0.0, 1.0, 0.0),
        Vec3::new(1.0, 1.0, 1.0).normalized(),
    ];
    for d in dirs {
        let ray = Ray::with_bounds(Vec3::new(0.2, 0.2, 1.0), d, 0.0, 100.0);
        if ray_slop_intersects_triangle(&ray, slop, v0, v1, v2, 0).is_none() {
            continue;
        }
        expect_slop_contact(&ray, slop, v0, v1, v2, 1e-3);
    }
}

#[test]
fn ray_slop_pierce_triangle_matches_thin_at_zero_slop() {
    let v0 = Vec3::new(0.0, 0.0, 0.0);
    let v1 = Vec3::new(1.0, 0.0, 0.0);
    let v2 = Vec3::new(0.0, 1.0, 0.0);
    let ray = Ray::<f64>::new(Vec3::new(0.2, 0.2, 1.0), Vec3::new(0.0, 0.0, -1.0));

    let thin = ray_pierce_triangle(&ray, v0, v1, v2, 0).unwrap();
    let slop = ray_slop_intersects_triangle(&ray, 0.0_f64, v0, v1, v2, 0).unwrap();
    assert!((thin.t_ray - slop.t_ray).abs() < 1e-5);
}

#[test]
fn ray_slop_collect_tri_backend_equivalence() {
    let verts = vec![
        Vec3::new(0.0, 0.0, 9.0),
        Vec3::new(1.0, 0.0, 9.0),
        Vec3::new(0.0, 1.0, 9.0),
        Vec3::new(0.0, 0.0, 1.0),
        Vec3::new(1.0, 0.0, 1.0),
        Vec3::new(0.0, 1.0, 1.0),
        Vec3::new(2.0, 0.0, 5.0),
        Vec3::new(3.0, 0.0, 5.0),
        Vec3::new(2.0, 1.0, 5.0),
        Vec3::new(2.0, 0.0, 0.0),
        Vec3::new(3.0, 0.0, 0.0),
        Vec3::new(2.0, 1.0, 0.0),
    ];
    let faces = vec![
        0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 6, 7, 8, 3, 4, 5,
    ];
    let bf = BruteForceTree::<3>::from_mesh(&verts, &faces);
    let bvh = BvhTree::<3>::from_mesh(&verts, &faces);

    let rays = [
        Ray::with_bounds(Vec3::new(0.2, 0.2, 15.0), Vec3::new(0.0, 0.0, -1.0), 0.0, 100.0),
        Ray::with_bounds(Vec3::new(0.5, 0.1, 12.0), Vec3::new(-0.05, 0.0, -1.0), 0.0, 100.0),
        Ray::with_bounds(Vec3::new(2.4, 0.5, 8.0), Vec3::new(0.0, 0.0, -1.0), 0.0, 50.0),
        Ray::with_bounds(Vec3::new(1.0, 0.5, 6.0), Vec3::new(0.2, 0.1, -1.0), 0.0, 80.0),
    ];
    let slop = 0.35;

    for ray in rays {
        let bf_hits = bf.ray_slop_pierce(&ray, slop);
        let bvh_hits = ray_slop_pierce_tree(&bvh, &ray, slop);
        expect_same_slop_hits(&bf_hits, &bvh_hits, 1e-3);
    }
}

#[test]
fn ray_slop_pierce_min_heap_order() {
    let verts = vec![
        Vec3::new(0.0, 0.0, 9.0),
        Vec3::new(1.0, 0.0, 9.0),
        Vec3::new(0.0, 1.0, 9.0),
        Vec3::new(0.0, 0.0, 1.0),
        Vec3::new(1.0, 0.0, 1.0),
        Vec3::new(0.0, 1.0, 1.0),
    ];
    let faces = vec![0, 1, 2, 3, 4, 5];
    let tree = BvhTree::<3>::from_mesh(&verts, &faces);

    let ray = Ray::with_bounds(Vec3::new(0.2, 0.2, 15.0), Vec3::new(0.0, 0.0, -1.0), 0.0, 100.0);
    let mut hits = ray_slop_pierce_tree(&tree, &ray, 0.5);
    assert!(hits.len() >= 2);

    ray_hits_make_min_heap(&mut hits, Some(&ray));
    let first = ray_hits_pop_min(&mut hits, Some(&ray)).unwrap();
    let second = ray_hits_pop_min(&mut hits, Some(&ray)).unwrap();
    assert!(first.t_ray < second.t_ray);
    assert!(first.point.z() > second.point.z());
}

#[test]
fn ray_pierce_sphere_mesh_3way_equivalence() {
    let mesh = make_icosphere(2);
    let bvh = BvhTree::<3>::from_mesh(&mesh.vertices, &mesh.tri_adj);
    let aabb = AabbTree::<3>::from_mesh(&mesh.vertices, &mesh.tri_adj);
    let bf = BruteForceTree::<3>::from_mesh(&mesh.vertices, &mesh.tri_adj);

    let dirs = random_points_in_bounds(&mesh.vertices, 24, 0xFACE);
    for d in dirs {
        if d.norm() < 0.05 {
            continue;
        }
        let ray = Ray::new(Vec3::ZERO, d);
        expect_same_pierce(&bf, &bvh, &ray, 1e-6);
        expect_same_pierce(&bf, &aabb, &ray, 1e-6);
    }
}
