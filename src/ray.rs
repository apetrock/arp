use crate::bvh::SpatialTree;
use crate::math::{Extents, Scalar, Vec2, Vec3};
use crate::pairwise::{point_triangle_dist, segment_segment_dist};
use crate::radix_tree::{traverse_bfs, TreeView, UNULL};
use crate::simplex::SimplexView;
use std::cmp::Ordering;
use std::collections::VecDeque;

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct DiskTriangleHitResult<S: Scalar = f64> {
    pub hit: bool,
    pub s: S,
    pub u: S,
    pub w: S,
}

#[derive(Clone, Copy, Debug)]
struct DiskTriangleBest<S: Scalar> {
    s: S,
    u: S,
    w: S,
}

impl<S: Scalar> Default for DiskTriangleBest<S> {
    fn default() -> Self {
        Self {
            s: S::INFINITY,
            u: S::ZERO,
            w: S::ZERO,
        }
    }
}

fn disk_triangle_point_inside_2d<S: Scalar>(
    p0: Vec2<S>,
    p1: Vec2<S>,
    p2: Vec2<S>,
    p: Vec2<S>,
) -> bool {
    let tiny2 = S::from_f64(1e-24);
    let v0 = p1 - p0;
    let v1 = p2 - p0;
    let v2 = p - p0;
    let dot00 = v0.dot(v0);
    let dot01 = v0.dot(v1);
    let dot02 = v0.dot(v2);
    let dot11 = v1.dot(v1);
    let dot12 = v1.dot(v2);
    let denom = dot00 * dot11 - dot01 * dot01;
    if denom.abs() < tiny2 {
        return false;
    }
    let inv = S::ONE / denom;
    let u = (dot11 * dot02 - dot01 * dot12) * inv;
    let v = (dot00 * dot12 - dot01 * dot02) * inv;
    u >= -S::TINY && v >= -S::TINY && u + v <= S::ONE + S::TINY
}

fn disk_triangle_bary_s_at_point<S: Scalar>(
    p0: Vec2<S>,
    p1: Vec2<S>,
    p2: Vec2<S>,
    s0: S,
    s1: S,
    s2: S,
    p: Vec2<S>,
) -> S {
    let tiny2 = S::from_f64(1e-24);
    let v0 = p1 - p0;
    let v1 = p2 - p0;
    let v2 = p - p0;
    let dot00 = v0.dot(v0);
    let dot01 = v0.dot(v1);
    let dot02 = v0.dot(v2);
    let dot11 = v1.dot(v1);
    let dot12 = v1.dot(v2);
    let denom = dot00 * dot11 - dot01 * dot01;
    if denom.abs() < tiny2 {
        return s0;
    }
    let inv = S::ONE / denom;
    let u = (dot11 * dot02 - dot01 * dot12) * inv;
    let v = (dot00 * dot12 - dot01 * dot02) * inv;
    let w = S::ONE - u - v;
    w * s0 + u * s1 + v * s2
}

fn disk_triangle_consider_contact<S: Scalar>(
    s_axial: S,
    u: S,
    w: S,
    r2: S,
    s_min: S,
    s_max: S,
    best: &mut DiskTriangleBest<S>,
) {
    let perp2 = u * u + w * w;
    let tol2 = S::TINY * S::TINY;
    if perp2 > r2 + tol2 {
        return;
    }
    let h = (r2 - perp2).max(S::ZERO).sqrt();
    let s_entry = s_axial - h;
    if s_entry < s_min - S::TINY || s_entry > s_max + S::TINY {
        return;
    }
    if s_entry < best.s {
        best.s = s_entry;
        best.u = u;
        best.w = w;
    }
}

fn disk_triangle_closest_alpha_segment<S: Scalar>(p0: Vec2<S>, p1: Vec2<S>) -> S {
    let e = p1 - p0;
    let len2 = e.norm_sq();
    if len2 < S::from_f64(1e-24) {
        return S::ZERO;
    }
    (-p0.dot(e) / len2).clamp(S::ZERO, S::ONE)
}

#[allow(clippy::too_many_arguments)]
fn disk_triangle_consider_edge<S: Scalar>(
    r2: S,
    s0: S,
    u0: S,
    w0: S,
    s1: S,
    u1: S,
    w1: S,
    s_min: S,
    s_max: S,
    best: &mut DiskTriangleBest<S>,
) {
    let ds = s1 - s0;
    let du = u1 - u0;
    let dw = w1 - w0;
    let p0 = Vec2::new(u0, w0);
    let p1 = Vec2::new(u1, w1);

    let mut consider_alpha = |alpha: S| {
        if alpha < -S::TINY || alpha > S::ONE + S::TINY {
            return;
        }
        let a = alpha.clamp(S::ZERO, S::ONE);
        let u = u0 + a * du;
        let w = w0 + a * dw;
        let s = s0 + a * ds;
        disk_triangle_consider_contact(s, u, w, r2, s_min, s_max, best);
    };

    consider_alpha(S::ZERO);
    consider_alpha(S::ONE);
    consider_alpha(disk_triangle_closest_alpha_segment(p0, p1));

    let a_coef = du * du + dw * dw;
    let two = S::ONE + S::ONE;
    let four = two + two;
    let b_coef = two * (u0 * du + w0 * dw);
    let c_coef = u0 * u0 + w0 * w0 - r2;
    let coef_eps = S::TINY * S::TINY;
    if a_coef.abs() < coef_eps {
        if b_coef.abs() > coef_eps {
            consider_alpha(-c_coef / b_coef);
        }
        return;
    }
    let disc = b_coef * b_coef - four * a_coef * c_coef;
    if disc < S::ZERO {
        return;
    }
    let sq = disc.max(S::ZERO).sqrt();
    consider_alpha((-b_coef - sq) / (two * a_coef));
    consider_alpha((-b_coef + sq) / (two * a_coef));
}

/// Disk at origin radius `r` in the `uw` plane; triangle verts `(u, w)` with along-ray `s`.
#[allow(clippy::too_many_arguments)]
pub fn disk_triangle_hit_2d<S: Scalar>(
    r: S,
    p0: Vec2<S>,
    p1: Vec2<S>,
    p2: Vec2<S>,
    s0: S,
    s1: S,
    s2: S,
    s_min: S,
    s_max: S,
) -> DiskTriangleHitResult<S> {
    let mut out = DiskTriangleHitResult::default();
    if r <= S::ZERO {
        return out;
    }

    let r2 = r * r;
    let mut best = DiskTriangleBest::default();

    if disk_triangle_point_inside_2d(p0, p1, p2, Vec2::ZERO) {
        let s_origin = disk_triangle_bary_s_at_point(p0, p1, p2, s0, s1, s2, Vec2::ZERO);
        disk_triangle_consider_contact(s_origin, S::ZERO, S::ZERO, r2, s_min, s_max, &mut best);
        if best.s.is_finite() {
            out.hit = true;
            out.s = best.s;
            out.u = best.u;
            out.w = best.w;
            return out;
        }
        best = DiskTriangleBest::default();
    }

    let area_eps = S::TINY * S::TINY;
    let area2 = ((p1.x() - p0.x()) * (p2.y() - p0.y())
        - (p1.y() - p0.y()) * (p2.x() - p0.x()))
    .abs();
    if area2 < area_eps && (p1 - p0).norm_sq() < area_eps && (p2 - p0).norm_sq() < area_eps {
        disk_triangle_consider_contact(s0, p0.x(), p0.y(), r2, s_min, s_max, &mut best);
        disk_triangle_consider_contact(s1, p1.x(), p1.y(), r2, s_min, s_max, &mut best);
        disk_triangle_consider_contact(s2, p2.x(), p2.y(), r2, s_min, s_max, &mut best);
    } else {
        disk_triangle_consider_edge(r2, s0, p0.x(), p0.y(), s1, p1.x(), p1.y(), s_min, s_max, &mut best);
        disk_triangle_consider_edge(r2, s1, p1.x(), p1.y(), s2, p2.x(), p2.y(), s_min, s_max, &mut best);
        disk_triangle_consider_edge(r2, s2, p2.x(), p2.y(), s0, p0.x(), p0.y(), s_min, s_max, &mut best);
    }

    if !best.s.is_finite() {
        return out;
    }

    out.hit = true;
    out.s = best.s;
    out.u = best.u;
    out.w = best.w;
    out
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Ray<S: Scalar = f64> {
    pub origin: Vec3<S>,
    pub dir: Vec3<S>,
    pub t_min: S,
    pub t_max: S,
}

impl<S: Scalar> Default for Ray<S> {
    fn default() -> Self {
        Self {
            origin: Vec3::ZERO,
            dir: Vec3::UNIT_Z,
            t_min: S::ZERO,
            t_max: S::INFINITY,
        }
    }
}

impl<S: Scalar> Ray<S> {
    pub fn new(origin: Vec3<S>, dir: Vec3<S>) -> Self {
        Self::with_bounds(origin, dir, S::ZERO, S::INFINITY)
    }

    pub fn with_bounds(origin: Vec3<S>, dir: Vec3<S>, t_min: S, t_max: S) -> Self {
        let mut r = Self {
            origin,
            dir,
            t_min,
            t_max,
        };
        r.normalize_dir();
        r
    }

    #[inline]
    pub fn at(&self, t: S) -> Vec3<S> {
        self.origin + self.dir * t
    }

    #[inline]
    pub fn normalize_dir(&mut self) {
        let n = self.dir.norm();
        if n > S::TINY * S::TINY {
            self.dir /= n;
        }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct HitLocal<S: Scalar = f64> {
    pub t_seg: S,
    pub u: S,
    pub v: S,
}

impl<S: Scalar> HitLocal<S> {
    #[inline]
    pub fn w(self) -> S {
        S::ONE - self.u - self.v
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct RayHit<S: Scalar = f64> {
    pub id: usize,
    pub t_ray: S,
    pub local: HitLocal<S>,
    pub point: Vec3<S>,
}

#[inline]
pub fn ray_distance_to_point<S: Scalar>(ray: &Ray<S>, p: Vec3<S>) -> S {
    let w = p - ray.origin;
    let perp = w - ray.dir * w.dot(ray.dir);
    perp.norm()
}

#[inline]
pub fn ray_param_on_infinite_line<S: Scalar>(ray: &Ray<S>, p: Vec3<S>) -> S {
    (p - ray.origin).dot(ray.dir)
}

pub fn ray_point_within_tol<S: Scalar>(ray: &Ray<S>, p: Vec3<S>, tol: S, id: usize) -> Option<RayHit<S>> {
    if ray_distance_to_point(ray, p) > tol {
        return None;
    }
    Some(RayHit {
        id,
        t_ray: ray_param_on_infinite_line(ray, p),
        local: HitLocal::default(),
        point: p,
    })
}

pub fn ray_pierce_segment<S: Scalar>(
    ray: &Ray<S>,
    p0: Vec3<S>,
    p1: Vec3<S>,
    id: usize,
) -> Option<RayHit<S>> {
    let eps = S::EPS;
    let edge = p1 - p0;
    let h = ray.dir.cross(edge);
    let det = h.norm_sq();
    if det < eps * eps {
        return None;
    }

    let s = ray.origin - p0;
    let u = s.cross(edge).dot(h) / det;
    if u < ray.t_min - eps || u > ray.t_max + eps {
        return None;
    }

    let v = s.cross(ray.dir).dot(h) / det;
    if v < -eps || v > S::ONE + eps {
        return None;
    }

    Some(RayHit {
        id,
        t_ray: u,
        local: HitLocal {
            t_seg: v,
            u: S::ZERO,
            v: S::ZERO,
        },
        point: ray.at(u),
    })
}

pub fn ray_pierce_triangle<S: Scalar>(
    ray: &Ray<S>,
    v0: Vec3<S>,
    v1: Vec3<S>,
    v2: Vec3<S>,
    id: usize,
) -> Option<RayHit<S>> {
    let eps = S::EPS;
    let e1 = v1 - v0;
    let e2 = v2 - v0;
    let pvec = ray.dir.cross(e2);
    let det = e1.dot(pvec);
    if det.abs() < eps {
        return None;
    }

    let tvec = ray.origin - v0;
    let u = tvec.dot(pvec) / det;
    if u < -eps || u > S::ONE + eps {
        return None;
    }

    let qvec = tvec.cross(e1);
    let v = ray.dir.dot(qvec) / det;
    if v < -eps || u + v > S::ONE + eps {
        return None;
    }

    let t = e2.dot(qvec) / det;
    if t < ray.t_min - eps || t > ray.t_max + eps {
        return None;
    }

    Some(RayHit {
        id,
        t_ray: t,
        local: HitLocal {
            t_seg: S::ZERO,
            u,
            v,
        },
        point: ray.at(t),
    })
}

pub fn ray_null_axes<S: Scalar>(dir: Vec3<S>) -> (Vec3<S>, Vec3<S>) {
    let d = dir.normalized();
    let ax = d.x().abs();
    let ay = d.y().abs();
    let az = d.z().abs();
    let mut a = Vec3::UNIT_X;
    if ay <= ax && ay <= az {
        a = Vec3::UNIT_Y;
    } else if az <= ax && az <= ay {
        a = Vec3::UNIT_Z;
    }
    let e1 = d.cross(a).normalized();
    let e2 = d.cross(e1).normalized();
    (e1, e2)
}

#[inline]
fn ray_slop_coords_of<S: Scalar>(ray: &Ray<S>, e1: Vec3<S>, e2: Vec3<S>, p: Vec3<S>) -> (S, S, S) {
    let rel = p - ray.origin;
    (rel.dot(ray.dir), rel.dot(e1), rel.dot(e2))
}

pub fn ray_slop_intersects_triangle<S: Scalar>(
    ray: &Ray<S>,
    slop: S,
    v0: Vec3<S>,
    v1: Vec3<S>,
    v2: Vec3<S>,
    id: usize,
) -> Option<RayHit<S>> {
    if slop <= S::ZERO {
        return ray_pierce_triangle(ray, v0, v1, v2, id);
    }

    let (e1, e2) = ray_null_axes(ray.dir);
    let (s0, u0, w0) = ray_slop_coords_of(ray, e1, e2, v0);
    let (s1, u1, w1) = ray_slop_coords_of(ray, e1, e2, v1);
    let (s2, u2, w2) = ray_slop_coords_of(ray, e1, e2, v2);

    let dt = disk_triangle_hit_2d(
        slop,
        Vec2::new(u0, w0),
        Vec2::new(u1, w1),
        Vec2::new(u2, w2),
        s0,
        s1,
        s2,
        ray.t_min,
        ray.t_max,
    );
    if !dt.hit {
        return None;
    }

    let perp2 = dt.u * dt.u + dt.w * dt.w;
    let h = (slop * slop - perp2).max(S::ZERO).sqrt();
    let contact = ray.origin + ray.dir * (dt.s + h) + e1 * dt.u + e2 * dt.w;

    let e1_tri = v1 - v0;
    let e2_tri = v2 - v0;
    let tvec = contact - v0;
    let pvec = ray.dir.cross(e2_tri);
    let det = e1_tri.dot(pvec);

    let mut local = HitLocal::default();
    if det.abs() > S::TINY * S::TINY {
        local.u = tvec.dot(pvec) / det;
        let qvec = tvec.cross(e1_tri);
        local.v = ray.dir.dot(qvec) / det;
    }

    Some(RayHit {
        id,
        t_ray: dt.s,
        local,
        point: contact,
    })
}

pub fn ray_distance_to_segment<S: Scalar>(ray: &Ray<S>, p0: Vec3<S>, p1: Vec3<S>) -> S {
    let t_far = if ray.t_max.is_finite() {
        ray.t_max.max(S::ONE)
    } else {
        S::from_f64(1e6)
    };
    let far = ray.origin + ray.dir * t_far;
    segment_segment_dist(ray.origin, far, p0, p1).0
}

pub fn ray_distance_to_triangle<S: Scalar>(ray: &Ray<S>, v0: Vec3<S>, v1: Vec3<S>, v2: Vec3<S>) -> S {
    let (d0, w0) = point_triangle_dist(ray.origin, v0, v1, v2);
    let cp = v0 * w0[0] + v1 * w0[1] + v2 * w0[2];
    let t_proj = ray_param_on_infinite_line(ray, cp);
    let on_ray = ray.at(t_proj);
    let (d1, _) = point_triangle_dist(on_ray, v0, v1, v2);
    d0.min(d1)
}

pub fn ray_pierce_simplex<const N: usize, S: Scalar>(
    ray: &Ray<S>,
    simplex: &[Vec3<S>; N],
    id: usize,
) -> Option<RayHit<S>> {
    match N {
        1 => {
            if ray_distance_to_point(ray, simplex[0]) > S::EPS {
                return None;
            }
            let t_ray = ray_param_on_infinite_line(ray, simplex[0]);
            if t_ray < ray.t_min || t_ray > ray.t_max {
                return None;
            }
            Some(RayHit {
                id,
                t_ray,
                local: HitLocal::default(),
                point: simplex[0],
            })
        }
        2 => ray_pierce_segment(ray, simplex[0], simplex[1], id),
        3 => ray_pierce_triangle(ray, simplex[0], simplex[1], simplex[2], id),
        _ => None,
    }
}

pub fn ray_slop_intersects_simplex<const N: usize, S: Scalar>(
    ray: &Ray<S>,
    slop: S,
    simplex: &[Vec3<S>; N],
    id: usize,
) -> Option<RayHit<S>> {
    match N {
        3 => ray_slop_intersects_triangle(ray, slop, simplex[0], simplex[1], simplex[2], id),
        2 => {
            if slop <= S::ZERO {
                return ray_pierce_segment(ray, simplex[0], simplex[1], id);
            }
            let (e1, e2) = ray_null_axes(ray.dir);
            let (s0, u0, w0) = ray_slop_coords_of(ray, e1, e2, simplex[0]);
            let (s1, u1, w1) = ray_slop_coords_of(ray, e1, e2, simplex[1]);
            let dt = disk_triangle_hit_2d(
                slop,
                Vec2::new(u0, w0),
                Vec2::new(u1, w1),
                Vec2::new(u1, w1),
                s0,
                s1,
                s1,
                ray.t_min,
                ray.t_max,
            );
            if !dt.hit {
                return None;
            }
            let perp2 = dt.u * dt.u + dt.w * dt.w;
            let h = (slop * slop - perp2).max(S::ZERO).sqrt();
            Some(RayHit {
                id,
                t_ray: dt.s,
                local: HitLocal::default(),
                point: ray.origin + ray.dir * (dt.s + h) + e1 * dt.u + e2 * dt.w,
            })
        }
        1 => {
            if slop <= S::ZERO {
                ray_pierce_simplex(ray, simplex, id)
            } else {
                ray_point_within_tol(ray, simplex[0], slop, id)
            }
        }
        _ => None,
    }
}

pub fn ray_distance_to_simplex<const N: usize, S: Scalar>(ray: &Ray<S>, simplex: &[Vec3<S>; N]) -> S {
    match N {
        1 => ray_distance_to_point(ray, simplex[0]),
        2 => ray_distance_to_segment(ray, simplex[0], simplex[1]),
        3 => ray_distance_to_triangle(ray, simplex[0], simplex[1], simplex[2]),
        _ => S::INFINITY,
    }
}

pub fn ray_collect_simplex_within_tol<const N: usize, S: Scalar>(
    ray: &Ray<S>,
    simplex: &[Vec3<S>; N],
    tol: S,
    id: usize,
    out: &mut Vec<RayHit<S>>,
) -> bool {
    let d = ray_distance_to_simplex(ray, simplex);
    if d > tol {
        return false;
    }
    out.push(RayHit {
        id,
        t_ray: ray_param_on_infinite_line(ray, simplex[0]),
        local: HitLocal::default(),
        point: simplex[0],
    });
    true
}

pub fn ray_aabb_interval<S: Scalar>(ray: &Ray<S>, box_ext: &Extents<S>) -> Option<(S, S)> {
    let mut t0 = ray.t_min;
    let mut t1 = ray.t_max;
    let dir_eps = S::TINY * S::TINY;

    for axis in 0..3 {
        let d = ray.dir[axis];
        if d.abs() <= dir_eps {
            if ray.origin[axis] < box_ext.min[axis] - S::TINY
                || ray.origin[axis] > box_ext.max[axis] + S::TINY
            {
                return None;
            }
            continue;
        }
        let inv = S::ONE / d;
        let mut t_near = (box_ext.min[axis] - ray.origin[axis]) * inv;
        let mut t_far = (box_ext.max[axis] - ray.origin[axis]) * inv;
        if inv < S::ZERO {
            std::mem::swap(&mut t_near, &mut t_far);
        }
        t0 = t0.max(t_near);
        t1 = t1.min(t_far);
        if t0 > t1 {
            return None;
        }
    }
    Some((t0, t1))
}

#[inline]
pub fn ray_aabb_overlaps<S: Scalar>(ray: &Ray<S>, box_ext: &Extents<S>) -> bool {
    ray_aabb_interval(ray, box_ext).is_some()
}

#[inline]
pub fn ray_slop_intersects_bbox<S: Scalar>(ray: &Ray<S>, slop: S, box_ext: &Extents<S>) -> bool {
    if slop <= S::ZERO {
        ray_aabb_overlaps(ray, box_ext)
    } else {
        ray_aabb_interval(ray, &box_ext.inflate(slop)).is_some()
    }
}

#[inline]
fn ray_hit_less<S: Scalar>(a: &RayHit<S>, b: &RayHit<S>, ray: Option<&Ray<S>>) -> bool {
    let tie = S::TINY;
    if a.t_ray + tie < b.t_ray {
        true
    } else if b.t_ray + tie < a.t_ray {
        false
    } else {
        match ray {
            Some(r) => ray_distance_to_point(r, a.point) < ray_distance_to_point(r, b.point),
            None => a.t_ray.total_cmp(&b.t_ray) == Ordering::Less,
        }
    }
}

fn sift_down_min<S: Scalar>(hits: &mut [RayHit<S>], mut idx: usize, ray: Option<&Ray<S>>) {
    let len = hits.len();
    loop {
        let left = 2 * idx + 1;
        if left >= len {
            break;
        }
        let right = left + 1;
        let smallest = if right < len && ray_hit_less(&hits[right], &hits[left], ray) {
            right
        } else {
            left
        };
        if ray_hit_less(&hits[smallest], &hits[idx], ray) {
            hits.swap(idx, smallest);
            idx = smallest;
        } else {
            break;
        }
    }
}

pub fn ray_hits_make_min_heap<S: Scalar>(hits: &mut [RayHit<S>], ray: Option<&Ray<S>>) {
    if hits.len() <= 1 {
        return;
    }
    for i in (0..(hits.len() / 2)).rev() {
        sift_down_min(hits, i, ray);
    }
}

pub fn ray_hits_pop_min<S: Scalar>(hits: &mut Vec<RayHit<S>>, ray: Option<&Ray<S>>) -> Option<RayHit<S>> {
    if hits.is_empty() {
        return None;
    }
    let last = hits.len() - 1;
    hits.swap(0, last);
    let min_hit = hits.pop();
    if !hits.is_empty() {
        sift_down_min(hits, 0, ray);
    }
    min_hit
}

pub fn ray_slop_traverse_leaves<S: Scalar>(
    view: &TreeView<'_, S>,
    mut leaf_fn: impl FnMut(usize),
    mut should_continue: impl FnMut(&Extents<S>) -> bool,
) {
    if view.is_empty() {
        return;
    }
    if view.internal_count() == 0 || !view.has_bbox() {
        for i in 0..view.leaf_count() {
            leaf_fn(i);
        }
        return;
    }

    let mut queue = VecDeque::with_capacity(64);
    queue.push_back(0usize);
    while let Some(cid) = queue.pop_front() {
        let cnode = &view.internal[cid];
        if cnode.split == UNULL {
            continue;
        }
        if !should_continue(view.internal_bbox(cid)) {
            continue;
        }
        if cnode.left_leaf() {
            if should_continue(view.leaf_bbox(cnode.start)) {
                leaf_fn(cnode.start);
            }
        } else {
            queue.push_back(cnode.split);
        }
        if cnode.right_leaf() {
            if should_continue(view.leaf_bbox(cnode.end)) {
                leaf_fn(cnode.end);
            }
        } else {
            queue.push_back(cnode.split + 1);
        }
    }
}

pub fn ray_slop_pierce_heap<const N: usize, S: Scalar, V: SimplexView<N, S>>(
    view: &TreeView<'_, S>,
    data: &V,
    ray: &Ray<S>,
    slop: S,
) -> Vec<RayHit<S>> {
    let mut hits = Vec::new();
    ray_slop_traverse_leaves(
        view,
        |leaf_id| {
            let pid = view.index(leaf_id);
            let simplex = data.get_simplex(leaf_id);
            if let Some(hit) = ray_slop_intersects_simplex(ray, slop, &simplex, pid) {
                hits.push(hit);
            }
        },
        |box_ext| ray_slop_intersects_bbox(ray, slop, box_ext),
    );
    if !hits.is_empty() {
        ray_hits_make_min_heap(&mut hits, Some(ray));
    }
    hits
}

pub fn ray_slop_pierce_nearest<const N: usize, S: Scalar, V: SimplexView<N, S>>(
    view: &TreeView<'_, S>,
    data: &V,
    ray: &Ray<S>,
    slop: S,
    reject: Option<&dyn Fn(usize) -> bool>,
) -> Option<RayHit<S>> {
    let mut hits = ray_slop_pierce_heap::<N, S, V>(view, data, ray, slop);
    while let Some(hit) = ray_hits_pop_min(&mut hits, Some(ray)) {
        if reject.is_none_or(|rej| !rej(hit.id)) {
            return Some(hit);
        }
    }
    None
}

pub fn ray_collect_within_tol<const N: usize, S: Scalar, V: SimplexView<N, S>>(
    view: &TreeView<'_, S>,
    data: &V,
    ray: &Ray<S>,
    tol: S,
) -> Vec<RayHit<S>> {
    let mut hits = Vec::new();
    if view.is_empty() {
        return hits;
    }

    if view.internal_count() == 0 || !view.has_bbox() {
        for leaf_id in 0..view.leaf_count() {
            let pid = view.index(leaf_id);
            ray_collect_simplex_within_tol(ray, &data.get_simplex(leaf_id), tol, pid, &mut hits);
        }
        return hits;
    }

    traverse_bfs(
        view.internal,
        view.leaf,
        |_, _| {},
        |_, leaf_id, _| {
            let pid = view.index(leaf_id);
            ray_collect_simplex_within_tol(ray, &data.get_simplex(leaf_id), tol, pid, &mut hits);
        },
        |node_id, _| {
            let box_ext = view.internal_bbox(node_id);
            let c = box_ext.center();
            let r = box_ext.mag() + tol;
            ray_distance_to_point(ray, c) <= r
        },
    );
    hits
}

pub fn ray_pierce_tree<const N: usize, S: Scalar, T: SpatialTree<N, S>>(
    tree: &T,
    ray: &Ray<S>,
) -> Option<RayHit<S>> {
    if tree.is_empty() {
        return None;
    }
    ray_slop_pierce_nearest::<N, S, _>(
        &tree.tree_view(),
        &tree.permuted_view(),
        ray,
        S::ZERO,
        None,
    )
}

pub fn ray_slop_pierce_tree<const N: usize, S: Scalar, T: SpatialTree<N, S>>(
    tree: &T,
    ray: &Ray<S>,
    slop: S,
) -> Vec<RayHit<S>> {
    if tree.is_empty() {
        return Vec::new();
    }
    ray_slop_pierce_heap::<N, S, _>(&tree.tree_view(), &tree.permuted_view(), ray, slop)
}

pub fn ray_slop_pierce_tree_nearest<const N: usize, S: Scalar, T: SpatialTree<N, S>>(
    tree: &T,
    ray: &Ray<S>,
    slop: S,
    reject: Option<&dyn Fn(usize) -> bool>,
) -> Option<RayHit<S>> {
    if tree.is_empty() {
        return None;
    }
    ray_slop_pierce_nearest::<N, S, _>(
        &tree.tree_view(),
        &tree.permuted_view(),
        ray,
        slop,
        reject,
    )
}

pub fn ray_collect_tree<const N: usize, S: Scalar, T: SpatialTree<N, S>>(
    tree: &T,
    ray: &Ray<S>,
    tol: S,
) -> Vec<RayHit<S>> {
    if tree.is_empty() {
        return Vec::new();
    }
    ray_collect_within_tol::<N, S, _>(&tree.tree_view(), &tree.permuted_view(), ray, tol)
}
