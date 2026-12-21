use crate::math::{Scalar, Vec3};
use crate::simplex::SimplexView;

/// Euclidean distance between two points.
#[inline]
pub fn point_point_dist<S: Scalar>(a: Vec3<S>, b: Vec3<S>) -> S {
    (a - b).norm()
}

/// Closest point on segment `[a, b]` to `p`. Returns `(distance, param_t)` with `t in [0, 1]`.
#[inline]
pub fn point_segment_dist<S: Scalar>(p: Vec3<S>, a: Vec3<S>, b: Vec3<S>) -> (S, S) {
    let ab = b - a;
    let denom = ab.norm_sq();
    if denom <= S::ZERO || denom.is_nan() {
        return ((p - a).norm(), S::ZERO);
    }
    let t = ((p - a).dot(ab) / denom).clamp(S::ZERO, S::ONE);
    let q = a + ab * t;
    ((p - q).norm(), t)
}

/// Exact closest point on triangle `(a, b, c)` to `p` (Ericson Voronoi regions).
/// Returns `(distance, barycentric_weights)` where `q = w0*a + w1*b + w2*c`.
pub fn point_triangle_dist<S: Scalar>(p: Vec3<S>, a: Vec3<S>, b: Vec3<S>, c: Vec3<S>) -> (S, [S; 3]) {
    let tiny2 = S::from_f64(1e-24);
    let ab = b - a;
    let ac = c - a;
    let ap = p - a;

    let d1 = ab.dot(ap);
    let d2 = ac.dot(ap);
    if d1 <= S::ZERO && d2 <= S::ZERO {
        return ((p - a).norm(), [S::ONE, S::ZERO, S::ZERO]);
    }

    let bp = p - b;
    let d3 = ab.dot(bp);
    let d4 = ac.dot(bp);
    if d3 >= S::ZERO && d4 <= d3 {
        return ((p - b).norm(), [S::ZERO, S::ONE, S::ZERO]);
    }

    let vc = d1 * d4 - d3 * d2;
    if vc <= S::ZERO && d1 >= S::ZERO && d3 <= S::ZERO {
        let denom = d1 - d3;
        let v = if denom.abs() > tiny2 { d1 / denom } else { S::ZERO };
        let q = a + ab * v;
        return ((p - q).norm(), [S::ONE - v, v, S::ZERO]);
    }

    let cp = p - c;
    let d5 = ab.dot(cp);
    let d6 = ac.dot(cp);
    if d6 >= S::ZERO && d5 <= d6 {
        return ((p - c).norm(), [S::ZERO, S::ZERO, S::ONE]);
    }

    let vb = d5 * d2 - d1 * d6;
    if vb <= S::ZERO && d2 >= S::ZERO && d6 <= S::ZERO {
        let denom = d2 - d6;
        let w = if denom.abs() > tiny2 { d2 / denom } else { S::ZERO };
        let q = a + ac * w;
        return ((p - q).norm(), [S::ONE - w, S::ZERO, w]);
    }

    let va = d3 * d6 - d5 * d4;
    if va <= S::ZERO && (d4 - d3) >= S::ZERO && (d5 - d6) >= S::ZERO {
        let denom = (d4 - d3) + (d5 - d6);
        let w = if denom.abs() > tiny2 {
            (d4 - d3) / denom
        } else {
            S::ZERO
        };
        let q = b + (c - b) * w;
        return ((p - q).norm(), [S::ZERO, S::ONE - w, w]);
    }

    let sum = va + vb + vc;
    if sum.abs() <= tiny2 || sum.is_nan() {
        let (d0, t0) = point_segment_dist(p, a, b);
        let (d1, t1) = point_segment_dist(p, b, c);
        let (d2, t2) = point_segment_dist(p, c, a);
        return if d0 <= d1 && d0 <= d2 {
            (d0, [S::ONE - t0, t0, S::ZERO])
        } else if d1 <= d2 {
            (d1, [S::ZERO, S::ONE - t1, t1])
        } else {
            (d2, [t2, S::ZERO, S::ONE - t2])
        };
    }
    let denom = S::ONE / sum;
    let v = vb * denom;
    let w = vc * denom;
    let u = S::ONE - v - w;
    let q = a + ab * v + ac * w;
    ((p - q).norm(), [u, v, w])
}

/// Closest pair of points between segments `[p1, q1]` and `[p2, q2]` (Ericson).
/// Returns `(distance, s, t)` with `s, t in [0, 1]`.
pub fn segment_segment_dist<S: Scalar>(
    p1: Vec3<S>,
    q1: Vec3<S>,
    p2: Vec3<S>,
    q2: Vec3<S>,
) -> (S, S, S) {
    let eps = S::from_f64(1e-18);
    let d1 = q1 - p1;
    let d2 = q2 - p2;
    let r = p1 - p2;
    let a = d1.dot(d1);
    let e = d2.dot(d2);
    let f = d2.dot(r);

    let (s, t) = if a <= eps && e <= eps {
        (S::ZERO, S::ZERO)
    } else if a <= eps {
        (S::ZERO, (f / e).clamp(S::ZERO, S::ONE))
    } else {
        let c = d1.dot(r);
        if e <= eps {
            ((-c / a).clamp(S::ZERO, S::ONE), S::ZERO)
        } else {
            let b = d1.dot(d2);
            let denom = a * e - b * b;
            let mut s = if denom != S::ZERO {
                ((b * f - c * e) / denom).clamp(S::ZERO, S::ONE)
            } else {
                S::ZERO
            };
            let mut t = (b * s + f) / e;
            if t < S::ZERO {
                t = S::ZERO;
                s = (-c / a).clamp(S::ZERO, S::ONE);
            } else if t > S::ONE {
                t = S::ONE;
                s = ((b - c) / a).clamp(S::ZERO, S::ONE);
            }
            (s, t)
        }
    };

    let c1 = p1 + d1 * s;
    let c2 = p2 + d2 * t;
    ((c1 - c2).norm(), s, t)
}

/// Segment-triangle Moller-Trumbore intersection test on `t in [0, 1]`.
pub fn segment_intersects_triangle<S: Scalar>(
    p0: Vec3<S>,
    p1: Vec3<S>,
    a: Vec3<S>,
    b: Vec3<S>,
    c: Vec3<S>,
) -> bool {
    let dir = p1 - p0;
    let e1 = b - a;
    let e2 = c - a;
    let pvec = dir.cross(e2);
    let det = e1.dot(pvec);
    if det.abs() < S::from_f64(1e-15) {
        return false;
    }
    let inv_det = S::ONE / det;
    let tvec = p0 - a;
    let u = tvec.dot(pvec) * inv_det;
    if !(S::ZERO..=S::ONE).contains(&u) {
        return false;
    }
    let qvec = tvec.cross(e1);
    let v = dir.dot(qvec) * inv_det;
    if v < S::ZERO || u + v > S::ONE {
        return false;
    }
    let t = e2.dot(qvec) * inv_det;
    (S::ZERO..=S::ONE).contains(&t)
}

/// Exact distance from segment `[p0, p1]` to triangle `(a, b, c)`.
pub fn segment_triangle_dist<S: Scalar>(
    p0: Vec3<S>,
    p1: Vec3<S>,
    a: Vec3<S>,
    b: Vec3<S>,
    c: Vec3<S>,
) -> S {
    if segment_intersects_triangle(p0, p1, a, b, c) {
        return S::ZERO;
    }
    let d0 = point_triangle_dist(p0, a, b, c).0;
    let d1 = point_triangle_dist(p1, a, b, c).0;
    let e0 = segment_segment_dist(p0, p1, a, b).0;
    let e1 = segment_segment_dist(p0, p1, b, c).0;
    let e2 = segment_segment_dist(p0, p1, c, a).0;
    d0.min(d1).min(e0).min(e1).min(e2)
}

/// Exact Euclidean distance between two triangles `t0` and `t1`.
pub fn triangle_triangle_dist<S: Scalar>(t0: [Vec3<S>; 3], t1: [Vec3<S>; 3]) -> S {
    let e0 = segment_triangle_dist(t0[0], t0[1], t1[0], t1[1], t1[2]);
    let e1 = segment_triangle_dist(t0[1], t0[2], t1[0], t1[1], t1[2]);
    let e2 = segment_triangle_dist(t0[2], t0[0], t1[0], t1[1], t1[2]);
    let f0 = segment_triangle_dist(t1[0], t1[1], t0[0], t0[1], t0[2]);
    let f1 = segment_triangle_dist(t1[1], t1[2], t0[0], t0[1], t0[2]);
    let f2 = segment_triangle_dist(t1[2], t1[0], t0[0], t0[1], t0[2]);
    e0.min(e1).min(e2).min(f0).min(f1).min(f2)
}

#[inline]
pub fn test_point_point<S: Scalar>(p0: &[Vec3<S>; 1], p1: &[Vec3<S>; 1]) -> S {
    point_point_dist(p0[0], p1[0])
}

#[inline]
pub fn test_point_line<S: Scalar>(pa: &[Vec3<S>; 1], pb: &[Vec3<S>; 2]) -> S {
    point_segment_dist(pa[0], pb[0], pb[1]).0
}

#[inline]
pub fn test_point_tri<S: Scalar>(pa: &[Vec3<S>; 1], pb: &[Vec3<S>; 3]) -> S {
    point_triangle_dist(pa[0], pb[0], pb[1], pb[2]).0
}

#[inline]
pub fn test_line_line<S: Scalar>(pa: &[Vec3<S>; 2], pb: &[Vec3<S>; 2]) -> S {
    segment_segment_dist(pa[0], pa[1], pb[0], pb[1]).0
}

pub fn test_line_line_filtered<S: Scalar>(
    pa: &[Vec3<S>; 2],
    pb: &[Vec3<S>; 2],
    angle_threshold: S,
) -> S {
    let (dist, s, t) = segment_segment_dist(pa[0], pa[1], pb[0], pb[1]);
    let xa = Vec3::mix(s, pa[0], pa[1]);
    let xb = Vec3::mix(t, pb[0], pb[1]);
    let da = (pa[1] - pa[0]).normalized();
    let db = (pb[1] - pb[0]).normalized();
    let xab = (xb - xa).normalized();

    if da.dot(xab).abs() > angle_threshold || db.dot(xab).abs() > angle_threshold {
        return S::MAX;
    }
    dist
}

#[inline]
pub fn test_line_tri<S: Scalar>(pa: &[Vec3<S>; 2], pb: &[Vec3<S>; 3]) -> S {
    segment_triangle_dist(pa[0], pa[1], pb[0], pb[1], pb[2])
}

#[inline]
pub fn test_tri_tri<S: Scalar>(pa: &[Vec3<S>; 3], pb: &[Vec3<S>; 3]) -> S {
    triangle_triangle_dist(*pa, *pb)
}

#[inline]
pub fn test_simplex_pair<const NQ: usize, const ND: usize, S: Scalar>(
    q: &[Vec3<S>; NQ],
    d: &[Vec3<S>; ND],
) -> S {
    match (NQ, ND) {
        (1, 1) => point_point_dist(q[0], d[0]),
        (1, 2) => point_segment_dist(q[0], d[0], d[1]).0,
        (1, 3) => point_triangle_dist(q[0], d[0], d[1], d[2]).0,
        (2, 1) => point_segment_dist(d[0], q[0], q[1]).0,
        (2, 2) => segment_segment_dist(q[0], q[1], d[0], d[1]).0,
        (2, 3) => segment_triangle_dist(q[0], q[1], d[0], d[1], d[2]),
        (3, 1) => point_triangle_dist(d[0], q[0], q[1], q[2]).0,
        (3, 2) => segment_triangle_dist(d[0], d[1], q[0], q[1], q[2]),
        (3, 3) => triangle_triangle_dist([q[0], q[1], q[2]], [d[0], d[1], d[2]]),
        _ => S::MAX,
    }
}

pub fn brute_force_nearest<const NQ: usize, const ND: usize, S: Scalar, V: SimplexView<ND, S>>(
    q: &[Vec3<S>; NQ],
    view: &V,
) -> Option<(usize, S)> {
    if view.is_empty() {
        return None;
    }
    let mut best_id = 0usize;
    let mut best_dist = S::INFINITY;
    for i in 0..view.len() {
        let d = test_simplex_pair(q, &view.get_simplex(i));
        if d < best_dist {
            best_dist = d;
            best_id = view.get_index(i);
        }
    }
    Some((best_id, best_dist))
}

pub fn brute_force_neighbors<const NQ: usize, const ND: usize, S: Scalar, V: SimplexView<ND, S>>(
    q: &[Vec3<S>; NQ],
    view: &V,
    tol: S,
) -> Vec<usize> {
    let mut out = Vec::new();
    for i in 0..view.len() {
        if test_simplex_pair(q, &view.get_simplex(i)) < tol {
            out.push(view.get_index(i));
        }
    }
    out
}
