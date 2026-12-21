use crate::math::{Extents, Scalar, Vec3};

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MassPoint<S: Scalar = f64> {
    pub mass: S,
    pub com: Vec3<S>,
}

impl<S: Scalar> Default for MassPoint<S> {
    fn default() -> Self {
        Self {
            mass: S::ZERO,
            com: Vec3::ZERO,
        }
    }
}

pub trait SimplexView<const N: usize, S: Scalar = f64> {
    fn len(&self) -> usize;
    fn is_empty(&self) -> bool {
        self.len() == 0
    }
    fn get_simplex(&self, idx: usize) -> [Vec3<S>; N];
    fn get_index(&self, idx: usize) -> usize;
}

#[derive(Clone, Copy, Debug)]
pub struct FlatSimplexView<'a, const N: usize, S: Scalar = f64> {
    pub data: &'a [Vec3<S>],
}

impl<'a, const N: usize, S: Scalar> FlatSimplexView<'a, N, S> {
    pub fn new(data: &'a [Vec3<S>]) -> Self {
        assert!(N > 0 && data.len().is_multiple_of(N), "data size must be a multiple of N");
        Self { data }
    }
}

impl<'a, const N: usize, S: Scalar> SimplexView<N, S> for FlatSimplexView<'a, N, S> {
    #[inline]
    fn len(&self) -> usize {
        self.data.len() / N
    }

    #[inline]
    fn get_simplex(&self, idx: usize) -> [Vec3<S>; N] {
        let base = idx * N;
        std::array::from_fn(|k| self.data[base + k])
    }

    #[inline]
    fn get_index(&self, idx: usize) -> usize {
        idx
    }
}

#[derive(Clone, Copy, Debug)]
pub struct PermutedSimplexView<'a, const N: usize, S: Scalar = f64> {
    pub vertices: &'a [Vec3<S>],
    pub adjacency: &'a [usize],
    pub permutation: &'a [usize],
}

impl<'a, const N: usize, S: Scalar> PermutedSimplexView<'a, N, S> {
    pub fn new(vertices: &'a [Vec3<S>], adjacency: &'a [usize], permutation: &'a [usize]) -> Self {
        assert!(
            N > 0 && adjacency.len().is_multiple_of(N),
            "adjacency size must be a multiple of N"
        );
        Self {
            vertices,
            adjacency,
            permutation,
        }
    }

    #[inline]
    pub fn get_tuple_ids(&self, sorted_idx: usize) -> [usize; N] {
        let orig = self.permutation[sorted_idx];
        let base = orig * N;
        std::array::from_fn(|k| self.adjacency[base + k])
    }
}

impl<'a, const N: usize, S: Scalar> SimplexView<N, S> for PermutedSimplexView<'a, N, S> {
    #[inline]
    fn len(&self) -> usize {
        self.permutation.len()
    }

    #[inline]
    fn get_simplex(&self, idx: usize) -> [Vec3<S>; N] {
        let ids = self.get_tuple_ids(idx);
        std::array::from_fn(|k| self.vertices[ids[k]])
    }

    #[inline]
    fn get_index(&self, idx: usize) -> usize {
        self.permutation[idx]
    }
}

#[derive(Clone, Debug)]
pub struct SimplexSet<const N: usize, S: Scalar = f64> {
    vertices: Vec<Vec3<S>>,
    adjacency: Vec<usize>,
    coms: Vec<MassPoint<S>>,
    centroids: Vec<Vec3<S>>,
}

impl<const N: usize, S: Scalar> SimplexSet<N, S> {
    pub fn new(vertices: Vec<Vec3<S>>, adjacency: Vec<usize>) -> Self {
        let mut set = Self {
            vertices,
            adjacency,
            coms: Vec::new(),
            centroids: Vec::new(),
        };
        set.refresh();
        set
    }

    pub fn refresh(&mut self) {
        assert!(
            N > 0 && self.adjacency.len().is_multiple_of(N),
            "adjacency size must be a multiple of N"
        );
        let identity: Vec<usize> = (0..(self.adjacency.len() / N)).collect();
        let view = PermutedSimplexView::<N, S>::new(&self.vertices, &self.adjacency, &identity);
        self.coms = calc_com(&view);
        self.centroids = self.coms.iter().map(|mp| mp.com).collect();
    }

    pub fn vertices(&self) -> &[Vec3<S>] {
        &self.vertices
    }

    pub fn adjacency(&self) -> &[usize] {
        &self.adjacency
    }

    pub fn len(&self) -> usize {
        self.adjacency.len() / N
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    pub fn tuple_ids(&self, simplex_id: usize) -> [usize; N] {
        let base = simplex_id * N;
        std::array::from_fn(|k| self.adjacency[base + k])
    }

    pub fn simplex(&self, simplex_id: usize) -> [Vec3<S>; N] {
        let ids = self.tuple_ids(simplex_id);
        std::array::from_fn(|k| self.vertices[ids[k]])
    }

    pub fn permuted_view<'a>(&'a self, permutation: &'a [usize]) -> PermutedSimplexView<'a, N, S> {
        PermutedSimplexView::new(&self.vertices, &self.adjacency, permutation)
    }

    pub fn coms(&self) -> &[MassPoint<S>] {
        &self.coms
    }

    pub fn centroids(&self) -> &[Vec3<S>] {
        &self.centroids
    }
}

#[inline]
pub fn compute_com<const N: usize, S: Scalar>(simplex: &[Vec3<S>; N]) -> MassPoint<S> {
    match N {
        1 => MassPoint {
            mass: S::ONE,
            com: simplex[0],
        },
        2 => MassPoint {
            mass: S::ONE,
            com: (simplex[0] + simplex[1]) * S::HALF,
        },
        3 => {
            let e1 = simplex[1] - simplex[0];
            let e2 = simplex[2] - simplex[0];
            MassPoint {
                mass: S::HALF * e1.cross(e2).norm(),
                com: (simplex[0] + simplex[1] + simplex[2]) / S::THREE,
            }
        }
        _ => {
            let mut sum = Vec3::ZERO;
            for &p in simplex {
                sum += p;
            }
            MassPoint {
                mass: S::ONE,
                com: sum / S::from_f64(N as f64),
            }
        }
    }
}

#[inline]
pub fn compute_extents<const N: usize, S: Scalar>(simplex: &[Vec3<S>; N]) -> Extents<S> {
    let mut out = Extents::empty();
    for &p in simplex {
        out = out.expand_point(p);
    }
    out
}

pub fn calc_com<const N: usize, S: Scalar, V: SimplexView<N, S>>(view: &V) -> Vec<MassPoint<S>> {
    let mut out = Vec::with_capacity(view.len());
    for i in 0..view.len() {
        out.push(compute_com(&view.get_simplex(i)));
    }
    out
}

pub fn calc_extents<const N: usize, S: Scalar, V: SimplexView<N, S>>(view: &V) -> Vec<Extents<S>> {
    let mut out = Vec::with_capacity(view.len());
    for i in 0..view.len() {
        out.push(compute_extents(&view.get_simplex(i)));
    }
    out
}

pub fn map_simplices<const N: usize, S: Scalar, V: SimplexView<N, S>, O: Clone>(
    view: &V,
    default_val: O,
    f: impl Fn([Vec3<S>; N], O) -> O,
) -> Vec<O> {
    let mut out = Vec::with_capacity(view.len());
    for i in 0..view.len() {
        out.push(f(view.get_simplex(i), default_val.clone()));
    }
    out
}
