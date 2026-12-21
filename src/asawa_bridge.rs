use crate::aabb_tree::AabbTree;
use crate::brute_force_tree::BruteForceTree;
use crate::bvh::{BvhTree, SpatialTree};
use crate::math::Vec3;

#[derive(Clone, Debug)]
pub struct ArpProximityIndex<const N: usize, T: SpatialTree<N, f64>> {
    inner: T,
}

impl<const N: usize, T: SpatialTree<N, f64> + Default> Default for ArpProximityIndex<N, T> {
    fn default() -> Self {
        Self::new(T::default())
    }
}

impl<const N: usize, T: SpatialTree<N, f64>> ArpProximityIndex<N, T> {
    pub fn new(inner: T) -> Self {
        Self { inner }
    }

    pub fn inner(&self) -> &T {
        &self.inner
    }

    pub fn inner_mut(&mut self) -> &mut T {
        &mut self.inner
    }
}

#[inline]
fn to_arp(v: asawa::Vec3) -> Vec3<f64> {
    Vec3(v.0)
}

impl<const N: usize, T: SpatialTree<N, f64>> asawa::ProximityIndex for ArpProximityIndex<N, T> {
    fn update(&mut self, vertices: &[asawa::Vec3], adjacency: &[usize]) {
        let arp_verts: Vec<Vec3<f64>> = vertices.iter().copied().map(to_arp).collect();
        self.inner.update(&arp_verts, adjacency);
    }

    fn find_point_neighbors(&self, p: asawa::Vec3, tol: f64) -> Vec<usize> {
        self.inner.find_neighbors(&[to_arp(p)], tol)
    }

    fn find_edge_neighbors(&self, a: asawa::Vec3, b: asawa::Vec3, tol: f64) -> Vec<usize> {
        self.inner.find_neighbors(&[to_arp(a), to_arp(b)], tol)
    }

    fn find_nearest_point(&self, p: asawa::Vec3) -> Option<(usize, f64)> {
        self.inner.find_nearest_with_dist(&[to_arp(p)])
    }
}

pub type BvhProximityIndex<const N: usize> = ArpProximityIndex<N, BvhTree<N, f64>>;
pub type AabbProximityIndex<const N: usize> = ArpProximityIndex<N, AabbTree<N, f64>>;
pub type BruteForceProximityIndex<const N: usize> = ArpProximityIndex<N, BruteForceTree<N, f64>>;
