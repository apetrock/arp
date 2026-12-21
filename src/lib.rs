//! Pure-CPU generic Morton radix BVH, AABB tree, ray-simplex queries, and spatial pyramids.
//!
//! Named for **Jean (Hans) Arp** (1886–1966), German-French Dada pioneer and sculptor known for
//! organic biomorphic forms and chance-ordered spatial compositions, fitting a space-filling
//! Morton hierarchy that clusters arbitrary simplices into nested spatial pyramids.

pub mod aabb_tree;
#[cfg(feature = "asawa")]
pub mod asawa_bridge;
pub mod brute_force_tree;
pub mod bvh;
pub mod cov_tree;
pub mod math;
pub mod morton;
pub mod pairwise;
pub mod radix_tree;
pub mod ray;
pub mod simplex;

pub use aabb_tree::AabbTree;
#[cfg(feature = "asawa")]
pub use asawa_bridge::{
    AabbProximityIndex, ArpProximityIndex, BruteForceProximityIndex, BvhProximityIndex,
};
pub use brute_force_tree::BruteForceTree;
pub use bvh::{BvhTree, SpatialTree};
pub use cov_tree::{
    apply_signature, bilinear_contact_mac, bilinear_dot, leading_eigenvector_sym,
    linear_form_box_range, quad_form6, simplex_measure, unit_vec6, Cov6Tree, CovDirTree,
    CovEdgeTree, CovTriTree, EUCLIDEAN_SIGNATURE_6, LIE_SIGNATURE_R42,
};
pub use math::{Extents, Scalar, Vec2, Vec3};
pub use morton::{
    IeeeF32Morton128IndexedHasher, IeeeF32Morton96Hasher, Morton, Morton128, Morton32, Morton64,
    Morton96, MortonAxis, MortonCode, MortonEncode, MortonHasher, MortonKey, UnitCubeHasher,
};
pub use radix_tree::{NodeResult, RadixTreeNode, TreeResult, TreeView, UNULL};
pub use ray::{HitLocal, Ray, RayHit};
pub use simplex::{FlatSimplexView, MassPoint, PermutedSimplexView, SimplexSet, SimplexView};

pub type T1 = BvhTree<1>;
pub type T2 = BvhTree<2>;
pub type T3 = BvhTree<3>;

pub type A1 = AabbTree<1>;
pub type A2 = AabbTree<2>;
pub type A3 = AabbTree<3>;

pub type BF1 = BruteForceTree<1>;
pub type BF2 = BruteForceTree<2>;
pub type BF3 = BruteForceTree<3>;
