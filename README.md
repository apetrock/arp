# arp

*Named for Jean (Hans) Arp (1886–1966).*

Pure-CPU generic Morton radix BVH, AABB tree, covariance trees, ray-simplex queries, and bottom-up spatial pyramids (`f32`/`f64`, 32–128-bit Morton hashes).

## Key Types

- `BvhTree<N>` (`T1`, `T2`, `T3`), `AabbTree<N>` (`A1`, `A2`, `A3`), and exact `BruteForceTree<N>` (`BF1`, `BF2`, `BF3`).
- `CovDirTree`, `CovEdgeTree`, `CovTriTree`, and `Cov6Tree` (including $\mathbb{R}^{4,2}$ Lie-sphere contact bounds).
- `Scalar`, `Vec2`, `Vec3`, `Extents`, `Ray`, `RayHit`, and `SpatialTree`.
- Optional `asawa` feature (`asawa_bridge`): `ArpProximityIndex`, `BvhProximityIndex`, `AabbProximityIndex`, `BruteForceProximityIndex`.

## Usage

```toml
[dependencies]
arp = { git = "https://github.com/apetrock/arp" }
# Optional asawa proximity bridge:
# arp = { git = "https://github.com/apetrock/arp", features = ["asawa"] }
```

## Part of `libgaudi`

Interactive demos: <https://apetrock.github.io/#/libgaudi>

## License

Dual-licensed under [MIT](LICENSE-MIT) or [Apache-2.0](LICENSE-APACHE).
