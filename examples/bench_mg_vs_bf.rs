use std::collections::{BTreeSet, HashMap, VecDeque};
use std::time::Instant;

use arp::BvhProximityIndex;
use asawa::math::point_point_dist;
use asawa::{
    ccd_edge_edge_interval, ccd_vertex_face_interval, BruteForceIndex, MgConfig, MgHierarchy,
    MgLevel, MgProximityIndex, ProximityIndex, Shell, Vec3,
};

fn make_pinched_figure8_torus(nu: usize, nv: usize, minor_r: f64, gap: f64) -> Shell {
    let mut torus = Shell::torus(nu, nv, 1.0, minor_r);
    let a = minor_r + 0.5 * gap;
    let rx = 1.15_f64;
    let ry = 1.65_f64;
    let tau = 2.0 * std::f64::consts::PI;

    for i in 0..nu {
        let u = tau * (i as f64) / (nu as f64);
        let cu = u.cos();
        let su = u.sin();
        let s2 = su * su;
        let r = a + (rx - a) * s2;
        let xc = cu * r;
        let yc = ry * su;
        let dx = -su * r + cu * (rx - a) * 2.0 * su * cu;
        let dy = ry * cu;
        let len = (dx * dx + dy * dy).sqrt();
        let nx = dy / len;
        let ny = -dx / len;

        for j in 0..nv {
            let v = tau * (j as f64) / (nv as f64);
            let cv = v.cos();
            let sv = v.sin();
            torus.positions[i * nv + j] =
                Vec3::new(xc + minor_r * cv * nx, yc + minor_r * cv * ny, minor_r * sv);
        }
    }
    torus
}

fn bfs_dists_l0(l0: &MgLevel, start: usize) -> HashMap<usize, usize> {
    let mut dist = HashMap::new();
    dist.insert(start, 0usize);
    let mut q = VecDeque::new();
    q.push_back((start, 0usize));
    while let Some((u, d)) = q.pop_front() {
        for &v in &l0.adj_idx[l0.adj_ptr[u]..l0.adj_ptr[u + 1]] {
            if let std::collections::hash_map::Entry::Vacant(e) = dist.entry(v) {
                e.insert(d + 1);
                q.push_back((v, d + 1));
            }
        }
    }
    dist
}

fn bounded_bfs_l0(l0: &MgLevel, start: usize, r_excl: usize) -> HashMap<usize, usize> {
    let mut dist = HashMap::new();
    dist.insert(start, 0usize);
    if r_excl == 0 {
        return dist;
    }
    let mut q = VecDeque::new();
    q.push_back((start, 0usize));
    while let Some((u, d)) = q.pop_front() {
        if d >= r_excl {
            continue;
        }
        for &v in &l0.adj_idx[l0.adj_ptr[u]..l0.adj_ptr[u + 1]] {
            if let std::collections::hash_map::Entry::Vacant(e) = dist.entry(v) {
                e.insert(d + 1);
                q.push_back((v, d + 1));
            }
        }
    }
    dist
}

fn bench_topo_nn() {
    println!("=== Benchmark 1: Pinched Figure-8 Torus nearest_topologically_distant (200 queries, r_excl=8) ===");
    println!(
        "{:<8} {:<6} {:<10} {:<10} {:<10} {:<9} {:<9} {:<10} {:<12}",
        "V", "Lvls", "MG build", "MG query", "BF query", "Speedup", "Visited", "BFS skip%", "Pruned(T/C)"
    );

    let r_excl = 8usize;
    let gap = 0.03_f64;
    for (nu, nv) in [(48usize, 16usize), (96, 32), (192, 64)] {
        let torus = make_pinched_figure8_torus(nu, nv, 0.22, gap);
        let t_build0 = Instant::now();
        let mg = MgHierarchy::from_shell(&torus, MgConfig::default());
        let mg_build_ms = t_build0.elapsed().as_secs_f64() * 1000.0;

        let l0 = &mg.levels[0];
        let n = l0.positions.len();
        let step = (n / 198).max(1);
        let mut queries: Vec<usize> = (0..n).step_by(step).take(198).collect();
        queries.push(nv / 2);
        queries.push((nu / 2) * nv + nv / 2);

        let mut mg_answers = Vec::with_capacity(queries.len());
        let mut sum_visited = 0usize;
        let mut sum_bfs = 0usize;
        let mut sum_tp = 0usize;
        let mut sum_tc = 0usize;

        let t_mg0 = Instant::now();
        for &q in &queries {
            let (res, st) = mg.nearest_topologically_distant(q, r_excl);
            mg_answers.push(res);
            sum_visited += st.nodes_visited;
            sum_bfs += st.fine_bfs_used;
            sum_tp += st.topo_pruned;
            sum_tc += st.topo_certified;
        }
        let mg_query_ms = t_mg0.elapsed().as_secs_f64() * 1000.0;

        let t_bf0 = Instant::now();
        let mut bf_answers = Vec::with_capacity(queries.len());
        for &q in &queries {
            let excl = bounded_bfs_l0(l0, q, r_excl);
            let qp = l0.positions[q];
            let mut best: Option<(usize, f64)> = None;
            for (y, &py) in l0.positions.iter().enumerate() {
                if excl.contains_key(&y) {
                    continue;
                }
                let d = point_point_dist(qp, py);
                if best.is_none_or(|(bi, bd)| d < bd || (d == bd && y < bi)) {
                    best = Some((y, d));
                }
            }
            bf_answers.push(best);
        }
        let bf_query_ms = t_bf0.elapsed().as_secs_f64() * 1000.0;

        for (i, (g, e)) in mg_answers.iter().zip(&bf_answers).enumerate() {
            assert_eq!(g.map(|x| x.0), e.map(|x| x.0), "parity mismatch query {i}");
        }

        let nq = queries.len() as f64;
        let bfs_skip_pct = 100.0 * (1.0 - (sum_bfs as f64) / nq);
        println!(
            "{:<8} {:<6} {:>7.2} ms {:>7.2} ms {:>7.2} ms {:>7.2}x {:>9.1} {:>9.1}% {}/{}",
            n,
            mg.level_count(),
            mg_build_ms,
            mg_query_ms,
            bf_query_ms,
            bf_query_ms / mg_query_ms.max(1e-6),
            (sum_visited as f64) / nq,
            bfs_skip_pct,
            sum_tp,
            sum_tc
        );
    }
}

fn bench_tight_inclusion_ccd() {
    println!("\n=== Benchmark 2: Pinched Figure-8 Torus Tight-Inclusion EE & VF CCD (tol=0.0, r_excl=8) ===");
    println!(
        "{:<7} {:<7} {:<7} {:<10} {:<10} {:<9} {:<10} {:<10} {:<9} {:<10}",
        "V", "E", "F", "MG EE ms", "BF EE ms", "EE spd", "MG VF ms", "BF VF ms", "VF spd", "Hits(EE/VF)"
    );

    let r_excl = 8usize;
    let gap = 0.03_f64;
    for (nu, nv, run_bf) in [(32usize, 12usize, true), (48, 16, true), (96, 32, false), (192, 64, false)] {
        let torus = make_pinched_figure8_torus(nu, nv, 0.22, gap);
        let mg = MgHierarchy::from_shell(&torus, MgConfig::default());
        let l0 = &mg.levels[0];
        let disp: Vec<Vec3> = l0
            .positions
            .iter()
            .map(|p| {
                let dir = if p.0[0] >= 0.0 { -1.0 } else { 1.0 };
                let w = (-p.0[1] * p.0[1] / 0.35).exp();
                Vec3::new(dir * gap * w, 0.0, 0.0)
            })
            .collect();
        let (e_flat, _) = torus.edge_vert_ids_and_map();
        let (f_flat, _) = torus.face_vert_ids_and_map();
        let edges: Vec<[usize; 2]> = e_flat.as_chunks::<2>().0.to_vec();
        let faces: Vec<[usize; 3]> = f_flat.as_chunks::<3>().0.to_vec();

        let t_ee0 = Instant::now();
        let (ee_hits, _) = mg.self_ccd_edge_edge(&edges, &disp, r_excl, 0.0);
        let mg_ee_ms = t_ee0.elapsed().as_secs_f64() * 1000.0;

        let t_vf0 = Instant::now();
        let (vf_hits, _) = mg.self_ccd_vertex_face(&faces, &disp, r_excl, 0.0);
        let mg_vf_ms = t_vf0.elapsed().as_secs_f64() * 1000.0;

        if run_bf {
            let all_bfs: Vec<HashMap<usize, usize>> =
                (0..l0.positions.len()).map(|v| bfs_dists_l0(l0, v)).collect();

            let t_bf_ee0 = Instant::now();
            let mut bf_ee: BTreeSet<(usize, usize)> = BTreeSet::new();
            for (i, &[u1, v1]) in edges.iter().enumerate() {
                for (j, &[u2, v2]) in edges.iter().enumerate().skip(i + 1) {
                    if all_bfs[u1].get(&u2).copied().is_some_and(|d| d <= r_excl)
                        || all_bfs[u1].get(&v2).copied().is_some_and(|d| d <= r_excl)
                        || all_bfs[v1].get(&u2).copied().is_some_and(|d| d <= r_excl)
                        || all_bfs[v1].get(&v2).copied().is_some_and(|d| d <= r_excl)
                    {
                        continue;
                    }
                    if ccd_edge_edge_interval(
                        l0.positions[u1],
                        l0.positions[v1],
                        disp[u1],
                        disp[v1],
                        l0.positions[u2],
                        l0.positions[v2],
                        disp[u2],
                        disp[v2],
                        0.0,
                        0.0,
                        1.0,
                    )
                    .is_some()
                    {
                        bf_ee.insert((i, j));
                    }
                }
            }
            let bf_ee_ms = t_bf_ee0.elapsed().as_secs_f64() * 1000.0;
            let mg_ee_set: BTreeSet<(usize, usize)> =
                ee_hits.iter().map(|h| (h.edge_a, h.edge_b)).collect();
            assert_eq!(mg_ee_set, bf_ee, "EE CCD mismatch at ({nu},{nv})");

            let t_bf_vf0 = Instant::now();
            let mut bf_vf: BTreeSet<(usize, usize)> = BTreeSet::new();
            for v in 0..l0.positions.len() {
                for (fi, &[f0, f1, f2]) in faces.iter().enumerate() {
                    if all_bfs[v].get(&f0).copied().is_some_and(|d| d <= r_excl)
                        || all_bfs[v].get(&f1).copied().is_some_and(|d| d <= r_excl)
                        || all_bfs[v].get(&f2).copied().is_some_and(|d| d <= r_excl)
                    {
                        continue;
                    }
                    if ccd_vertex_face_interval(
                        l0.positions[v],
                        disp[v],
                        l0.positions[f0],
                        l0.positions[f1],
                        l0.positions[f2],
                        disp[f0],
                        disp[f1],
                        disp[f2],
                        0.0,
                        0.0,
                        1.0,
                    )
                    .is_some()
                    {
                        bf_vf.insert((v, fi));
                    }
                }
            }
            let bf_vf_ms = t_bf_vf0.elapsed().as_secs_f64() * 1000.0;
            let mg_vf_set: BTreeSet<(usize, usize)> =
                vf_hits.iter().map(|h| (h.vert, h.face)).collect();
            assert_eq!(mg_vf_set, bf_vf, "VF CCD mismatch at ({nu},{nv})");

            println!(
                "{:<7} {:<7} {:<7} {:>7.2} ms {:>7.2} ms {:>7.1}x {:>7.2} ms {:>7.2} ms {:>7.1}x {}/{}",
                l0.positions.len(),
                edges.len(),
                faces.len(),
                mg_ee_ms,
                bf_ee_ms,
                bf_ee_ms / mg_ee_ms.max(1e-6),
                mg_vf_ms,
                bf_vf_ms,
                bf_vf_ms / mg_vf_ms.max(1e-6),
                ee_hits.len(),
                vf_hits.len()
            );
        } else {
            println!(
                "{:<7} {:<7} {:<7} {:>7.2} ms {:>10} {:>9} {:>7.2} ms {:>10} {:>9} {}/{}",
                l0.positions.len(),
                edges.len(),
                faces.len(),
                mg_ee_ms,
                "n/a",
                "n/a",
                mg_vf_ms,
                "n/a",
                "n/a",
                ee_hits.len(),
                vf_hits.len()
            );
        }
    }
}

fn bench_proximity_index_3way() {
    println!("\n=== Benchmark 3: ProximityIndex<3> 3-Way (200 point-nbr tol=0.18 + 200 nearest queries) ===");
    println!(
        "{:<8} {:<10} {:<11} {:<10} {:<11} {:<10} {:<10} {:<10}",
        "Faces", "BF build", "BVH build", "MG build", "MG refit", "BF query", "BVH query", "MG query"
    );

    for subdiv in [4usize, 5usize] {
        let shell = Shell::icosphere(Vec3::ZERO, 1.0, subdiv);
        let verts = &shell.positions;
        let (face_adj, _) = shell.face_vert_ids_and_map();
        let deformed: Vec<Vec3> = verts
            .iter()
            .enumerate()
            .map(|(i, &p)| {
                let s = 0.03 * (i as f64 * 0.31).sin();
                Vec3::new(p.x() * 1.05, p.y() * 0.96, p.z() + s)
            })
            .collect();

        let mut bf = BruteForceIndex::<3>::new();
        let mut bvh = BvhProximityIndex::<3>::default();
        let mut mg = MgProximityIndex::<3>::default();

        let t0 = Instant::now();
        bf.update(verts, &face_adj);
        let bf_b = t0.elapsed().as_secs_f64() * 1000.0;

        let t1 = Instant::now();
        bvh.update(verts, &face_adj);
        let bvh_b = t1.elapsed().as_secs_f64() * 1000.0;

        let t2 = Instant::now();
        mg.update(verts, &face_adj);
        let mg_b = t2.elapsed().as_secs_f64() * 1000.0;

        let t3 = Instant::now();
        mg.update(&deformed, &face_adj);
        let mg_refit = t3.elapsed().as_secs_f64() * 1000.0;

        bf.update(&deformed, &face_adj);
        bvh.update(&deformed, &face_adj);

        let queries: Vec<Vec3> = (0..200)
            .map(|k| {
                let a = (k as f64) * 0.73;
                let b = (k as f64) * 1.19;
                Vec3::new(1.02 * a.cos() * b.sin(), 1.02 * a.sin() * b.sin(), 1.02 * b.cos())
            })
            .collect();
        let tol = 0.18;

        let tb0 = Instant::now();
        let bf_res: Vec<(Vec<usize>, f64)> = queries
            .iter()
            .map(|&q| (bf.find_point_neighbors(q, tol), bf.find_nearest_point(q).unwrap().1))
            .collect();
        let bf_q = tb0.elapsed().as_secs_f64() * 1000.0;

        let tb1 = Instant::now();
        let bvh_res: Vec<(Vec<usize>, f64)> = queries
            .iter()
            .map(|&q| (bvh.find_point_neighbors(q, tol), bvh.find_nearest_point(q).unwrap().1))
            .collect();
        let bvh_q = tb1.elapsed().as_secs_f64() * 1000.0;

        let tb2 = Instant::now();
        let mg_res: Vec<(Vec<usize>, f64)> = queries
            .iter()
            .map(|&q| (mg.find_point_neighbors(q, tol), mg.find_nearest_point(q).unwrap().1))
            .collect();
        let mg_q = tb2.elapsed().as_secs_f64() * 1000.0;

        for i in 0..queries.len() {
            let s_bf: BTreeSet<usize> = bf_res[i].0.iter().copied().collect();
            let s_bvh: BTreeSet<usize> = bvh_res[i].0.iter().copied().collect();
            let s_mg: BTreeSet<usize> = mg_res[i].0.iter().copied().collect();
            assert_eq!(s_bf, s_bvh);
            assert_eq!(s_bf, s_mg);
            assert!((bf_res[i].1 - bvh_res[i].1).abs() < 1e-8);
            assert!((bf_res[i].1 - mg_res[i].1).abs() < 1e-8);
        }

        println!(
            "{:<8} {:>7.2} ms {:>8.2} ms {:>7.2} ms {:>8.2} ms {:>7.2} ms {:>7.2} ms {:>7.2} ms",
            face_adj.len() / 3,
            bf_b,
            bvh_b,
            mg_b,
            mg_refit,
            bf_q,
            bvh_q,
            mg_q
        );
    }
}

fn main() {
    bench_topo_nn();
    bench_tight_inclusion_ccd();
    bench_proximity_index_3way();
}
