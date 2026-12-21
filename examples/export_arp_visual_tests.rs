use std::fs;
use std::path::Path;
use std::time::Instant;

use arp::BvhProximityIndex;
use asawa::qc::census;
use asawa::{
    count_self_intersections, CollapseTopology, Dynamic, DynamicConfig, MgConfig, MgHierarchy,
    Shell, SplitOrder, Vec3,
};

#[derive(Default)]
struct CcdFrameData {
    ee_hits: usize,
    vf_hits: usize,
    spatial_pruned: usize,
    topo_pruned: usize,
    topo_certified: usize,
    fine_bfs_used: usize,
    ccd_lines: Vec<f64>,
    ccd_pts: Vec<f64>,
}

struct Keyframe {
    step: usize,
    v: usize,
    e: usize,
    f: usize,
    chi: i64,
    comps: usize,
    min_e: f64,
    avg_e: f64,
    max_e: f64,
    worst_q: f64,
    isect: usize,
    vol: f64,
    inv_ok: bool,
    t_nnz: usize,
    t_max_deg: usize,
    t_stages: usize,
    t_err: f64,
    mg_lvls: usize,
    mg_levels: Vec<Vec<f64>>,
    ccd: CcdFrameData,
    verts: Vec<f64>,
    colors: Vec<f64>,
    tris: Vec<usize>,
}

struct Series {
    steps: Vec<usize>,
    faces: Vec<usize>,
    max_e: Vec<f64>,
    worst_q: Vec<f64>,
}

struct Scenario {
    id: &'static str,
    title: &'static str,
    subtitle: &'static str,
    topology: &'static str,
    label: &'static str,
    cs: f64,
    cc: f64,
    cm: f64,
    sim_ms: f64,
    bf_ms: Option<f64>,
    cam_center: [f64; 3],
    cam_radius: f64,
    keyframes: Vec<Keyframe>,
    series: Series,
}

fn make_arp_dynamic(shell: Shell, cfg: DynamicConfig) -> Dynamic {
    Dynamic::with_indices(
        shell,
        cfg,
        Box::new(BvhProximityIndex::<2>::default()),
        Box::new(BvhProximityIndex::<3>::default()),
    )
}

fn round3(x: f64) -> f64 {
    (x * 1000.0).round() / 1000.0
}

fn round4(x: f64) -> f64 {
    (x * 10000.0).round() / 10000.0
}

fn round5(x: f64) -> f64 {
    (x * 100000.0).round() / 100000.0
}

fn fmt2(x: f64) -> String {
    let r = (x * 100.0).round() / 100.0;
    format!("{r:.2}")
}

fn fmt3(x: f64) -> String {
    let r = round3(x);
    if r == 0.0 {
        "0".to_string()
    } else {
        format!("{r}")
    }
}

fn fmt4(x: f64) -> String {
    let r = round4(x);
    if r == 0.0 {
        "0".to_string()
    } else {
        format!("{r}")
    }
}

fn fmt5(x: f64) -> String {
    let r = round5(x);
    if r == 0.0 {
        "0".to_string()
    } else {
        format!("{r}")
    }
}

fn init_scenario_colors(id: &str, shell: &Shell) -> Vec<[f64; 3]> {
    shell
        .positions
        .iter()
        .map(|p| match id {
            "kissing_spheres" => {
                if p.x() < 0.0 {
                    [0.96, 0.32, 0.36]
                } else {
                    [0.22, 0.68, 0.98]
                }
            }
            "growing_box_greedy" | "growing_box_terminal" => [
                0.18 + 0.78 * (p.x() + 0.5).clamp(0.0, 1.0),
                0.18 + 0.78 * (p.y() + 0.5).clamp(0.0, 1.0),
                0.18 + 0.78 * (p.z() + 0.5).clamp(0.0, 1.0),
            ],
            "dissipating_sheet" | "pinched_sheet" => {
                if p.z() > 0.0 {
                    [0.18, 0.84, 0.76]
                } else {
                    [0.96, 0.55, 0.20]
                }
            }
            "enright_twist" => {
                if p.y() > 0.35 {
                    [0.16, 0.82, 0.56]
                } else {
                    [0.65, 0.42, 0.96]
                }
            }
            _ => [0.22, 0.74, 0.97],
        })
        .collect()
}

fn mg_config_for_vis() -> MgConfig {
    MgConfig {
        max_levels: 8,
        min_coarse_verts: 8,
        matching_rounds_per_level: 2,
    }
}

fn compute_step_ccd(pre_shell: &Shell, disp: &[Vec3], r_excl: usize, tol: f64) -> CcdFrameData {
    if pre_shell.live_face_count() == 0 {
        return CcdFrameData::default();
    }
    let mg = MgHierarchy::from_shell(pre_shell, mg_config_for_vis());
    let (e_flat, _) = pre_shell.edge_vert_ids_and_map();
    let (f_flat, _) = pre_shell.face_vert_ids_and_map();
    let edges: Vec<[usize; 2]> = e_flat.as_chunks::<2>().0.to_vec();
    let faces: Vec<[usize; 3]> = f_flat.as_chunks::<3>().0.to_vec();

    let (mut ee, st_ee) = mg.self_ccd_edge_edge(&edges, disp, r_excl, tol);
    let (mut vf, st_vf) = mg.self_ccd_vertex_face(&faces, disp, r_excl, tol);
    ee.sort_unstable_by(|a, b| a.toi.total_cmp(&b.toi));
    vf.sort_unstable_by(|a, b| a.toi.total_cmp(&b.toi));

    let mut ccd_lines = Vec::new();
    for h in ee.iter().take(80) {
        for ei in [h.edge_a, h.edge_b] {
            let [u, v] = edges[ei];
            let p0 = pre_shell.positions[u] + disp[u] * h.toi;
            let p1 = pre_shell.positions[v] + disp[v] * h.toi;
            ccd_lines.extend([
                round4(p0.x()),
                round4(p0.y()),
                round4(p0.z()),
                round4(p1.x()),
                round4(p1.y()),
                round4(p1.z()),
            ]);
        }
    }

    let mut ccd_pts = Vec::new();
    for h in vf.iter().take(160) {
        let p = pre_shell.positions[h.vert] + disp[h.vert] * h.toi;
        ccd_pts.extend([round4(p.x()), round4(p.y()), round4(p.z())]);
    }

    CcdFrameData {
        ee_hits: ee.len(),
        vf_hits: vf.len(),
        spatial_pruned: st_ee.spatial_pruned + st_vf.spatial_pruned,
        topo_pruned: st_ee.topo_pruned + st_vf.topo_pruned,
        topo_certified: st_ee.topo_certified + st_vf.topo_certified,
        fine_bfs_used: st_ee.fine_bfs_used + st_vf.fine_bfs_used,
        ccd_lines,
        ccd_pts,
    }
}

fn capture_keyframe(
    step: usize,
    shell: &Shell,
    cfg: &DynamicConfig,
    colors_in: &[[f64; 3]],
    ft_stats: Option<(usize, usize, usize, f64)>,
    ccd: Option<CcdFrameData>,
) -> Keyframe {
    let inv_ok = shell.check_invariants(true).ok;
    let v = shell.live_vert_count();
    let e = shell.live_edge_count();
    let f = shell.live_face_count();
    let chi = shell.euler_char();
    let comps = shell.num_components();
    let (min_e, avg_e, max_e) = shell.edge_length_stats().unwrap_or((0.0, 0.0, 0.0));
    let worst_q = if f > 0 {
        census(shell, &cfg.qc).worst_q
    } else {
        1.0
    };
    let isect = if f > 0 {
        count_self_intersections(shell)
    } else {
        0
    };
    let vol = shell.signed_volume();

    let mut packed = shell.clone();
    let pack_map = packed.pack();
    let mut verts = Vec::with_capacity(packed.vert_count() * 3);
    for p in &packed.positions {
        verts.push(round4(p.x()));
        verts.push(round4(p.y()));
        verts.push(round4(p.z()));
    }
    let mut colors = Vec::with_capacity(packed.vert_count() * 3);
    for &ov in &pack_map.vert_new_to_old {
        let c = colors_in[ov];
        colors.push(round3(c[0]));
        colors.push(round3(c[1]));
        colors.push(round3(c[2]));
    }
    let (tris, _) = packed.face_vert_ids_and_map();
    let (t_nnz, t_max_deg, t_stages, t_err) =
        ft_stats.unwrap_or((v, usize::from(v > 0), 0, 0.0));

    let (mg_lvls, mg_levels) = if f > 0 {
        let mg = MgHierarchy::from_shell(&packed, mg_config_for_vis());
        let mut lvls = Vec::with_capacity(mg.level_count().saturating_sub(1));
        for l in 1..mg.level_count() {
            let lvl = &mg.levels[l];
            let mut flat = Vec::with_capacity(lvl.positions.len() * 4);
            for (c, &p) in lvl.positions.iter().enumerate() {
                if lvl.live[c] {
                    flat.push(round3(p.x()));
                    flat.push(round3(p.y()));
                    flat.push(round3(p.z()));
                    flat.push(round3(lvl.radius[c]));
                }
            }
            lvls.push(flat);
        }
        (mg.level_count(), lvls)
    } else {
        (0, Vec::new())
    };

    Keyframe {
        step,
        v,
        e,
        f,
        chi,
        comps,
        min_e,
        avg_e,
        max_e,
        worst_q,
        isect,
        vol,
        inv_ok,
        t_nnz,
        t_max_deg,
        t_stages,
        t_err,
        mg_lvls,
        mg_levels,
        ccd: ccd.unwrap_or_default(),
        verts,
        colors,
        tris,
    }
}

fn capture_series_point(step: usize, shell: &Shell, cfg: &DynamicConfig, series: &mut Series) {
    let f = shell.live_face_count();
    let (_, _, max_e) = shell.edge_length_stats().unwrap_or((0.0, 0.0, 0.0));
    let worst_q = if f > 0 {
        census(shell, &cfg.qc).worst_q
    } else {
        1.0
    };
    series.steps.push(step);
    series.faces.push(f);
    series.max_e.push(max_e);
    series.worst_q.push(worst_q);
}

fn new_series(cap: usize) -> Series {
    Series {
        steps: Vec::with_capacity(cap),
        faces: Vec::with_capacity(cap),
        max_e: Vec::with_capacity(cap),
        worst_q: Vec::with_capacity(cap),
    }
}

fn advect_rk4_autonomous(shell: &mut Shell, dt: f64, substeps: usize, f: impl Fn(Vec3) -> Vec3) {
    let h = dt / (substeps as f64);
    for v in shell.live_vert_ids() {
        let mut p = shell.positions[v];
        for _ in 0..substeps {
            let k1 = f(p);
            let k2 = f(p + 0.5 * h * k1);
            let k3 = f(p + 0.5 * h * k2);
            let k4 = f(p + h * k3);
            p += (h / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4);
        }
        shell.positions[v] = p;
    }
}

fn advect_rk4_timed(
    shell: &mut Shell,
    t0: f64,
    dt: f64,
    substeps: usize,
    f: impl Fn(Vec3, f64) -> Vec3,
) {
    let h = dt / (substeps as f64);
    for v in shell.live_vert_ids() {
        let mut p = shell.positions[v];
        for s in 0..substeps {
            let t = t0 + (s as f64) * h;
            let k1 = f(p, t);
            let k2 = f(p + 0.5 * h * k1, t + 0.5 * h);
            let k3 = f(p + 0.5 * h * k2, t + 0.5 * h);
            let k4 = f(p + h * k3, t + h);
            p += (h / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4);
        }
        shell.positions[v] = p;
    }
}

fn run_growing_box(
    id: &'static str,
    title: &'static str,
    subtitle: &'static str,
    label: &'static str,
    order: SplitOrder,
) -> Scenario {
    let mut cfg = DynamicConfig {
        cc: 0.22,
        cs: 0.58,
        cm: 0.05,
        topology: CollapseTopology::Fixed,
        split_order: order,
        enable_merge: false,
        enable_break_cycles: true,
        enable_flip: false,
        ..Default::default()
    };
    cfg.qc.enabled = true;
    cfg.qc.val_lo = 3;
    cfg.qc.val_hi = 10;

    let mut dyn_mesh = make_arp_dynamic(Shell::cube(1.0), cfg.clone());
    let mut colors = init_scenario_colors(id, &dyn_mesh.shell);
    let steps = 35usize;
    let growth = 1.045_f64;

    let mut keyframes = Vec::with_capacity(steps + 1);
    let mut series = new_series(steps + 1);

    capture_series_point(0, &dyn_mesh.shell, &cfg, &mut series);
    keyframes.push(capture_keyframe(0, &dyn_mesh.shell, &cfg, &colors, None, None));

    let mut sim_ms = 0.0_f64;
    for step in 1..=steps {
        let pos_pre_advect = dyn_mesh.shell.positions.clone();
        let mut pre_shell = dyn_mesh.shell.clone();

        let t0 = Instant::now();
        for v in dyn_mesh.shell.live_vert_ids() {
            dyn_mesh.shell.positions[v] *= growth;
        }
        sim_ms += t0.elapsed().as_secs_f64() * 1000.0;

        let disp: Vec<Vec3> = dyn_mesh
            .shell
            .positions
            .iter()
            .zip(&pos_pre_advect)
            .map(|(&a, &b)| a - b)
            .collect();
        pre_shell.positions = pos_pre_advect;
        let ccd = compute_step_ccd(&pre_shell, &disp, 3, cfg.cm * 0.75);

        let t1 = Instant::now();
        let pos_before = dyn_mesh.shell.positions.clone();
        let (_, ft) = dyn_mesh.step_with_transfer();
        colors = ft.apply_array(&colors);
        sim_ms += t1.elapsed().as_secs_f64() * 1000.0;

        let t_err = ft
            .apply_vec3(&pos_before)
            .iter()
            .zip(&dyn_mesh.shell.positions)
            .map(|(&a, &b)| (a - b).norm())
            .fold(0.0_f64, f64::max);
        assert!(t_err < 1e-12, "{id} step {step} transfer err={t_err}");

        capture_series_point(step, &dyn_mesh.shell, &cfg, &mut series);
        keyframes.push(capture_keyframe(
            step,
            &dyn_mesh.shell,
            &cfg,
            &colors,
            Some((
                ft.composed.nnz(),
                ft.composed.max_row_nnz(),
                ft.stages.len(),
                t_err,
            )),
            Some(ccd),
        ));
    }

    Scenario {
        id,
        title,
        subtitle,
        topology: "Fixed (No Flip)",
        label,
        cs: cfg.cs,
        cc: cfg.cc,
        cm: cfg.cm,
        sim_ms,
        bf_ms: None,
        cam_center: [0.0, 0.0, 0.0],
        cam_radius: 2.45,
        keyframes,
        series,
    }
}

fn run_dissipating_sheet() -> Scenario {
    let mut cfg = DynamicConfig {
        cc: 0.16,
        cs: 0.65,
        cm: 0.10,
        topology: CollapseTopology::Dynamic,
        split_order: SplitOrder::LongestFirstGreedy,
        enable_merge: false,
        enable_break_cycles: true,
        enable_flip: true,
        ..Default::default()
    };
    cfg.qc.enabled = true;
    cfg.qc.val_lo = 3;
    cfg.qc.val_hi = 10;

    let mut dyn_mesh = make_arp_dynamic(Shell::two_sided_sheet(2.0, 2.0, 0.24, 6, 6), cfg.clone());
    let mut colors = init_scenario_colors("dissipating_sheet", &dyn_mesh.shell);
    let mut keyframes = Vec::with_capacity(32);
    let mut series = new_series(32);

    capture_series_point(0, &dyn_mesh.shell, &cfg, &mut series);
    keyframes.push(capture_keyframe(0, &dyn_mesh.shell, &cfg, &colors, None, None));

    let mut sim_ms = 0.0_f64;
    for step in 1..=40 {
        let pos_pre_advect = dyn_mesh.shell.positions.clone();
        let mut pre_shell = dyn_mesh.shell.clone();

        let t0 = Instant::now();
        let (lo, hi) = dyn_mesh.shell.bounds().unwrap();
        let ext = hi - lo;
        let min_axis = if ext.0[0] <= ext.0[1] && ext.0[0] <= ext.0[2] {
            0
        } else if ext.0[1] <= ext.0[2] {
            1
        } else {
            2
        };
        let mid = 0.5 * (lo.0[min_axis] + hi.0[min_axis]);
        for v in dyn_mesh.shell.live_vert_ids() {
            let mut p = dyn_mesh.shell.positions[v];
            p.0[min_axis] = mid + (p.0[min_axis] - mid) * 0.84;
            dyn_mesh.shell.positions[v] = p;
        }
        sim_ms += t0.elapsed().as_secs_f64() * 1000.0;

        let disp: Vec<Vec3> = dyn_mesh
            .shell
            .positions
            .iter()
            .zip(&pos_pre_advect)
            .map(|(&a, &b)| a - b)
            .collect();
        pre_shell.positions = pos_pre_advect;
        let ccd = compute_step_ccd(&pre_shell, &disp, 3, cfg.cm * 0.75);

        let t1 = Instant::now();
        let pos_before = dyn_mesh.shell.positions.clone();
        let (_, ft) = dyn_mesh.step_with_transfer();
        colors = ft.apply_array(&colors);
        sim_ms += t1.elapsed().as_secs_f64() * 1000.0;

        let t_err = ft
            .apply_vec3(&pos_before)
            .iter()
            .zip(&dyn_mesh.shell.positions)
            .map(|(&a, &b)| (a - b).norm())
            .fold(0.0_f64, f64::max);
        assert!(t_err < 1e-12, "dissipating_sheet step {step} transfer err={t_err}");

        capture_series_point(step, &dyn_mesh.shell, &cfg, &mut series);
        keyframes.push(capture_keyframe(
            step,
            &dyn_mesh.shell,
            &cfg,
            &colors,
            Some((
                ft.composed.nnz(),
                ft.composed.max_row_nnz(),
                ft.stages.len(),
                t_err,
            )),
            Some(ccd),
        ));
        if dyn_mesh.shell.live_face_count() == 0 {
            break;
        }
    }

    Scenario {
        id: "dissipating_sheet",
        title: "Dissipating Two-Sided Sheet",
        subtitle: "2x2x0.24 slab (192 faces) thinning along min bbox axis (0.84x/step) without leaving sides",
        topology: "Dynamic (Fold Unzip + Prune)",
        label: "Rust (asawa + arp BVH)",
        cs: cfg.cs,
        cc: cfg.cc,
        cm: cfg.cm,
        sim_ms,
        bf_ms: None,
        cam_center: [0.0, 0.0, 0.0],
        cam_radius: 1.15,
        keyframes,
        series,
    }
}

fn run_pinched_sheet_config(use_arp: bool, collect_frames: bool) -> Scenario {
    let mut cfg = DynamicConfig {
        cc: 0.09,
        cs: 0.36,
        cm: 0.085,
        topology: CollapseTopology::Dynamic,
        split_order: SplitOrder::LongestFirstGreedy,
        enable_merge: true,
        enable_internal_merge: true,
        enable_break_cycles: true,
        enable_flip: true,
        min_merge_hops: 7,
        ..Default::default()
    };
    cfg.qc.enabled = true;
    cfg.qc.val_lo = 3;
    cfg.qc.val_hi = 10;

    let sheet = Shell::two_sided_sheet(2.0, 2.0, 0.24, 8, 8);
    let mut dyn_mesh = if use_arp {
        make_arp_dynamic(sheet, cfg.clone())
    } else {
        Dynamic::new(sheet, cfg.clone())
    };
    let mut colors = init_scenario_colors("pinched_sheet", &dyn_mesh.shell);
    let mut keyframes = Vec::with_capacity(48);
    let mut series = new_series(48);

    if collect_frames {
        capture_series_point(0, &dyn_mesh.shell, &cfg, &mut series);
        keyframes.push(capture_keyframe(0, &dyn_mesh.shell, &cfg, &colors, None, None));
    }

    let mut sim_ms = 0.0_f64;
    for step in 1..=50 {
        let pos_pre_advect = collect_frames.then(|| dyn_mesh.shell.positions.clone());
        let pre_shell_opt = collect_frames.then(|| dyn_mesh.shell.clone());

        let t0 = Instant::now();
        for _sub in 0..2 {
            let updates: Vec<(usize, Vec3)> = dyn_mesh
                .shell
                .live_vert_ids()
                .into_iter()
                .map(|v| (v, dyn_mesh.shell.vert_normal(v)))
                .collect();
            for (v, n) in updates {
                let p = dyn_mesh.shell.positions[v];
                let r2 = p.x() * p.x() + p.y() * p.y();
                let w = 0.22 + 1.78 * (-r2 / (0.55 * 0.55)).exp();
                dyn_mesh.shell.positions[v] = p - (0.008 * w) * n;
            }
        }
        sim_ms += t0.elapsed().as_secs_f64() * 1000.0;

        let ccd_opt = if collect_frames {
            let pa = pos_pre_advect.unwrap();
            let mut ps = pre_shell_opt.unwrap();
            let disp: Vec<Vec3> = dyn_mesh
                .shell
                .positions
                .iter()
                .zip(&pa)
                .map(|(&a, &b)| a - b)
                .collect();
            ps.positions = pa;
            Some(compute_step_ccd(&ps, &disp, 3, cfg.cm * 0.75))
        } else {
            None
        };

        let t1 = Instant::now();
        let pos_before = collect_frames.then(|| dyn_mesh.shell.positions.clone());
        let (_, ft) = dyn_mesh.step_with_transfer();
        colors = ft.apply_array(&colors);
        sim_ms += t1.elapsed().as_secs_f64() * 1000.0;

        if collect_frames {
            let pb = pos_before.unwrap();
            let t_err = ft
                .apply_vec3(&pb)
                .iter()
                .zip(&dyn_mesh.shell.positions)
                .map(|(&a, &b)| (a - b).norm())
                .fold(0.0_f64, f64::max);
            assert!(t_err < 1e-12, "pinched_sheet step {step} transfer err={t_err}");

            capture_series_point(step, &dyn_mesh.shell, &cfg, &mut series);
            keyframes.push(capture_keyframe(
                step,
                &dyn_mesh.shell,
                &cfg,
                &colors,
                Some((
                    ft.composed.nnz(),
                    ft.composed.max_row_nnz(),
                    ft.stages.len(),
                    t_err,
                )),
                ccd_opt,
            ));
        }
        if dyn_mesh.shell.live_face_count() == 0 {
            break;
        }
    }

    Scenario {
        id: "pinched_sheet",
        title: "Pinched Sheet (Center Kiss)",
        subtitle: "2x2x0.24 slab pinched inward at center until internal kiss (chi=2->0), then ablating radially outward",
        topology: "Dynamic (Internal Pinch + Ablation)",
        label: "Rust (asawa + arp BVH)",
        cs: cfg.cs,
        cc: cfg.cc,
        cm: cfg.cm,
        sim_ms,
        bf_ms: None,
        cam_center: [0.0, 0.0, 0.0],
        cam_radius: 1.15,
        keyframes,
        series,
    }
}

fn kissing_field(p: Vec3) -> Vec3 {
    let v0 = 0.65;
    let w = 0.38;
    let u = p.x() / w;
    let th = u.tanh();
    let ch = u.cosh();
    let sech2 = 1.0 / (ch * ch);
    let vx = -v0 * th;
    let rad = 0.5 * (v0 / w) * sech2;
    Vec3::new(vx, rad * p.y(), rad * p.z())
}

fn run_kissing_spheres_config(use_arp: bool, collect_frames: bool) -> Scenario {
    let mut cfg = DynamicConfig {
        cc: 0.08,
        cs: 0.28,
        cm: 0.09,
        topology: CollapseTopology::Dynamic,
        split_order: SplitOrder::LongestFirstGreedy,
        enable_merge: true,
        enable_break_cycles: true,
        enable_flip: true,
        min_merge_hops: 8,
        ..Default::default()
    };
    cfg.qc.enabled = true;
    cfg.qc.val_lo = 3;
    cfg.qc.val_hi = 10;

    let a = Shell::icosphere(Vec3::new(-0.80, 0.0, 0.0), 0.58, 2);
    let b = Shell::icosphere(Vec3::new(0.80, 0.0, 0.0), 0.58, 2);
    let combined = Shell::combine(&a, &b);
    let mut dyn_mesh = if use_arp {
        make_arp_dynamic(combined, cfg.clone())
    } else {
        Dynamic::new(combined, cfg.clone())
    };
    let mut colors = init_scenario_colors("kissing_spheres", &dyn_mesh.shell);

    let steps = 28usize;
    let dt = 0.055;
    let mut keyframes = Vec::with_capacity(steps + 1);
    let mut series = new_series(steps + 1);

    if collect_frames {
        capture_series_point(0, &dyn_mesh.shell, &cfg, &mut series);
        keyframes.push(capture_keyframe(0, &dyn_mesh.shell, &cfg, &colors, None, None));
    }

    let mut sim_ms = 0.0_f64;
    for step in 1..=steps {
        let pos_pre_advect = collect_frames.then(|| dyn_mesh.shell.positions.clone());
        let pre_shell_opt = collect_frames.then(|| dyn_mesh.shell.clone());

        let t0 = Instant::now();
        advect_rk4_autonomous(&mut dyn_mesh.shell, dt, 2, kissing_field);
        sim_ms += t0.elapsed().as_secs_f64() * 1000.0;

        let ccd_opt = if collect_frames {
            let pa = pos_pre_advect.unwrap();
            let mut ps = pre_shell_opt.unwrap();
            let disp: Vec<Vec3> = dyn_mesh
                .shell
                .positions
                .iter()
                .zip(&pa)
                .map(|(&a, &b)| a - b)
                .collect();
            ps.positions = pa;
            Some(compute_step_ccd(&ps, &disp, 3, cfg.cm * 0.75))
        } else {
            None
        };

        let t1 = Instant::now();
        let pos_before = collect_frames.then(|| dyn_mesh.shell.positions.clone());
        let (_, ft) = dyn_mesh.step_with_transfer();
        colors = ft.apply_array(&colors);
        sim_ms += t1.elapsed().as_secs_f64() * 1000.0;

        if collect_frames {
            let pb = pos_before.unwrap();
            let t_err = ft
                .apply_vec3(&pb)
                .iter()
                .zip(&dyn_mesh.shell.positions)
                .map(|(&a, &b)| (a - b).norm())
                .fold(0.0_f64, f64::max);
            assert!(t_err < 1e-12, "kissing_spheres step {step} transfer err={t_err}");

            capture_series_point(step, &dyn_mesh.shell, &cfg, &mut series);
            keyframes.push(capture_keyframe(
                step,
                &dyn_mesh.shell,
                &cfg,
                &colors,
                Some((
                    ft.composed.nnz(),
                    ft.composed.max_row_nnz(),
                    ft.stages.len(),
                    t_err,
                )),
                ccd_opt,
            ));
        }
    }

    Scenario {
        id: "kissing_spheres",
        title: "Two Spheres Kissing",
        subtitle: "Disjoint icospheres (chi=4, comps=2) drawn together by RK4 stagnation flow until fusion (chi=2)",
        topology: "Dynamic (Bridge Merge + Neck Flip)",
        label: "Rust (asawa + arp BVH)",
        cs: cfg.cs,
        cc: cfg.cc,
        cm: cfg.cm,
        sim_ms,
        bf_ms: None,
        cam_center: [0.0, 0.0, 0.0],
        cam_radius: 1.45,
        keyframes,
        series,
    }
}

fn enright_vel(p: Vec3, t: f64, period: f64) -> Vec3 {
    let c = (std::f64::consts::PI * t / period).cos();
    let sx = (std::f64::consts::PI * p.x()).sin();
    let sy = (std::f64::consts::PI * p.y()).sin();
    let sz = (std::f64::consts::PI * p.z()).sin();
    let s2x = (2.0 * std::f64::consts::PI * p.x()).sin();
    let s2y = (2.0 * std::f64::consts::PI * p.y()).sin();
    let s2z = (2.0 * std::f64::consts::PI * p.z()).sin();
    Vec3::new(
        2.0 * sx * sx * s2y * s2z * c,
        -s2x * sy * sy * s2z * c,
        -s2x * s2y * sz * sz * c,
    )
}

fn run_enright_twist() -> Scenario {
    let mut cfg = DynamicConfig {
        cc: 0.013,
        cs: 0.038,
        cm: 0.005,
        topology: CollapseTopology::Fixed,
        split_order: SplitOrder::LongestFirstGreedy,
        enable_merge: false,
        enable_break_cycles: true,
        enable_flip: true,
        ..Default::default()
    };
    cfg.qc.enabled = true;
    cfg.qc.val_lo = 4;
    cfg.qc.val_hi = 9;
    cfg.qc.q_warn = 0.10;

    let center = Vec3::new(0.35, 0.35, 0.35);
    let mut dyn_mesh = make_arp_dynamic(Shell::icosphere(center, 0.15, 2), cfg.clone());
    let mut colors = init_scenario_colors("enright_twist", &dyn_mesh.shell);

    let period = 3.0;
    let steps = 60usize;
    let dt = period / (steps as f64);

    let mut keyframes = Vec::with_capacity(steps + 1);
    let mut series = new_series(steps + 1);

    capture_series_point(0, &dyn_mesh.shell, &cfg, &mut series);
    keyframes.push(capture_keyframe(0, &dyn_mesh.shell, &cfg, &colors, None, None));

    let mut sim_ms = 0.0_f64;
    for step in 1..=steps {
        let pos_pre_advect = dyn_mesh.shell.positions.clone();
        let mut pre_shell = dyn_mesh.shell.clone();

        let t0 = Instant::now();
        let t = ((step - 1) as f64) * dt;
        advect_rk4_timed(&mut dyn_mesh.shell, t, dt, 2, |p, ts| {
            enright_vel(p, ts, period)
        });
        sim_ms += t0.elapsed().as_secs_f64() * 1000.0;

        let disp: Vec<Vec3> = dyn_mesh
            .shell
            .positions
            .iter()
            .zip(&pos_pre_advect)
            .map(|(&a, &b)| a - b)
            .collect();
        pre_shell.positions = pos_pre_advect;
        let ccd = compute_step_ccd(&pre_shell, &disp, 3, cfg.cm * 0.75);

        let t1 = Instant::now();
        let pos_before = dyn_mesh.shell.positions.clone();
        let (_, ft) = dyn_mesh.step_with_transfer();
        colors = ft.apply_array(&colors);
        sim_ms += t1.elapsed().as_secs_f64() * 1000.0;

        let t_err = ft
            .apply_vec3(&pos_before)
            .iter()
            .zip(&dyn_mesh.shell.positions)
            .map(|(&a, &b)| (a - b).norm())
            .fold(0.0_f64, f64::max);
        assert!(t_err < 1e-12, "enright_twist step {step} transfer err={t_err}");

        capture_series_point(step, &dyn_mesh.shell, &cfg, &mut series);
        keyframes.push(capture_keyframe(
            step,
            &dyn_mesh.shell,
            &cfg,
            &colors,
            Some((
                ft.composed.nnz(),
                ft.composed.max_row_nnz(),
                ft.stages.len(),
                t_err,
            )),
            Some(ccd),
        ));
    }

    Scenario {
        id: "enright_twist",
        title: "Enright Sphere Twist",
        subtitle: "Classic 3D vortex twist & unwind (T=3.0, RK4 2-substep, peak ribbon at t=1.5 -> sphere at t=3.0)",
        topology: "Fixed (Adaptive Twist + Unwind)",
        label: "Rust (asawa + arp BVH)",
        cs: cfg.cs,
        cc: cfg.cc,
        cm: cfg.cm,
        sim_ms,
        bf_ms: None,
        cam_center: [0.5, 0.5, 0.5],
        cam_radius: 0.45,
        keyframes,
        series,
    }
}

fn write_json(scenarios: &[Scenario]) -> String {
    let mut s = String::from("{\"scenarios\":[");
    for (si, sc) in scenarios.iter().enumerate() {
        if si > 0 {
            s.push(',');
        }
        let bf_field = match sc.bf_ms {
            Some(v) => format!(",\"bf_ms\":{}", fmt2(v)),
            None => String::new(),
        };
        s.push_str(&format!(
            "{{\"id\":\"{}\",\"title\":\"{}\",\"subtitle\":\"{}\",\"topology\":\"{}\",\"label\":\"{}\",\"cs\":{},\"cc\":{},\"cm\":{},\"sim_ms\":{}{},\"cam_center\":[{},{},{}],\"cam_radius\":{},\"series\":{{",
            sc.id,
            sc.title,
            sc.subtitle,
            sc.topology,
            sc.label,
            fmt3(sc.cs),
            fmt3(sc.cc),
            fmt3(sc.cm),
            fmt2(sc.sim_ms),
            bf_field,
            fmt3(sc.cam_center[0]),
            fmt3(sc.cam_center[1]),
            fmt3(sc.cam_center[2]),
            fmt3(sc.cam_radius),
        ));

        s.push_str("\"steps\":[");
        for (i, v) in sc.series.steps.iter().enumerate() {
            if i > 0 {
                s.push(',');
            }
            s.push_str(&v.to_string());
        }
        s.push_str("],\"faces\":[");
        for (i, v) in sc.series.faces.iter().enumerate() {
            if i > 0 {
                s.push(',');
            }
            s.push_str(&v.to_string());
        }
        s.push_str("],\"max_e\":[");
        for (i, v) in sc.series.max_e.iter().enumerate() {
            if i > 0 {
                s.push(',');
            }
            s.push_str(&fmt3(*v));
        }
        s.push_str("],\"worst_q\":[");
        for (i, v) in sc.series.worst_q.iter().enumerate() {
            if i > 0 {
                s.push(',');
            }
            s.push_str(&fmt3(*v));
        }
        s.push_str("]},\"keyframes\":[");

        for (ki, kf) in sc.keyframes.iter().enumerate() {
            if ki > 0 {
                s.push(',');
            }
            let t_err_str = if kf.t_err == 0.0 {
                "0".to_string()
            } else {
                format!("{:.3e}", kf.t_err)
            };
            s.push_str(&format!(
                "{{\"step\":{},\"v\":{},\"e\":{},\"f\":{},\"chi\":{},\"comps\":{},\"min_e\":{},\"avg_e\":{},\"max_e\":{},\"worst_q\":{},\"isect\":{},\"vol\":{},\"inv_ok\":{},\"t_nnz\":{},\"t_max_deg\":{},\"t_stages\":{},\"t_err\":{},\"mg_lvls\":{},\"ccd_ee\":{},\"ccd_vf\":{},\"ccd_sp\":{},\"ccd_tp\":{},\"ccd_tc\":{},\"ccd_bfs\":{},\"mg_levels\":[",
                kf.step,
                kf.v,
                kf.e,
                kf.f,
                kf.chi,
                kf.comps,
                fmt4(kf.min_e),
                fmt4(kf.avg_e),
                fmt4(kf.max_e),
                fmt3(kf.worst_q),
                kf.isect,
                fmt5(kf.vol),
                kf.inv_ok,
                kf.t_nnz,
                kf.t_max_deg,
                kf.t_stages,
                t_err_str,
                kf.mg_lvls,
                kf.ccd.ee_hits,
                kf.ccd.vf_hits,
                kf.ccd.spatial_pruned,
                kf.ccd.topo_pruned,
                kf.ccd.topo_certified,
                kf.ccd.fine_bfs_used,
            ));
            for (li, lvl) in kf.mg_levels.iter().enumerate() {
                if li > 0 {
                    s.push(',');
                }
                s.push('[');
                for (i, val) in lvl.iter().enumerate() {
                    if i > 0 {
                        s.push(',');
                    }
                    s.push_str(&fmt3(*val));
                }
                s.push(']');
            }
            s.push_str("],\"ccd_lines\":[");
            for (i, x) in kf.ccd.ccd_lines.iter().enumerate() {
                if i > 0 {
                    s.push(',');
                }
                s.push_str(&fmt4(*x));
            }
            s.push_str("],\"ccd_pts\":[");
            for (i, x) in kf.ccd.ccd_pts.iter().enumerate() {
                if i > 0 {
                    s.push(',');
                }
                s.push_str(&fmt4(*x));
            }
            s.push_str("],\"verts\":[");
            for (i, x) in kf.verts.iter().enumerate() {
                if i > 0 {
                    s.push(',');
                }
                s.push_str(&fmt4(*x));
            }
            s.push_str("],\"colors\":[");
            for (i, c) in kf.colors.iter().enumerate() {
                if i > 0 {
                    s.push(',');
                }
                s.push_str(&fmt3(*c));
            }
            s.push_str("],\"tris\":[");
            for (i, t) in kf.tris.iter().enumerate() {
                if i > 0 {
                    s.push(',');
                }
                s.push_str(&t.to_string());
            }
            s.push_str("]}");
        }
        s.push_str("]}");
    }
    s.push_str("]}");
    s
}

fn main() {
    let mut pinched = run_pinched_sheet_config(true, true);
    let pinched_bf = run_pinched_sheet_config(false, false);
    pinched.bf_ms = Some(pinched_bf.sim_ms);

    let mut kissing = run_kissing_spheres_config(true, true);
    let kissing_bf = run_kissing_spheres_config(false, false);
    kissing.bf_ms = Some(kissing_bf.sim_ms);

    let scenarios = vec![
        run_growing_box(
            "growing_box_greedy",
            "Growing Box (Longest-First)",
            "Unit cube growing 1.045x/step for 35 steps (~4.67x extent) with edge flips OFF — exact box corners",
            "Rust (Longest-First + arp BVH)",
            SplitOrder::LongestFirstGreedy,
        ),
        run_growing_box(
            "growing_box_terminal",
            "Growing Box (Terminal-Edge)",
            "Unit cube growing 1.045x/step for 35 steps (~4.67x extent) with edge flips OFF — Rivara terminal-edge vs C++ longest-first",
            "Rust (Terminal-Edge + arp BVH)",
            SplitOrder::TerminalEdge,
        ),
        run_dissipating_sheet(),
        pinched,
        kissing,
        run_enright_twist(),
    ];

    for sc in &scenarios {
        let bf_note = sc
            .bf_ms
            .map(|bf| format!(" (BruteForce={bf:.2}ms, {:.1}x speedup)", bf / sc.sim_ms))
            .unwrap_or_default();
        println!(
            "=== Rust (arp BVH): {} [frames={}, sim={:.2}ms{}] ===",
            sc.id,
            sc.keyframes.len(),
            sc.sim_ms,
            bf_note
        );
        let any_bad_inv = sc.keyframes.iter().any(|k| !k.inv_ok);
        let max_isect = sc.keyframes.iter().map(|k| k.isect).max().unwrap_or(0);
        let first = sc.keyframes.first().unwrap();
        let last = sc.keyframes.last().unwrap();
        println!(
            "  start step={} F={} chi={} -> end step={} F={} chi={} comps={} all_inv_ok={} max_isect={}",
            first.step,
            first.f,
            first.chi,
            last.step,
            last.f,
            last.chi,
            last.comps,
            !any_bad_inv,
            max_isect
        );
    }

    let out_path = Path::new("/Users/johndelaney/.gemini/antigravity/brain/2c8bbb7c-545e-47d6-bb80-452029fb34f4/scratch/asawa_visual_data.json");
    if let Some(parent) = out_path.parent() {
        fs::create_dir_all(parent).unwrap();
    }
    let json = write_json(&scenarios);
    fs::write(out_path, &json).unwrap();
    println!("Wrote {} bytes to {}", json.len(), out_path.display());
}
