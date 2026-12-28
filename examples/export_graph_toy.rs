use std::collections::HashMap;
use std::f64::consts::PI;
use std::fs::{self, File};
use std::io::{BufWriter, Write};
use std::path::PathBuf;
use std::time::Instant;

use arp::BvhProximityIndex;
use asawa::{
    extract_strands, graph_nodes, graph_to_render_mesh, welded_sphere_rings, GraphDynamic,
    GraphDynamicConfig, MgConfig, MgHierarchy, Shell, StageKind, Vec3,
};

const OUT_PATH: &str =
    "/Users/johndelaney/.gemini/antigravity/brain/2c8bbb7c-545e-47d6-bb80-452029fb34f4/scratch/asawa_graph_toy_data.json";

#[inline]
fn fmt4(v: f64) -> String {
    let r = (v * 10000.0).round() / 10000.0;
    if r == 0.0 {
        "0".to_string()
    } else {
        format!("{:.4}", r)
            .trim_end_matches('0')
            .trim_end_matches('.')
            .to_string()
    }
}

#[inline]
fn fmt3(v: f64) -> String {
    let r = (v * 1000.0).round() / 1000.0;
    if r == 0.0 {
        "0".to_string()
    } else {
        format!("{:.3}", r)
            .trim_end_matches('0')
            .trim_end_matches('.')
            .to_string()
    }
}

fn radial_project(shell: &mut Shell, radius: f64) {
    for v in shell.live_vert_ids() {
        let p = shell.positions[v];
        let n = p.norm();
        if n > 1e-12 {
            shell.positions[v] = p * (radius / n);
        }
    }
}

fn write_f64_flat_vec3(w: &mut BufWriter<File>, pts: &[Vec3]) -> std::io::Result<()> {
    w.write_all(b"[")?;
    for (i, p) in pts.iter().enumerate() {
        if i > 0 {
            w.write_all(b",")?;
        }
        write!(w, "{},{},{}", fmt4(p.x()), fmt4(p.y()), fmt4(p.z()))?;
    }
    w.write_all(b"]")
}

fn write_f64_flat_rgb(w: &mut BufWriter<File>, cols: &[[f64; 3]]) -> std::io::Result<()> {
    w.write_all(b"[")?;
    for (i, c) in cols.iter().enumerate() {
        if i > 0 {
            w.write_all(b",")?;
        }
        write!(w, "{},{},{}", fmt3(c[0]), fmt3(c[1]), fmt3(c[2]))?;
    }
    w.write_all(b"]")
}

fn main() -> std::io::Result<()> {
    let r_min = 0.65_f64;
    let r_max = 2.15_f64;
    let initial_segs = 8usize;
    let mut shell = welded_sphere_rings(r_min, initial_segs);
    assert!(shell.check_invariants(false).ok);

    // 4 signature strand colors (+X coral, -X teal, +Y amber, -Y violet) + white weld nodes.
    let strand_palette: [[f64; 3]; 4] = [
        [0.984, 0.443, 0.522], // coral
        [0.176, 0.831, 0.749], // teal
        [0.984, 0.749, 0.141], // amber
        [0.655, 0.545, 0.980], // violet
    ];
    let node_color = [0.973, 0.980, 0.988];

    // Seed initial transported vertex colors by strand + node vertices.
    let mut vcolors = vec![[0.8, 0.8, 0.8]; shell.vert_count()];
    for (s_idx, strand) in extract_strands(&shell).iter().enumerate() {
        let col = strand_palette[s_idx % strand_palette.len()];
        for &v in &strand.verts {
            vcolors[v] = col;
        }
    }
    for &nv in &graph_nodes(&shell) {
        vcolors[nv] = node_color;
    }

    let cfg = GraphDynamicConfig {
        cs: 0.145,
        cc: 0.46,
        split_factor: 1.42,
        smooth_subdivision: true,
        preserve_nodes: true,
        enable_isotopy_guard: true,
        max_split_iters: 4,
        max_collapse_iters: 4,
        ..GraphDynamicConfig::default()
    };
    let mut dyn_graph =
        GraphDynamic::with_index(cfg.clone(), Box::new(BvhProximityIndex::<2>::default()));

    // Normalize initial edge density at R_min cleanly.
    let init_xfer = dyn_graph.step_with_transfer(&mut shell);
    vcolors = init_xfer.apply_array(&vcolors);

    let out_path = PathBuf::from(OUT_PATH);
    if let Some(parent) = out_path.parent() {
        fs::create_dir_all(parent).expect("create output parent dir");
    }
    let file = File::create(&out_path).expect("create JSON output");
    let mut w = BufWriter::new(file);

    let num_frames = 81usize;
    writeln!(w, "{{")?;
    writeln!(
        w,
        "  \"meta\": {{\"title\":\"1.5D Welded Rings on Breathing Sphere\",\"cs\":{},\"cc\":{},\"split_factor\":{},\"r_min\":{},\"r_max\":{},\"num_frames\":{}}},",
        fmt4(cfg.cs),
        fmt4(cfg.cc),
        fmt4(cfg.split_factor),
        fmt4(r_min),
        fmt4(r_max),
        num_frames
    )?;
    writeln!(w, "  \"frames\": [")?;

    let mut total_splits = 0usize;
    let mut total_collapses = 0usize;

    for frame in 0..num_frames {
        let phase = (frame as f64) / ((num_frames - 1) as f64);
        // Smooth cosine grow-and-shrink cycle from r_min -> r_max -> r_min.
        let blend = 0.5 * (1.0 - (2.0 * PI * phase).cos());
        let radius = r_min + (r_max - r_min) * blend;

        let t0 = Instant::now();
        radial_project(&mut shell, radius);
        let xfer = dyn_graph.step_with_transfer(&mut shell);
        vcolors = xfer.apply_array(&vcolors);
        let sim_ms = t0.elapsed().as_secs_f64() * 1000.0;

        let inv = shell.check_invariants(false);
        assert!(inv.ok, "frame {frame} invariant failure: {:?}", inv);

        let nodes = graph_nodes(&shell);
        let strands = extract_strands(&shell);
        assert_eq!(nodes.len(), 2, "frame {frame} must preserve 2 weld nodes");
        assert_eq!(strands.len(), 4, "frame {frame} must preserve 4 ring arcs");

        let mut splits = 0usize;
        let mut collapses = 0usize;
        let mut packs = 0usize;
        for st in &xfer.stages {
            match st.kind {
                StageKind::Subdivide => splits += st.op_count,
                StageKind::Collapse => collapses += st.op_count,
                StageKind::Pack => packs += st.op_count,
                _ => {}
            }
        }
        total_splits += splits;
        total_collapses += collapses;

        let (min_e, avg_e, max_e) = shell.edge_length_stats().unwrap_or((0.0, 0.0, 0.0));

        // 1.5D skeleton data (compacted to live vertex list 0..nv_live).
        let live_verts = shell.live_vert_ids();
        let mut v_to_compact = HashMap::with_capacity(live_verts.len());
        let mut skel_pts = Vec::with_capacity(live_verts.len());
        let mut skel_cols = Vec::with_capacity(live_verts.len());
        for (idx, &v) in live_verts.iter().enumerate() {
            v_to_compact.insert(v, idx);
            skel_pts.push(shell.positions[v]);
            skel_cols.push(vcolors[v]);
        }
        let skel_nodes: Vec<usize> = nodes.iter().map(|v| v_to_compact[v]).collect();
        let mut skel_edges: Vec<[usize; 2]> = Vec::with_capacity(shell.live_edge_count());
        let mut skel_edge_strand: Vec<usize> = vec![0; shell.live_edge_count()];
        let mut edge_lookup: HashMap<usize, usize> = HashMap::new();
        for c in shell.live_edge_corners() {
            let u = shell.vert(c) as usize;
            let v = shell.vert(Shell::other(c)) as usize;
            edge_lookup.insert(c / 2, skel_edges.len());
            skel_edges.push([v_to_compact[&u], v_to_compact[&v]]);
        }
        // Order strand color deterministically by strand dominant direction (+X, -X, +Y, -Y)
        // so colors stay consistent across topological pack/split/collapse frames.
        let mut strand_slot: Vec<usize> = Vec::with_capacity(strands.len());
        for st in &strands {
            let mid_v = st.verts[st.verts.len() / 2];
            let p = shell.positions[mid_v];
            let slot = if p.x().abs() >= p.y().abs() {
                if p.x() >= 0.0 { 0 } else { 1 }
            } else if p.y() >= 0.0 {
                2
            } else {
                3
            };
            strand_slot.push(slot);
            for &hc in &st.half_edges {
                if let Some(&eidx) = edge_lookup.get(&(hc / 2)) {
                    skel_edge_strand[eidx] = slot;
                }
            }
        }

        // 3D shaded tube + hub render mesh.
        let render = graph_to_render_mesh(&shell, 0.036, 0.088, 10);
        let mesh_cols: Vec<[f64; 3]> = render
            .vert_strand_id
            .iter()
            .map(|&sid| {
                if sid == u32::MAX {
                    node_color
                } else {
                    strand_palette[strand_slot[sid as usize] % strand_palette.len()]
                }
            })
            .collect();

        // Multigrid sphere pyramid directly on the 1.5D graph Shell.
        let mg = MgHierarchy::from_shell(&shell, MgConfig::default());

        let comma = if frame + 1 == num_frames { "" } else { "," };
        write!(w, "    {{")?;
        write!(
            w,
            "\"step\":{frame},\"radius\":{},\"nv\":{},\"ne\":{},\"nnodes\":{},\"nstrands\":{},\"min_e\":{},\"avg_e\":{},\"max_e\":{},\"splits\":{splits},\"collapses\":{collapses},\"packs\":{packs},\"sim_ms\":{},\"xfer_nnz\":{},",
            fmt4(radius),
            live_verts.len(),
            skel_edges.len(),
            nodes.len(),
            strands.len(),
            fmt4(min_e),
            fmt4(avg_e),
            fmt4(max_e),
            fmt4(sim_ms),
            xfer.composed.nnz()
        )?;

        write!(w, "\"skel_verts\":")?;
        write_f64_flat_vec3(&mut w, &skel_pts)?;
        write!(w, ",\"skel_vcol\":")?;
        write_f64_flat_rgb(&mut w, &skel_cols)?;
        write!(w, ",\"skel_edges\":[")?;
        for (i, [a, b]) in skel_edges.iter().enumerate() {
            if i > 0 {
                w.write_all(b",")?;
            }
            write!(w, "{a},{b}")?;
        }
        write!(w, "],\"skel_edge_strand\":[")?;
        for (i, &s) in skel_edge_strand.iter().enumerate() {
            if i > 0 {
                w.write_all(b",")?;
            }
            write!(w, "{s}")?;
        }
        write!(w, "],\"skel_nodes\":[")?;
        for (i, &n) in skel_nodes.iter().enumerate() {
            if i > 0 {
                w.write_all(b",")?;
            }
            write!(w, "{n}")?;
        }

        write!(w, "],\"mesh_pos\":")?;
        write_f64_flat_vec3(&mut w, &render.positions)?;
        write!(w, ",\"mesh_norm\":")?;
        write_f64_flat_vec3(&mut w, &render.normals)?;
        write!(w, ",\"mesh_col\":")?;
        write_f64_flat_rgb(&mut w, &mesh_cols)?;
        write!(w, ",\"mesh_tris\":[")?;
        for (i, [a, b, c]) in render.triangles.iter().enumerate() {
            if i > 0 {
                w.write_all(b",")?;
            }
            write!(w, "{a},{b},{c}")?;
        }

        // Export MG coarse sphere levels (L1..).
        write!(w, "],\"mg_levels\":[")?;
        let mut first_lvl = true;
        for lvl_idx in 1..mg.level_count() {
            let lvl = &mg.levels[lvl_idx];
            if lvl.positions.len() < 2 {
                continue;
            }
            if !first_lvl {
                w.write_all(b",")?;
            }
            first_lvl = false;
            w.write_all(b"[")?;
            let mut first_s = true;
            for v in 0..lvl.positions.len() {
                if !lvl.live[v] {
                    continue;
                }
                if !first_s {
                    w.write_all(b",")?;
                }
                first_s = false;
                let p = lvl.positions[v];
                let r = lvl.radius[v].max(0.03);
                write!(w, "{},{},{},{}", fmt3(p.x()), fmt3(p.y()), fmt3(p.z()), fmt3(r))?;
            }
            w.write_all(b"]")?;
        }
        writeln!(w, "]}}{comma}")?;
    }

    writeln!(w, "  ]")?;
    writeln!(w, "}}")?;
    w.flush()?;

    println!(
        "Exported {num_frames} welded-ring keyframes to {} (total_splits={total_splits}, total_collapses={total_collapses})",
        out_path.display()
    );
    Ok(())
}
