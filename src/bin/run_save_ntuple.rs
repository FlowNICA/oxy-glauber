// src/bin/run_save_ntuple.rs
use oxy_glauber::glauber3d::output_columns;
use oxy_glauber::{Column3D, RunConfig, TGlauberEvent, TGlauberMC};
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;
use rhizoid_io::columnar::Column;
use rhizoid_io::{Compression, FileWriter, TreeOptions, WriteOptions};
use std::env;

/// Compression applied to every basket of the output TTree.
///
/// Same goal as `ZSTD_LEVEL` in `run_save_parquet.rs`: the smallest file that is still
/// fast to read. rhizoid's encoders are pure Rust, and its Zstd encoder writes at real
/// levels (`2L` of the ROOT level), so Zstd could now be tuned for ratio the way it is
/// for Parquet. Sizes measured on a 200k-event Pb+Pb run under oxiroot, before the
/// switch to rhizoid (all 32 branches, one basket each) - worth re-measuring, since
/// rhizoid cuts baskets by size rather than one per branch:
/// - None: 25.64 MB
/// - LZ4: 18.69 MB
/// - Zstd: 16.92 MB, full read-back 0.05 s
/// - Zlib level 9: 14.55 MB, full read-back 0.06 s
/// - LZMA level 9: 10.44 MB, full read-back 0.42 s - the winner, kept below.
///
/// LZMA's extra write time (~5 s) is negligible next to event generation, and reading
/// is still well under a second, so the smaller file is the better trade.
const COMPRESSION: Compression = Compression::lzma::<9>();

fn print_usage() {
    println!("Usage: run_save_ntuple [options]");
    println!("Options:");
    println!("  --nevents N       Number of events to generate (default: 10000)");
    println!("  --sysA NAME       Name of nucleus A (default: Pbpnrw)");
    println!("  --sysB NAME       Name of nucleus B (default: Pbpnrw)");
    println!("  --signn VAL       Nucleon-nucleon cross section in mb (default: 68.0)");
    println!("  --sqrtsnn VAL     Collision energy sqrt(s_NN) in GeV, instead of --signn");
    println!("                    (the cross sections are then computed from it)");
    println!("  --sigwidth VAL    Standard deviation of NN cross section (default: -1)");
    println!("  --mind VAL        Minimum distance between nucleons in fm (default: 0.4)");
    println!("  --omega VAL       Omega parameter for NN profile (default: 0.0)");
    println!(
        "  --noded VAL       Node distance for lattice placement (≤0 for continuous) (default: -1)"
    );
    println!("  --seed VAL        Random seed (default: 42)");
    println!("  --output FILE     Output file name (default: auto-generated)");
    println!("  --config FILE     Run configuration file (RON), e.g. config/run_3d.ron, which");
    println!("                    toggles the 3D Glauber mode (default: none = standard mode)");
    println!("  --help            Print this help message");
    println!();
    println!("Note: use either --signn or --sqrtsnn; a negative --signn is also read as");
    println!("      sqrt(s_NN) in GeV");
}

fn parse_args() -> Result<
    (
        i32,
        String,
        String,
        f64,
        f64,
        f64,
        f64,
        f64,
        u64,
        Option<String>,
        Option<String>,
    ),
    String,
> {
    let args: Vec<String> = env::args().collect();

    let mut nevents = 10000;
    let mut sys_a = "Pbpnrw".to_string();
    let mut sys_b = "Pbpnrw".to_string();
    let mut signn = 68.0;
    let mut signn_given = false;
    let mut sqrtsnn: Option<f64> = None;
    let mut sigwidth = -1.0;
    let mut mind = 0.4;
    // Matches C++ runAndSaveNtuple's default (omega=0.0 means no NN profile - pure
    // hard-sphere ball-diameter cutoff, since TGlauberMC::CalcEvent only builds a
    // profile when fOmega>0).
    let mut omega = 0.0;
    let mut noded = -1.0;
    let mut seed = 42;
    let mut output = None;
    let mut config = None;

    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--nevents" => {
                i += 1;
                if i >= args.len() {
                    return Err("Missing value for --nevents".to_string());
                }
                nevents = args[i]
                    .parse()
                    .map_err(|_| "Invalid value for --nevents".to_string())?;
            }
            "--sysA" => {
                i += 1;
                if i >= args.len() {
                    return Err("Missing value for --sysA".to_string());
                }
                sys_a = args[i].clone();
            }
            "--sysB" => {
                i += 1;
                if i >= args.len() {
                    return Err("Missing value for --sysB".to_string());
                }
                sys_b = args[i].clone();
            }
            "--signn" => {
                i += 1;
                if i >= args.len() {
                    return Err("Missing value for --signn".to_string());
                }
                signn = args[i]
                    .parse()
                    .map_err(|_| "Invalid value for --signn".to_string())?;
                signn_given = true;
            }
            "--sqrtsnn" => {
                i += 1;
                if i >= args.len() {
                    return Err("Missing value for --sqrtsnn".to_string());
                }
                let energy: f64 = args[i]
                    .parse()
                    .map_err(|_| "Invalid value for --sqrtsnn".to_string())?;
                if !(energy > 0.0) {
                    return Err("--sqrtsnn must be a positive energy in GeV".to_string());
                }
                sqrtsnn = Some(energy);
            }
            "--sigwidth" => {
                i += 1;
                if i >= args.len() {
                    return Err("Missing value for --sigwidth".to_string());
                }
                sigwidth = args[i]
                    .parse()
                    .map_err(|_| "Invalid value for --sigwidth".to_string())?;
            }
            "--mind" => {
                i += 1;
                if i >= args.len() {
                    return Err("Missing value for --mind".to_string());
                }
                mind = args[i]
                    .parse()
                    .map_err(|_| "Invalid value for --mind".to_string())?;
            }
            "--omega" => {
                i += 1;
                if i >= args.len() {
                    return Err("Missing value for --omega".to_string());
                }
                omega = args[i]
                    .parse()
                    .map_err(|_| "Invalid value for --omega".to_string())?;
            }
            "--noded" => {
                i += 1;
                if i >= args.len() {
                    return Err("Missing value for --noded".to_string());
                }
                noded = args[i]
                    .parse()
                    .map_err(|_| "Invalid value for --noded".to_string())?;
            }
            "--seed" => {
                i += 1;
                if i >= args.len() {
                    return Err("Missing value for --seed".to_string());
                }
                seed = args[i]
                    .parse()
                    .map_err(|_| "Invalid value for --seed".to_string())?;
            }
            "--output" => {
                i += 1;
                if i >= args.len() {
                    return Err("Missing value for --output".to_string());
                }
                output = Some(args[i].clone());
            }
            "--config" => {
                i += 1;
                if i >= args.len() {
                    return Err("Missing value for --config".to_string());
                }
                config = Some(args[i].clone());
            }
            "--help" => {
                print_usage();
                std::process::exit(0);
            }
            _ => {
                return Err(format!("Unknown argument: {}", args[i]));
            }
        }
        i += 1;
    }

    // --sqrtsnn selects the energy mode, which TGlauberMC takes as a negative xsect
    if let Some(energy) = sqrtsnn {
        if signn_given {
            return Err("--signn and --sqrtsnn are mutually exclusive, use only one".to_string());
        }
        signn = -energy;
    }

    Ok((
        nevents, sys_a, sys_b, signn, sigwidth, mind, omega, noded, seed, output, config,
    ))
}

/// Equivalent of runAndSaveNtuple from C++ code
fn run_and_save_ntuple(
    nevents: i32,
    sys_a: &str,
    sys_b: &str,
    signn: f64,
    sigwidth: f64,
    mind: f64,
    omega: f64,
    noded: f64,
    seed: u64,
    output_file: Option<&str>,
    config: Option<&str>,
) -> Result<Vec<TGlauberEvent>, Box<dyn std::error::Error>> {
    let mut rng = ChaCha8Rng::seed_from_u64(seed);

    let mut glauber = TGlauberMC::new(sys_a, sys_b, signn, sigwidth, 0.0)?;
    glauber.set_seed(seed);
    glauber.set_min_distance(mind);
    glauber.set_node_distance(noded);
    glauber.set_calc_area(false);
    glauber.set_calc_length(false);
    glauber.set_calc_core(false);
    glauber.set_detail(99);

    if (0.0..=11.0).contains(&omega) {
        glauber.set_omega(omega);
    }
    if let Some(path) = config {
        glauber.apply_run_config(&RunConfig::from_file(path)?)?;
    }

    let name = format!("{}.root", glauber.str());
    let filename = output_file.unwrap_or(&name);

    println!("Running Glauber MC for {} + {}", sys_a, sys_b);
    println!("Generating {} events...", nevents);

    let events = glauber.run(nevents, &mut rng, None);

    // --- Prepare data for writing with rhizoid ---
    // Collect each field into a separate Vec<f32>
    let npart: Vec<f32> = events.iter().map(|e| e.npart).collect();
    let ncoll: Vec<f32> = events.iter().map(|e| e.ncoll).collect();
    let nhard: Vec<f32> = events.iter().map(|e| e.nhard).collect();
    let nmpi: Vec<f32> = events.iter().map(|e| e.nmpi).collect();
    let b: Vec<f32> = events.iter().map(|e| e.b).collect();
    let bnn: Vec<f32> = events.iter().map(|e| e.bnn).collect();
    let ncollpp: Vec<f32> = events.iter().map(|e| e.ncollpp).collect();
    let ncollpn: Vec<f32> = events.iter().map(|e| e.ncollpn).collect();
    let ncollnn: Vec<f32> = events.iter().map(|e| e.ncollnn).collect();
    let var_x: Vec<f32> = events.iter().map(|e| e.var_x).collect();
    let var_y: Vec<f32> = events.iter().map(|e| e.var_y).collect();
    let var_xy: Vec<f32> = events.iter().map(|e| e.var_xy).collect();
    let npart_a: Vec<f32> = events.iter().map(|e| e.npart_a).collect();
    let npart_b: Vec<f32> = events.iter().map(|e| e.npart_b).collect();
    let npart0: Vec<f32> = events.iter().map(|e| e.npart0).collect();
    let npart_an: Vec<f32> = events.iter().map(|e| e.npart_an).collect();
    let npart_bn: Vec<f32> = events.iter().map(|e| e.npart_bn).collect();
    let npart0n: Vec<f32> = events.iter().map(|e| e.npart0n).collect();
    let area_w: Vec<f32> = events.iter().map(|e| e.area_w).collect();
    let spec_a: Vec<f32> = events.iter().map(|e| e.spec_a).collect();
    let spec_b: Vec<f32> = events.iter().map(|e| e.spec_b).collect();
    let weight: Vec<f32> = events.iter().map(|e| e.weight).collect();
    let psi1: Vec<f32> = events.iter().map(|e| e.psi1).collect();
    let ecc1: Vec<f32> = events.iter().map(|e| e.ecc1).collect();
    let psi2: Vec<f32> = events.iter().map(|e| e.psi2).collect();
    let ecc2: Vec<f32> = events.iter().map(|e| e.ecc2).collect();
    let psi3: Vec<f32> = events.iter().map(|e| e.psi3).collect();
    let ecc3: Vec<f32> = events.iter().map(|e| e.ecc3).collect();
    let psi4: Vec<f32> = events.iter().map(|e| e.psi4).collect();
    let ecc4: Vec<f32> = events.iter().map(|e| e.ecc4).collect();
    let psi5: Vec<f32> = events.iter().map(|e| e.psi5).collect();
    let ecc5: Vec<f32> = events.iter().map(|e| e.ecc5).collect();

    // --- Write to ROOT file as a TTree ---
    // One basket per branch: like the single Parquet row group in run_save_parquet.rs,
    // this lets the compressor see each whole column at once.
    let mut branches: Vec<(String, Column)> = vec![
        ("Npart".into(), Column::from(npart)),
        ("Ncoll".into(), Column::from(ncoll)),
        ("Nhard".into(), Column::from(nhard)),
        ("Nmpi".into(), Column::from(nmpi)),
        ("B".into(), Column::from(b)),
        ("BNN".into(), Column::from(bnn)),
        ("Ncollpp".into(), Column::from(ncollpp)),
        ("Ncollpn".into(), Column::from(ncollpn)),
        ("Ncollnn".into(), Column::from(ncollnn)),
        ("VarX".into(), Column::from(var_x)),
        ("VarY".into(), Column::from(var_y)),
        ("VarXY".into(), Column::from(var_xy)),
        ("NpartA".into(), Column::from(npart_a)),
        ("NpartB".into(), Column::from(npart_b)),
        ("Npart0".into(), Column::from(npart0)),
        ("NpartAn".into(), Column::from(npart_an)),
        ("NpartBn".into(), Column::from(npart_bn)),
        ("Npart0n".into(), Column::from(npart0n)),
        ("AreaW".into(), Column::from(area_w)),
        ("SpecA".into(), Column::from(spec_a)),
        ("SpecB".into(), Column::from(spec_b)),
        ("Weight".into(), Column::from(weight)),
        ("Psi1".into(), Column::from(psi1)),
        ("Ecc1".into(), Column::from(ecc1)),
        ("Psi2".into(), Column::from(psi2)),
        ("Ecc2".into(), Column::from(ecc2)),
        ("Psi3".into(), Column::from(psi3)),
        ("Ecc3".into(), Column::from(ecc3)),
        ("Psi4".into(), Column::from(psi4)),
        ("Ecc4".into(), Column::from(ecc4)),
        ("Psi5".into(), Column::from(psi5)),
        ("Ecc5".into(), Column::from(ecc5)),
    ];

    let file = FileWriter::create(filename, WriteOptions::new().compression(COMPRESSION))?;
    match glauber.three_d() {
        None => file.put_tree("glauber", branches, TreeOptions::new())?,
        Some(g3) => {
            // 3D mode: extra branches, plus (with the eta_s profiles) a one-entry tree
            // with the eta_s cell centers of the profile arrays
            for (name, column) in output_columns(&events, g3) {
                branches.push(match column {
                    Column3D::Scalar(values) => (name, Column::from(values)),
                    Column3D::Array(rows) => (name, Column::from(rows)),
                });
            }
            file.put_tree("glauber", branches, TreeOptions::new())?;
            if g3.params().eccentricity_eta {
                let eta: Vec<f32> = g3.eta_grid().into_iter().map(|e| e as f32).collect();
                file.put_tree(
                    "glauber3d_grid",
                    [("EtaS", Column::from(vec![eta]))],
                    TreeOptions::new(),
                )?;
            }
        }
    }
    file.finish()?;

    println!();
    println!(
        "Total cross section: {:.3} +/- {:.3} mb",
        glauber.total_xsect(),
        glauber.total_xsect_err()
    );
    println!("Results saved to {}", filename);

    Ok(events)
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = env::args().collect();

    // Check if no arguments or help requested
    if args.len() == 1 {
        print_usage();
        return Ok(());
    }

    let (nevents, sys_a, sys_b, signn, sigwidth, mind, omega, noded, seed, output, config) =
        parse_args()?;

    println!("=== Oxy-Glauber v{} ===", oxy_glauber::VERSION);
    println!("Simulation parameters:");
    println!("  Events: {}", nevents);
    println!("  Nucleus A: {}", sys_a);
    println!("  Nucleus B: {}", sys_b);
    if signn < 0.0 {
        println!("  √s_NN: {} GeV", -signn);
    } else {
        println!("  σ_NN: {} mb", signn);
    }
    println!("  σ width: {} mb", sigwidth);
    println!("  Min distance: {} fm", mind);
    println!("  Omega: {}", omega);
    println!("  Node distance: {} fm", noded);
    println!("  Random seed: {}", seed);
    println!(
        "  Output: {}",
        output.as_deref().unwrap_or("auto-generated")
    );
    println!(
        "  Run config: {}",
        config.as_deref().unwrap_or("none (standard mode)")
    );
    println!();

    let _events = run_and_save_ntuple(
        nevents,
        &sys_a,
        &sys_b,
        signn,
        sigwidth,
        mind,
        omega,
        noded,
        seed,
        output.as_deref(),
        config.as_deref(),
    )?;

    Ok(())
}
