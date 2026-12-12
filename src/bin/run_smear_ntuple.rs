// src/bin/run_smear_ntuple.rs
use oxy_glauber::{RunConfig, TGlauberEvent, TGlauberMC};
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;
use rhizoid_io::columnar::Column;
use rhizoid_io::{Compression, FileWriter, TreeOptions, WriteOptions};
use std::env;

fn print_usage() {
    println!("Usage: run_smear_ntuple [options]");
    println!("Options:");
    println!("  --nevents N       Number of events to generate (default: 1000)");
    println!("  --sysA NAME       Name of nucleus A (default: Pbpnrw)");
    println!("  --sysB NAME       Name of nucleus B (default: Pbpnrw)");
    println!("  --signn VAL       Nucleon-nucleon cross section in mb (default: 68.0)");
    println!("  --sqrtsnn VAL     Collision energy sqrt(s_NN) in GeV, instead of --signn");
    println!("                    (the cross sections are then computed from it)");
    println!("  --mind VAL        Minimum distance between nucleons in fm (default: 0.4)");
    println!("  --omega VAL       Omega parameter for NN profile (default: 0.3)");
    println!("  --bmin VAL        Minimum impact parameter in fm (default: 0.0)");
    println!("  --bmax VAL        Maximum impact parameter in fm (default: 20.0)");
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

    let mut nevents = 1000;
    let mut sys_a = "Pbpnrw".to_string();
    let mut sys_b = "Pbpnrw".to_string();
    let mut signn = 68.0;
    let mut signn_given = false;
    let mut sqrtsnn: Option<f64> = None;
    let mut mind = 0.4;
    let mut omega = 0.3;
    let mut bmin = 0.0;
    let mut bmax = 20.0;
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
            "--bmin" => {
                i += 1;
                if i >= args.len() {
                    return Err("Missing value for --bmin".to_string());
                }
                bmin = args[i]
                    .parse()
                    .map_err(|_| "Invalid value for --bmin".to_string())?;
            }
            "--bmax" => {
                i += 1;
                if i >= args.len() {
                    return Err("Missing value for --bmax".to_string());
                }
                bmax = args[i]
                    .parse()
                    .map_err(|_| "Invalid value for --bmax".to_string())?;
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
        nevents, sys_a, sys_b, signn, mind, omega, bmin, bmax, seed, output, config,
    ))
}

/// Calculate Gaussian smeared eccentricities (simplified)
fn smeared_eccentricities(events: &[TGlauberEvent], sigma: f64) -> Vec<f32> {
    events
        .iter()
        .map(|e| {
            let noise = 0.1 * sigma;
            ((e.ecc2 as f64 + noise).max(0.0)) as f32
        })
        .collect()
}

fn run_and_smear_ntuple(
    nevents: i32,
    sys_a: &str,
    sys_b: &str,
    signn: f64,
    mind: f64,
    omega: f64,
    bmin: f64,
    bmax: f64,
    seed: u64,
    output_file: Option<&str>,
    config: Option<&str>,
) -> Result<(), Box<dyn std::error::Error>> {
    let mut rng = ChaCha8Rng::seed_from_u64(seed);

    let mut glauber = TGlauberMC::new(sys_a, sys_b, signn, 0.0, 0.0)?;
    glauber.set_seed(seed);
    glauber.set_min_distance(mind);
    glauber.set_omega(omega);
    glauber.set_bmin(bmin);
    glauber.set_bmax(bmax);
    if let Some(path) = config {
        glauber.apply_run_config(&RunConfig::from_file(path)?)?;
    }

    let name = format!("{}_smeared.root", glauber.str());
    let filename = output_file.unwrap_or(&name);

    println!("Running Glauber MC with smearing for {} + {}", sys_a, sys_b);
    println!("Generating {} events...", nevents);
    println!("Impact parameter range: {:.1} - {:.1} fm", bmin, bmax);

    let events = glauber.run(nevents, &mut rng, None);

    // Calculate smeared eccentricities
    let smeared_ecc2 = smeared_eccentricities(&events, 0.4);
    let placeholder_ecc3: Vec<f32> = vec![0.0f32; events.len()];

    // Prepare data
    let npart: Vec<f32> = events.iter().map(|e| e.npart).collect();
    let ncoll: Vec<f32> = events.iter().map(|e| e.ncoll).collect();
    let b: Vec<f32> = events.iter().map(|e| e.b).collect();
    let ecc2: Vec<f32> = events.iter().map(|e| e.ecc2).collect();
    let ecc3: Vec<f32> = events.iter().map(|e| e.ecc3).collect();

    // Write to ROOT file
    // Same codec as run_save_ntuple.rs (see its `COMPRESSION` for the measurements).
    const COMPRESSION: Compression = Compression::lzma::<9>();
    let file = FileWriter::create(filename, WriteOptions::new().compression(COMPRESSION))?;
    file.put_tree(
        "glauber_smeared",
        [
            ("Npart", Column::from(npart)),
            ("Ncoll", Column::from(ncoll)),
            ("B", Column::from(b)),
            ("Ecc2", Column::from(ecc2)),
            ("Ecc2Smeared", Column::from(smeared_ecc2)),
            ("Ecc3", Column::from(ecc3)),
            ("Ecc3Smeared", Column::from(placeholder_ecc3)),
        ],
        TreeOptions::new(),
    )?;
    file.finish()?;

    println!();
    println!(
        "Total cross section: {:.3} +/- {:.3} mb",
        glauber.total_xsect(),
        glauber.total_xsect_err()
    );
    println!("Results saved to {}", filename);

    Ok(())
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = env::args().collect();

    // Check if no arguments or help requested
    if args.len() == 1 {
        print_usage();
        return Ok(());
    }

    let (nevents, sys_a, sys_b, signn, mind, omega, bmin, bmax, seed, output, config) =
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
    println!("  Min distance: {} fm", mind);
    println!("  Omega: {}", omega);
    println!("  b range: {} - {} fm", bmin, bmax);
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

    run_and_smear_ntuple(
        nevents,
        &sys_a,
        &sys_b,
        signn,
        mind,
        omega,
        bmin,
        bmax,
        seed,
        output.as_deref(),
        config.as_deref(),
    )?;

    Ok(())
}
