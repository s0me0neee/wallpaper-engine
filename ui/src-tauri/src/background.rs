//! The wallpaper on the desktop: `wallpaper-engine desktop`, which goes on when this app is closed.
//!
//! It is therefore not a child to hold on to. The engine itself says what plays and ends it, and a new one takes the old one's
//! place; what it prints goes to a file, for a pipe would break when we leave.

use crate::simulation::{self, Options};
use anyhow::{Context, Result, bail};
use serde::Serialize;
use std::fs::{File, OpenOptions};
use std::io::{BufRead, BufReader};
use std::path::Path;
use std::process::{Child, Command, Stdio};
use std::time::Duration;
use tauri::{AppHandle, Emitter, Manager};

/// Whether the engine can play on this system's desktop, and be asked about it.
pub const SUPPORTED: bool = cfg!(windows);

/// How often to look for something new in the file.
const LOOK_EVERY: Duration = Duration::from_millis(250);

#[derive(Serialize, Clone)]
struct Line<'a> {
    id: &'a str,
    line: &'a str,
}

#[derive(Serialize, Clone)]
struct Exit<'a> {
    id: &'a str,
    code: Option<i32>,
}

fn command(engine: &Path) -> Command {
    let mut command = Command::new(engine);
    simulation::hide_console(&mut command);
    command.stdin(Stdio::null());
    command
}

/// The directory of the wallpaper on the desktop, as it was given to `start`.
pub fn playing(engine: &Path) -> Option<String> {
    if !SUPPORTED {
        return None;
    }
    let output = command(engine).arg("desktop-playing").output().ok()?;
    // While one takes over from another there are two, the new one in front.
    String::from_utf8_lossy(&output.stdout).lines().next().map(str::to_string)
}

pub fn stop(engine: &Path) -> Result<()> {
    let status = command(engine).arg("desktop-stop").status().context("asking the wallpaper to end")?;
    if !status.success() {
        bail!("the wallpaper could not be ended");
    }
    Ok(())
}

/// The wallpaper there is stays until this one has something to show, and also when it fails.
pub fn start(app: &AppHandle, engine: &Path, dir: &Path, options: &Options, assets: Option<&Path>) -> Result<()> {
    if !dir.join("project.json").is_file() {
        bail!("{} is not a wallpaper", dir.display());
    }
    let folder = app.path().app_local_data_dir().context("finding this app's folder")?;
    std::fs::create_dir_all(&folder).with_context(|| format!("making {}", folder.display()))?;
    let path = folder.join("wallpaper.log");
    // Emptied, then added to: the wallpaper that is about to end still writes to it.
    File::create(&path).with_context(|| format!("creating {}", path.display()))?;
    let log = OpenOptions::new().append(true).open(&path).context("opening the wallpaper's log")?;

    let assets = assets.filter(|_| options.we_assets);
    let mut command = command(engine);
    command.args(simulation::arguments("desktop", dir, options, assets)).stdout(log.try_clone()?).stderr(log);
    if assets.is_none() {
        command.env_remove("WE_ASSETS");
    }
    let child = command.spawn().with_context(|| format!("starting {}", engine.display()))?;
    let lines = BufReader::new(File::open(&path).context("reading the wallpaper's log")?);
    let (app, id) = (app.clone(), dir.to_string_lossy().into_owned());
    std::thread::spawn(move || follow(&app, &id, child, lines));
    Ok(())
}

/// Pass on what it prints until it ends.
fn follow(app: &AppHandle, id: &str, mut child: Child, mut lines: BufReader<File>) {
    let mut line = String::new();
    loop {
        let ended = child.try_wait();
        // What it printed last is there by the time it has ended.
        while lines.read_line(&mut line).is_ok_and(|read| read > 0) {
            if line.ends_with('\n') {
                let _ = app.emit("wallpaper-output", Line { id, line: line.trim_end() });
                line.clear();
            }
        }
        match ended {
            Ok(None) => std::thread::sleep(LOOK_EVERY),
            ended => {
                let code = ended.ok().flatten().and_then(|status| status.code());
                let _ = app.emit("wallpaper-exit", Exit { id, code });
                return;
            }
        }
    }
}
