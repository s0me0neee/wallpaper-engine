//! Running `wallpaper-engine simulate` as a child process: one at a time, its output forwarded to the window.

use anyhow::{Context, Result, bail};
use serde::{Deserialize, Serialize};
use std::io::{BufRead, BufReader};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use tauri::{AppHandle, Emitter};

const ENGINE: &str = "wallpaper-engine";

#[derive(Serialize, Clone, Copy, PartialEq, Eq, Debug)]
#[serde(rename_all = "lowercase")]
pub enum EngineOrigin {
    Env,
    Bundled,
    Repo,
    Path,
}

#[derive(Serialize, Clone, Debug)]
pub struct Engine {
    pub path: PathBuf,
    pub origin: EngineOrigin,
}

#[derive(Deserialize, Debug)]
pub struct Options {
    /// `None` is the display's refresh rate; `0` is uncapped.
    pub fps: Option<f32>,
    pub scale: Option<f32>,
    /// `None` is the engine's own, half; `0` is silent.
    pub volume: Option<f32>,
    /// Off runs the engine on its own stand-ins even when WE's assets were found.
    pub we_assets: bool,
    /// Only for a wallpaper on the desktop; `None` is the engine's own, maximized windows and all that fills a screen.
    pub pause_for: Option<PauseFor>,
}

#[derive(Deserialize, Clone, Copy, Debug)]
#[serde(rename_all = "lowercase")]
pub enum PauseFor {
    Never,
    Fullscreen,
    Maximized,
}

pub struct Running {
    /// The wallpaper's directory, which is also how the window names it.
    pub id: String,
    handle: Arc<duct::ReaderHandle>,
}

pub type Slot = Mutex<Option<Running>>;

#[derive(Serialize, Clone)]
struct Line<'a> {
    id: &'a str,
    line: String,
}

#[derive(Serialize, Clone)]
struct Exit<'a> {
    id: &'a str,
    code: Option<i32>,
}

/// `WALLPAPER_ENGINE_BIN`, then beside this executable, then this repo's release build, then `PATH`.
pub fn find_engine() -> Option<Engine> {
    let file = format!("{ENGINE}{}", std::env::consts::EXE_SUFFIX);
    let bundled = std::env::current_exe().ok().and_then(|exe| Some(exe.parent()?.join(&file)));
    let repo = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../target/release").join(&file);
    let candidates = [
        (std::env::var_os("WALLPAPER_ENGINE_BIN").map(PathBuf::from), EngineOrigin::Env),
        (bundled, EngineOrigin::Bundled),
        (Some(repo), EngineOrigin::Repo),
        (which::which(ENGINE).ok(), EngineOrigin::Path),
    ];
    candidates.into_iter().find_map(|(path, origin)| {
        let path = path.filter(|path| path.is_file())?;
        Some(Engine { path: std::fs::canonicalize(&path).unwrap_or(path), origin })
    })
}

/// Without this Windows opens a console for a program that expects one.
pub fn hide_console(command: &mut std::process::Command) {
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        const CREATE_NO_WINDOW: u32 = 0x0800_0000;
        command.creation_flags(CREATE_NO_WINDOW);
    }
    #[cfg(not(windows))]
    let _ = command;
}

pub fn arguments(command: &str, dir: &Path, options: &Options, assets: Option<&Path>) -> Vec<std::ffi::OsString> {
    let mut args = vec![command.into(), dir.as_os_str().to_owned()];
    if let Some(fps) = options.fps {
        args.extend(["--fps".into(), fps.to_string().into()]);
    }
    if let Some(scale) = options.scale {
        args.extend(["--scale".into(), scale.to_string().into()]);
    }
    if let Some(volume) = options.volume {
        args.extend(["--volume".into(), volume.to_string().into()]);
    }
    if command == "desktop"
        && let Some(pause) = options.pause_for
    {
        let what = match pause {
            PauseFor::Never => "never",
            PauseFor::Fullscreen => "fullscreen",
            PauseFor::Maximized => "maximized",
        };
        args.extend(["--pause-for".into(), what.into()]);
    }
    if let Some(assets) = assets {
        args.extend(["--we-assets".into(), assets.as_os_str().to_owned()]);
    }
    args
}

/// Replaces whatever is already running, as picking a new wallpaper in WE does.
pub fn start(app: &AppHandle, slot: &Slot, engine: &Path, dir: &Path, options: &Options, assets: Option<&Path>) -> Result<()> {
    if !dir.join("project.json").is_file() {
        bail!("{} is not a wallpaper", dir.display());
    }
    stop(slot);
    let id = dir.to_string_lossy().into_owned();

    let assets = assets.filter(|_| options.we_assets);
    let mut expression = duct::cmd(engine, arguments("simulate", dir, options, assets)).stderr_to_stdout().unchecked().before_spawn(|command| {
        hide_console(command);
        Ok(())
    });
    // Without `--we-assets` the engine would still read `WE_ASSETS`; stand-ins must mean stand-ins.
    if assets.is_none() {
        expression = expression.env_remove("WE_ASSETS");
    }
    let handle = Arc::new(expression.reader().with_context(|| format!("starting {}", engine.display()))?);

    let reader = Arc::clone(&handle);
    let app = app.clone();
    let thread_id = id.clone();
    std::thread::spawn(move || {
        for line in BufReader::new(&*reader).lines().map_while(Result::ok) {
            let _ = app.emit("simulation-output", Line { id: &thread_id, line });
        }
        let code = reader.try_wait().ok().flatten().and_then(|output| output.status.code());
        let _ = app.emit("simulation-exit", Exit { id: &thread_id, code });
    });

    if let Ok(mut running) = slot.lock() {
        *running = Some(Running { id, handle });
    }
    Ok(())
}

pub fn stop(slot: &Slot) {
    let previous = slot.lock().ok().and_then(|mut running| running.take());
    if let Some(previous) = previous {
        let _ = previous.handle.kill();
    }
}

/// The running wallpaper's id, forgetting a child that has already exited on its own.
pub fn current(slot: &Slot) -> Option<String> {
    let mut running = slot.lock().ok()?;
    let exited = running.as_ref().is_some_and(|child| matches!(child.handle.try_wait(), Ok(Some(_)) | Err(_)));
    if exited {
        *running = None;
    }
    running.as_ref().map(|child| child.id.clone())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn defaults_pass_nothing_but_the_wallpaper() {
        let options = Options { fps: None, scale: None, volume: None, we_assets: true, pause_for: None };
        assert_eq!(arguments("simulate", Path::new("/w"), &options, None), ["simulate", "/w"]);
        assert_eq!(arguments("desktop", Path::new("/w"), &options, None), ["desktop", "/w"]);
    }

    #[test]
    fn every_option_becomes_its_flag() {
        let options = Options { fps: Some(0.0), scale: Some(0.5), volume: Some(0.25), we_assets: true, pause_for: Some(PauseFor::Fullscreen) };
        let desktop = arguments("desktop", Path::new("/w"), &options, None);
        assert_eq!(desktop[desktop.len() - 2..], ["--pause-for", "fullscreen"]);
        assert_eq!(
            arguments("simulate", Path::new("/w"), &options, Some(Path::new("/we/assets"))),
            ["simulate", "/w", "--fps", "0", "--scale", "0.5", "--volume", "0.25", "--we-assets", "/we/assets"]
        );
    }
}
