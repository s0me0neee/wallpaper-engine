//! Running `wallpaper-engine simulate` as a child process: one at a time, its output forwarded to the window.

use anyhow::{Context, Result, bail};
use serde::{Deserialize, Serialize};
use std::io::{BufRead, BufReader};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use tauri::{AppHandle, Emitter, Manager};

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
    /// Only for a window: take the place of the one that plays the wallpaper now, once there is something to see.
    #[serde(default)]
    pub in_place: bool,
}

/// What the engine reads besides the wallpaper.
pub struct Files {
    pub assets: Option<PathBuf>,
    /// The settings chosen for the wallpaper; there need be no such file yet.
    pub properties: PathBuf,
}

impl Files {
    pub fn assets(&self, options: &Options) -> Option<&Path> {
        self.assets.as_deref().filter(|_| options.we_assets)
    }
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
    /// Those it is taking over from, which end by themselves when it asks them to.
    before: Vec<Arc<duct::ReaderHandle>>,
}

impl Running {
    fn kill(&self) {
        for handle in self.before.iter().chain([&self.handle]) {
            let _ = handle.kill();
        }
    }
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

pub fn arguments(command: &str, dir: &Path, options: &Options, files: &Files) -> Vec<std::ffi::OsString> {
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
    if command == "simulate" && options.in_place {
        args.push("--in-place".into());
    }
    args.extend(["--properties".into(), files.properties.as_os_str().to_owned()]);
    if let Some(assets) = files.assets(options) {
        args.extend(["--we-assets".into(), assets.as_os_str().to_owned()]);
    }
    args
}

/// Replaces whatever is already running, as picking a new wallpaper in WE does.
pub fn start(app: &AppHandle, slot: &Slot, engine: &Path, dir: &Path, options: &Options, files: &Files) -> Result<()> {
    if !dir.join("project.json").is_file() {
        bail!("{} is not a wallpaper", dir.display());
    }
    let id = dir.to_string_lossy().into_owned();
    // Windows only: elsewhere the engine does not know of the window before it.
    let before = if options.in_place && cfg!(windows) { taken_over(slot, &id) } else { None };
    if before.is_none() {
        stop(slot);
    }

    let mut expression = duct::cmd(engine, arguments("simulate", dir, options, files)).stderr_to_stdout().unchecked().before_spawn(|command| {
        hide_console(command);
        Ok(())
    });
    // Without `--we-assets` the engine would still read `WE_ASSETS`; stand-ins must mean stand-ins.
    if files.assets(options).is_none() {
        expression = expression.env_remove("WE_ASSETS");
    }
    let handle = Arc::new(expression.reader().with_context(|| format!("starting {}", engine.display()))?);

    let reader = Arc::clone(&handle);
    let app = app.clone();
    let thread_id = id.clone();
    if let Ok(mut running) = slot.lock() {
        *running = Some(Running { id, handle, before: before.unwrap_or_default() });
    }
    std::thread::spawn(move || {
        for line in BufReader::new(&*reader).lines().map_while(Result::ok) {
            if is_current(&app, &reader) {
                let _ = app.emit("simulation-output", Line { id: &thread_id, line });
            }
        }
        // One that was stopped, or has made way for another, is no news.
        if !is_current(&app, &reader) {
            return;
        }
        let code = reader.try_wait().ok().flatten().and_then(|output| output.status.code());
        stop(&app.state::<crate::App>().running);
        let _ = app.emit("simulation-exit", Exit { id: &thread_id, code });
    });
    Ok(())
}

fn is_current(app: &AppHandle, handle: &Arc<duct::ReaderHandle>) -> bool {
    app.state::<crate::App>().running.lock().is_ok_and(|running| running.as_ref().is_some_and(|running| Arc::ptr_eq(&running.handle, handle)))
}

/// What plays `id` now and has not ended.
fn taken_over(slot: &Slot, id: &str) -> Option<Vec<Arc<duct::ReaderHandle>>> {
    let mut running = slot.lock().ok()?;
    let Running { handle, mut before, .. } = running.take_if(|running| running.id == id)?;
    before.push(handle);
    before.retain(|handle| matches!(handle.try_wait(), Ok(None)));
    Some(before)
}

pub fn stop(slot: &Slot) {
    let previous = slot.lock().ok().and_then(|mut running| running.take());
    if let Some(previous) = previous {
        previous.kill();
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
        let options = Options { fps: None, scale: None, volume: None, we_assets: true, pause_for: None, in_place: false };
        let files = Files { assets: None, properties: "/p".into() };
        assert_eq!(arguments("simulate", Path::new("/w"), &options, &files), ["simulate", "/w", "--properties", "/p"]);
        assert_eq!(arguments("desktop", Path::new("/w"), &options, &files), ["desktop", "/w", "--properties", "/p"]);
    }

    #[test]
    fn every_option_becomes_its_flag() {
        let options = Options { fps: Some(0.0), scale: Some(0.5), volume: Some(0.25), we_assets: true, pause_for: Some(PauseFor::Fullscreen), in_place: true };
        let files = Files { assets: Some("/we/assets".into()), properties: "/p".into() };
        let desktop = arguments("desktop", Path::new("/w"), &options, &files);
        assert_eq!(desktop[8..12], ["--pause-for", "fullscreen", "--properties", "/p"]);
        assert_eq!(
            arguments("simulate", Path::new("/w"), &options, &files),
            ["simulate", "/w", "--fps", "0", "--scale", "0.5", "--volume", "0.25", "--in-place", "--properties", "/p", "--we-assets", "/we/assets"]
        );
    }
}
