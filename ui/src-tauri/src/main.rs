// Prevents an extra console window on Windows in release.
#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

mod background;
mod library;
mod simulation;

use serde::Serialize;
use std::path::PathBuf;
use std::sync::Mutex;
use tauri::{Manager, RunEvent, State};

#[derive(Default)]
struct App {
    install: Mutex<library::Install>,
    running: simulation::Slot,
}

#[derive(Serialize)]
struct Library {
    install: library::Install,
    engine: Option<simulation::Engine>,
    wallpapers: Vec<library::Wallpaper>,
    running: Option<String>,
    /// The wallpaper on the desktop, and whether there can be one.
    wallpaper: Option<String>,
    desktop: bool,
}

#[tauri::command]
async fn library(app: tauri::AppHandle, state: State<'_, App>) -> Result<Library, String> {
    let install = library::detect();
    let wallpapers = library::scan(&install);
    // Previews are read straight from the library folders, and from nowhere else.
    let scope = app.asset_protocol_scope();
    for folder in &install.folders {
        scope.allow_directory(&folder.path, true).map_err(|error| error.to_string())?;
    }
    if let Ok(mut known) = state.install.lock() {
        *known = install.clone();
    }
    let engine = simulation::find_engine();
    let wallpaper = engine.as_ref().and_then(|engine| background::playing(&engine.path));
    Ok(Library { install, engine, wallpapers, running: simulation::current(&state.running), wallpaper, desktop: background::SUPPORTED })
}

fn engine() -> Result<PathBuf, String> {
    let engine = simulation::find_engine().ok_or("the wallpaper-engine binary was not found; run `cargo build --release`")?;
    Ok(engine.path)
}

/// WE's assets, for a wallpaper that `library` listed; the window never names an arbitrary path.
fn assets_for(state: &App, dir: &std::path::Path) -> Result<Option<PathBuf>, String> {
    let install = state.install.lock().map_err(|error| error.to_string())?;
    if !install.folders.iter().any(|folder| dir.parent() == Some(folder.path.as_path())) {
        return Err(format!("{} is not in a detected library folder", dir.display()));
    }
    Ok(install.assets.as_ref().map(|assets| assets.path.clone()))
}

#[tauri::command]
#[expect(clippy::needless_pass_by_value, reason = "Tauri commands receive their arguments by value")]
fn set_wallpaper(app: tauri::AppHandle, state: State<'_, App>, dir: PathBuf, options: simulation::Options) -> Result<(), String> {
    let assets = assets_for(&state, &dir)?;
    background::start(&app, &engine()?, &dir, &options, assets.as_deref()).map_err(|error| format!("{error:#}"))
}

#[tauri::command]
async fn remove_wallpaper() -> Result<(), String> {
    background::stop(&engine()?).map_err(|error| format!("{error:#}"))
}

/// What is on the desktop now.
#[tauri::command]
async fn wallpaper() -> Result<Option<String>, String> {
    Ok(background::playing(&engine()?))
}

#[tauri::command]
#[expect(clippy::needless_pass_by_value, reason = "Tauri commands receive their arguments by value")]
fn simulate(app: tauri::AppHandle, state: State<'_, App>, dir: PathBuf, options: simulation::Options) -> Result<(), String> {
    let assets = assets_for(&state, &dir)?;
    simulation::start(&app, &state.running, &engine()?, &dir, &options, assets.as_deref()).map_err(|error| format!("{error:#}"))
}

#[tauri::command]
#[expect(clippy::needless_pass_by_value, reason = "Tauri commands receive their arguments by value")]
fn stop_simulation(state: State<'_, App>) {
    simulation::stop(&state.running);
}

fn main() -> tauri::Result<()> {
    let app = tauri::Builder::default()
        .plugin(tauri_plugin_opener::init())
        .manage(App::default())
        .invoke_handler(tauri::generate_handler![library, simulate, stop_simulation, set_wallpaper, remove_wallpaper, wallpaper])
        .build(tauri::generate_context!())?;
    app.run(|app, event| {
        // The child's output is piped here; outliving us would leave it writing into a closed pipe.
        // The wallpaper on the desktop is meant to outlive us, and writes to a file.
        if let RunEvent::Exit = event {
            simulation::stop(&app.state::<App>().running);
        }
    });
    Ok(())
}
