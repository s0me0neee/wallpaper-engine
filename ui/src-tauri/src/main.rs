// Prevents an extra console window on Windows in release.
#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

mod background;
mod library;
mod settings;
mod simulation;

use serde::Serialize;
use std::path::{Path, PathBuf};
use std::sync::Mutex;
use tauri::{Manager, RunEvent, State};
use tauri_plugin_dialog::DialogExt;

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

/// What was found, and the file with the settings chosen for a wallpaper that `library` listed; the window never names an
/// arbitrary path.
fn known(app: &tauri::AppHandle, state: &App, dir: &Path) -> Result<(library::Install, PathBuf), String> {
    let install = state.install.lock().map_err(|error| error.to_string())?.clone();
    let data = app.path().app_local_data_dir().map_err(|error| error.to_string())?;
    let file = settings::file(&data, &install, dir).map_err(|error| format!("{error:#}"))?;
    Ok((install, file))
}

/// WE's assets, and the settings.
fn files_for(app: &tauri::AppHandle, state: &App, dir: &Path) -> Result<simulation::Files, String> {
    let (install, properties) = known(app, state, dir)?;
    Ok(simulation::Files { assets: install.assets.map(|assets| assets.path), properties })
}

/// A wallpaper's own settings, in `language` where it has words for that.
#[tauri::command]
async fn settings(app: tauri::AppHandle, state: State<'_, App>, dir: PathBuf, language: String) -> Result<settings::Settings, String> {
    let (install, file) = known(&app, &state, &dir)?;
    settings::read(&install, &dir, &file, &language).map_err(|error| format!("{error:#}"))
}

/// Keep `values`, those that are not as published.
#[tauri::command]
async fn save_settings(app: tauri::AppHandle, state: State<'_, App>, dir: PathBuf, values: serde_json::Map<String, serde_json::Value>) -> Result<(), String> {
    let (_, file) = known(&app, &state, &dir)?;
    settings::save(&file, &values).map_err(|error| format!("{error:#}"))
}

/// Have the user pick the file or folder for the setting `name`; none if they would rather not.
#[tauri::command]
async fn pick(window: tauri::Window, state: State<'_, App>, dir: PathBuf, name: String) -> Result<Option<String>, String> {
    known(window.app_handle(), &state, &dir)?;
    let dialog = window.dialog().file().set_parent(&window);
    let picked = match settings::wanted(&dir, &name).map_err(|error| format!("{error:#}"))? {
        settings::Wanted::Folder => dialog.blocking_pick_folder(),
        settings::Wanted::File(kind, endings) => dialog.add_filter(kind, endings).blocking_pick_file(),
    };
    Ok(picked.map(|path| path.to_string().replace('\\', "/")))
}

#[tauri::command]
#[expect(clippy::needless_pass_by_value, reason = "Tauri commands receive their arguments by value")]
fn set_wallpaper(app: tauri::AppHandle, state: State<'_, App>, dir: PathBuf, options: simulation::Options) -> Result<(), String> {
    let files = files_for(&app, &state, &dir)?;
    background::start(&app, &engine()?, &dir, &options, &files).map_err(|error| format!("{error:#}"))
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
    let files = files_for(&app, &state, &dir)?;
    simulation::start(&app, &state.running, &engine()?, &dir, &options, &files).map_err(|error| format!("{error:#}"))
}

#[tauri::command]
#[expect(clippy::needless_pass_by_value, reason = "Tauri commands receive their arguments by value")]
fn stop_simulation(state: State<'_, App>) {
    simulation::stop(&state.running);
}

fn main() -> tauri::Result<()> {
    let app = tauri::Builder::default()
        .plugin(tauri_plugin_opener::init())
        .plugin(tauri_plugin_dialog::init())
        .manage(App::default())
        .invoke_handler(tauri::generate_handler![
            library,
            simulate,
            stop_simulation,
            set_wallpaper,
            remove_wallpaper,
            wallpaper,
            settings,
            save_settings,
            pick
        ])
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
