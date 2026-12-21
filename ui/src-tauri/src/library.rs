//! Finding Wallpaper Engine on disk: its install, its stock assets, and every wallpaper it would list.

use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};
use std::time::UNIX_EPOCH;

const WALLPAPER_ENGINE_APP_ID: u32 = 431_960;

#[derive(Serialize, Clone, Copy, PartialEq, Eq, Debug)]
#[serde(rename_all = "lowercase")]
pub enum Source {
    Workshop,
    /// WE's `projects/defaultprojects`, the wallpapers that ship with it.
    Default,
    /// WE's `projects/myprojects`, the user's own editor projects.
    Mine,
}

#[derive(Serialize, Clone, Copy, PartialEq, Eq, Debug)]
#[serde(rename_all = "lowercase")]
pub enum AssetOrigin {
    /// The `WE_ASSETS` environment variable, which the engine itself also reads.
    Env,
    Install,
}

#[derive(Serialize, Clone, Debug)]
pub struct Assets {
    pub path: PathBuf,
    pub origin: AssetOrigin,
}

#[derive(Serialize, Clone, Debug)]
pub struct Folder {
    pub path: PathBuf,
    pub source: Source,
}

#[derive(Serialize, Clone, Debug, Default)]
pub struct Install {
    pub steam: Option<PathBuf>,
    pub app: Option<PathBuf>,
    /// `None` means the engine falls back to its own stand-ins.
    pub assets: Option<Assets>,
    pub folders: Vec<Folder>,
    /// Why Steam or WE was not found, for the status bar.
    pub notes: Vec<String>,
}

#[derive(Serialize, Clone, Debug)]
pub struct Wallpaper {
    pub id: String,
    pub dir: PathBuf,
    pub source: Source,
    pub title: String,
    pub kind: String,
    pub preview: Option<PathBuf>,
    pub tags: Vec<String>,
    pub rating: Option<String>,
    pub description: Option<String>,
    /// Seconds since the epoch; WE's "date subscribed" ordering is the folder's age.
    pub added: u64,
    /// Why `simulate` cannot play it, or `None` when it can.
    pub blocked: Option<String>,
}

#[derive(Deserialize, Default)]
struct Manifest {
    #[serde(default)]
    title: String,
    #[serde(rename = "type", default)]
    kind: String,
    #[serde(default)]
    preview: Option<String>,
    #[serde(default)]
    tags: Vec<String>,
    #[serde(default)]
    contentrating: Option<String>,
    #[serde(default)]
    description: Option<String>,
}

pub fn detect() -> Install {
    let mut install = Install::default();

    match steamlocate::locate() {
        Ok(steam) => {
            install.steam = Some(steam.path().to_path_buf());
            match steam.find_app(WALLPAPER_ENGINE_APP_ID) {
                Ok(Some((app, library))) => install.app = Some(library.resolve_app_dir(&app)),
                Ok(None) => install.notes.push("Wallpaper Engine is not installed in any Steam library".to_string()),
                Err(error) => install.notes.push(format!("reading Steam's app manifests: {error}")),
            }
            // Workshop content lands in the library WE is installed in, but a moved install can leave it elsewhere.
            match steam.library_paths() {
                Ok(paths) => install.folders.extend(paths.into_iter().map(|path| Folder {
                    path: path.join("steamapps/workshop/content").join(WALLPAPER_ENGINE_APP_ID.to_string()),
                    source: Source::Workshop,
                })),
                Err(error) => install.notes.push(format!("reading Steam's library folders: {error}")),
            }
        }
        Err(error) => install.notes.push(format!("Steam not found: {error}")),
    }

    if let Some(app) = &install.app {
        install.folders.push(Folder { path: app.join("projects/myprojects"), source: Source::Mine });
        install.folders.push(Folder { path: app.join("projects/defaultprojects"), source: Source::Default });
    }
    install.folders.retain(|folder| folder.path.is_dir());

    install.assets = std::env::var_os("WE_ASSETS")
        .map(PathBuf::from)
        .filter(|path| is_asset_tree(path))
        .map(|path| Assets { path, origin: AssetOrigin::Env })
        .or_else(|| {
            let path = install.app.as_ref()?.join("assets");
            is_asset_tree(&path).then_some(Assets { path, origin: AssetOrigin::Install })
        });
    install
}

/// `shaders/` is what the engine reads most from an asset tree, and a bare `assets/` dir without it is a broken install.
fn is_asset_tree(path: &Path) -> bool {
    path.join("shaders").is_dir()
}

pub fn scan(folders: &[Folder]) -> Vec<Wallpaper> {
    let mut found: Vec<Wallpaper> = folders
        .iter()
        .flat_map(|folder| {
            let entries = std::fs::read_dir(&folder.path).into_iter().flatten().flatten();
            entries.filter_map(|entry| read_wallpaper(&entry.path(), folder.source))
        })
        .collect();
    found.sort_by_key(|wallpaper| std::cmp::Reverse(wallpaper.added));
    found
}

fn read_wallpaper(dir: &Path, source: Source) -> Option<Wallpaper> {
    let manifest_path = dir.join("project.json");
    if !manifest_path.is_file() {
        return None;
    }
    let id = dir.file_name()?.to_string_lossy().into_owned();
    let added = std::fs::metadata(dir)
        .and_then(|meta| meta.modified())
        .ok()
        .and_then(|time| time.duration_since(UNIX_EPOCH).ok())
        .map_or(0, |age| age.as_secs());

    let parsed = std::fs::read(&manifest_path)
        .map_err(anyhow::Error::from)
        .and_then(|bytes| Ok(serde_json::from_slice::<Manifest>(&bytes)?));
    let (manifest, unreadable) = match parsed {
        Ok(manifest) => (manifest, None),
        Err(error) => (Manifest::default(), Some(format!("project.json is unreadable: {error}"))),
    };

    // `preview` is Workshop content: only a bare file name beside project.json is followed.
    let preview = manifest
        .preview
        .as_deref()
        .filter(|name| Path::new(name).file_name().is_some_and(|file| file == *name))
        .map(|name| dir.join(name))
        .filter(|path| path.is_file());
    let kind = manifest.kind.trim().to_ascii_lowercase();
    let blocked = unreadable.or_else(|| blocked_reason(&kind, dir));
    let title = if manifest.title.trim().is_empty() { id.clone() } else { manifest.title };

    Some(Wallpaper {
        id,
        dir: dir.to_path_buf(),
        source,
        title,
        kind,
        preview,
        tags: manifest.tags,
        rating: manifest.contentrating,
        description: manifest.description.filter(|text| !text.trim().is_empty()),
        added,
        blocked,
    })
}

/// Mirrors the checks `wallpaper-engine simulate` makes before opening a window, so the button is honest.
fn blocked_reason(kind: &str, dir: &Path) -> Option<String> {
    let reason = match kind {
        "scene" if dir.join("scene.pkg").is_file() => return None,
        "scene" => "unpacked scenes (no scene.pkg) are not supported yet",
        "video" => "video wallpapers have no live playback yet",
        "web" => "web wallpapers are not rendered",
        "application" => "application wallpapers are Windows executables",
        "" => "project.json names no type",
        _ => "unrecognized wallpaper type",
    };
    Some(reason.to_string())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn wallpaper_dir(manifest: &str, files: &[&str]) -> tempfile::TempDir {
        let dir = tempfile::tempdir().expect("temp dir");
        std::fs::write(dir.path().join("project.json"), manifest).expect("write manifest");
        for file in files {
            std::fs::write(dir.path().join(file), b"").expect("write file");
        }
        dir
    }

    #[test]
    fn a_packaged_scene_can_be_simulated_whatever_the_case_of_its_type() {
        let dir = wallpaper_dir(r#"{"type":"Scene","title":"x","preview":"preview.gif"}"#, &["scene.pkg", "preview.gif"]);
        let wallpaper = read_wallpaper(dir.path(), Source::Workshop).expect("a wallpaper");
        assert_eq!(wallpaper.kind, "scene");
        assert_eq!(wallpaper.blocked, None);
        assert_eq!(wallpaper.preview, Some(dir.path().join("preview.gif")));
    }

    #[test]
    fn an_unpacked_scene_says_why_it_cannot_be_simulated() {
        let dir = wallpaper_dir(r#"{"type":"scene","file":"scene.json"}"#, &["scene.json"]);
        let wallpaper = read_wallpaper(dir.path(), Source::Default).expect("a wallpaper");
        assert!(wallpaper.blocked.is_some_and(|reason| reason.contains("scene.pkg")));
    }

    #[test]
    fn a_preview_outside_the_folder_is_not_followed() {
        let dir = wallpaper_dir(r#"{"type":"video","preview":"../preview.jpg"}"#, &[]);
        let wallpaper = read_wallpaper(dir.path(), Source::Workshop).expect("a wallpaper");
        assert_eq!(wallpaper.preview, None);
    }

    #[test]
    fn a_broken_manifest_is_listed_rather_than_dropped() {
        let dir = wallpaper_dir("{ not json", &[]);
        let wallpaper = read_wallpaper(dir.path(), Source::Workshop).expect("a wallpaper");
        assert!(wallpaper.blocked.is_some_and(|reason| reason.contains("unreadable")));
        assert_ne!(wallpaper.title, "");
    }
}
