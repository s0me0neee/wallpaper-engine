//! Finding Wallpaper Engine on disk: its install, its stock assets, and every wallpaper it would list.

use serde::{Deserialize, Serialize};
use std::collections::{HashMap, HashSet};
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
    /// The Steam account signed in, or last to be. Steam keeps every account's Workshop items in one folder.
    #[serde(skip)]
    pub account: Option<u32>,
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
    /// Only other Steam accounts on this computer subscribed to it, so WE does not list it for this one.
    pub foreign: bool,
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
    file: Option<String>,
    #[serde(default)]
    preview: Option<String>,
    #[serde(default)]
    tags: Vec<String>,
    /// `Asset` for a building block of the editor's, which WE does not list; absent for nearly every wallpaper.
    #[serde(default)]
    category: Option<String>,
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
            install.account = std::fs::read_to_string(steam.path().join("config/loginusers.vdf"))
                .ok()
                .and_then(|users| signed_in(&users));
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

/// Every wallpaper WE would list for some account on this computer, newest first; `Wallpaper::foreign` marks those it
/// would not list for the one signed in.
pub fn scan(install: &Install) -> Vec<Wallpaper> {
    let mut found = Vec::new();
    for folder in &install.folders {
        let (mut foreign, mut hidden) = (HashSet::new(), HashSet::new());
        match (folder.source, install.account) {
            (Source::Workshop, Some(account)) => foreign = foreign_items(&folder.path, account),
            (Source::Default, _) => hidden = hidden_defaults(&folder.path),
            _ => {}
        }
        let entries = std::fs::read_dir(&folder.path).into_iter().flatten().flatten();
        found.extend(entries.filter_map(|entry| read_wallpaper(&entry.path(), folder.source)).filter_map(|wallpaper| {
            let foreign = foreign.contains(&wallpaper.id);
            (!hidden.contains(&wallpaper.id)).then_some(Wallpaper { foreign, ..wallpaper })
        }));
    }
    found.sort_by_key(|wallpaper: &Wallpaper| std::cmp::Reverse(wallpaper.added));
    found
}

/// The items under `workshop` that only another account than `account` subscribed to, from the manifest Steam keeps
/// two folders up. An item it says nothing about is not among them.
fn foreign_items(workshop: &Path, account: u32) -> HashSet<String> {
    let manifest = workshop
        .ancestors()
        .nth(2)
        .and_then(|root| std::fs::read_to_string(root.join(format!("appworkshop_{WALLPAPER_ENGINE_APP_ID}.acf"))).ok())
        .unwrap_or_default();
    vdf_values(&manifest)
        .into_iter()
        .filter_map(|(path, value)| match path.as_slice() {
            [_, details, id, key] if details == "WorkshopItemDetails" && key.eq_ignore_ascii_case("subscribedby") => {
                // One account, or several between commas.
                let subscribers: Vec<u32> = value.split(',').filter_map(|id| id.trim().parse().ok()).collect();
                (!subscribers.is_empty() && !subscribers.contains(&account)).then(|| id.clone())
            }
            _ => None,
        })
        .collect()
}

/// The wallpapers shipped with WE that its user has hidden: it notes `"beach": false` in a file beside them.
fn hidden_defaults(folder: &Path) -> HashSet<String> {
    let visible: HashMap<String, bool> = std::fs::read(folder.join("visibility.json"))
        .ok()
        .and_then(|bytes| serde_json::from_slice(&bytes).ok())
        .unwrap_or_default();
    visible.into_iter().filter(|(_, visible)| !visible).map(|(name, _)| name).collect()
}

/// The account id of the user `loginusers.vdf` marks as most recent, or failing a mark, of the latest to sign in.
fn signed_in(loginusers: &str) -> Option<u32> {
    let mut users: HashMap<u64, (bool, u64)> = HashMap::new();
    for (path, value) in vdf_values(loginusers) {
        let [_, id, key] = path.as_slice() else { continue };
        let Ok(id) = id.parse() else { continue };
        let user = users.entry(id).or_default();
        if key.eq_ignore_ascii_case("mostrecent") {
            user.0 = value == "1";
        } else if key.eq_ignore_ascii_case("timestamp") {
            user.1 = value.parse().unwrap_or_default();
        }
    }
    let (id, _) = users.into_iter().max_by_key(|&(_, rank)| rank)?;
    // The low half of a 64-bit Steam ID is the account; the rest says what kind it is.
    u32::try_from(id & u64::from(u32::MAX)).ok()
}

/// Every value of a Steam text file with the keys leading to it, outermost first.
fn vdf_values(text: &str) -> Vec<(Vec<String>, String)> {
    let mut values = Vec::new();
    let mut path: Vec<String> = Vec::new();
    let mut key: Option<String> = None;
    let mut chars = text.chars();
    while let Some(next) = chars.next() {
        match next {
            '"' => {
                let mut token = String::new();
                while let Some(inner) = chars.next().filter(|&inner| inner != '"') {
                    token.extend(if inner == '\\' { chars.next() } else { Some(inner) });
                }
                if let Some(key) = key.take() {
                    values.push((path.iter().cloned().chain([key]).collect(), token));
                } else {
                    key = Some(token);
                }
            }
            '{' => path.extend(key.take()),
            '}' => {
                path.pop();
            }
            _ => {}
        }
    }
    values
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
    if manifest.category.as_deref().is_some_and(|category| category.eq_ignore_ascii_case("asset")) {
        return None;
    }

    // `preview` is Workshop content: only a bare file name beside project.json is followed.
    let preview = manifest
        .preview
        .as_deref()
        .filter(|name| Path::new(name).file_name().is_some_and(|file| file == *name))
        .map(|name| dir.join(name))
        .filter(|path| path.is_file());
    let kind = manifest.kind.trim().to_ascii_lowercase();
    let blocked = unreadable.or_else(|| blocked_reason(&kind, dir, manifest.file.as_deref()));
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
        foreign: false,
        blocked,
    })
}

/// Mirrors the checks `wallpaper-engine simulate` makes before opening a window, so the button is honest.
fn blocked_reason(kind: &str, dir: &Path, file: Option<&str>) -> Option<String> {
    let reason = match kind {
        "scene" if dir.join("scene.pkg").is_file() => return None,
        "scene" => "unpacked scenes (no scene.pkg) are not supported yet",
        "video" if file.is_some_and(|file| dir.join(file).is_file()) => return None,
        "video" => "its video file is missing",
        "web" if !cfg!(windows) => "web wallpapers play on Windows only so far",
        "web" if file.is_some_and(|file| dir.join(file).is_file()) => return None,
        "web" => "its page is missing",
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
    #[cfg(windows)]
    fn a_page_can_be_simulated_while_it_is_there() {
        let blocked = |files: &[&str]| {
            read_wallpaper(wallpaper_dir(r#"{"type":"web","file":"index.html"}"#, files).path(), Source::Workshop).expect("a wallpaper").blocked
        };
        assert_eq!(blocked(&["index.html"]), None);
        assert!(blocked(&[]).is_some_and(|reason| reason.contains("missing")));
    }

    #[test]
    fn a_video_can_be_simulated_while_its_file_is_there() {
        let manifest = r#"{"type":"video","file":"loop.mp4"}"#;
        let blocked = |files: &[&str]| read_wallpaper(wallpaper_dir(manifest, files).path(), Source::Workshop).expect("a wallpaper").blocked;
        assert_eq!(blocked(&["loop.mp4"]), None);
        assert!(blocked(&[]).is_some_and(|reason| reason.contains("missing")));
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

    #[test]
    fn an_editor_asset_is_not_a_wallpaper() {
        let dir = wallpaper_dir(r#"{"category":"Asset","file":"x.json","title":"x"}"#, &[]);
        assert!(read_wallpaper(dir.path(), Source::Workshop).is_none());
    }

    #[test]
    fn the_signed_in_account_is_the_marked_one_or_else_the_latest() {
        let user = |id: &str, rest: &str| format!("\"{id}\" {{ \"PersonaName\" \"a \\\" {{ b\" {rest} }}\n");
        let marked = [
            user("76561197960265729", r#""MostRecent" "1" "Timestamp" "5""#),
            user("76561197960265730", r#""MostRecent" "0" "Timestamp" "9""#),
        ];
        assert_eq!(signed_in(&format!("\"users\" {{ {} }}", marked.concat())), Some(1));
        let unmarked = [
            user("76561197960265729", r#""timestamp" "5""#),
            user("76561197960265730", r#""timestamp" "9""#),
        ];
        assert_eq!(signed_in(&format!("\"users\" {{ {} }}", unmarked.concat())), Some(2));
        assert_eq!(signed_in(""), None);
    }

    #[test]
    fn hidden_defaults_are_left_out_and_other_accounts_items_marked() {
        let root = tempfile::tempdir().expect("temp dir");
        let project = |dir: PathBuf| {
            std::fs::create_dir_all(&dir).expect("create dir");
            std::fs::write(dir.join("project.json"), r#"{"type":"video"}"#).expect("write manifest");
        };
        let (workshop, defaults) = (root.path().join("content/431960"), root.path().join("defaultprojects"));
        for id in ["10", "11", "12", "14"] {
            project(workshop.join(id));
        }
        for name in ["beach", "retro"] {
            project(defaults.join(name));
        }
        // 12 is not in the manifest, and 13 is not on disk.
        let manifest = r#""AppWorkshop" { "appid" "431960" "WorkshopItemDetails" {
            "10" { "manifest" "1" "subscribedby" "1" } "11" { "subscribedby" "2" } "13" { "subscribedby" "2" }
            "14" { "subscribedby" "2,1" } } }"#;
        std::fs::write(root.path().join("appworkshop_431960.acf"), manifest).expect("write manifest");
        std::fs::write(defaults.join("visibility.json"), r#"{"beach": false, "retro": true}"#).expect("write visibility");

        let folders = vec![
            Folder { path: workshop, source: Source::Workshop },
            Folder { path: defaults, source: Source::Default },
        ];
        let listed = |account: Option<u32>| {
            let install = Install { folders: folders.clone(), account, ..Install::default() };
            let mark = |wallpaper: Wallpaper| wallpaper.id + if wallpaper.foreign { "*" } else { "" };
            let mut ids: Vec<String> = scan(&install).into_iter().map(mark).collect();
            ids.sort();
            ids.join(" ")
        };
        assert_eq!(listed(Some(1)), "10 11* 12 14 retro");
        assert_eq!(listed(None), "10 11 12 14 retro", "with nobody known to be signed in, nothing is foreign");
    }
}
