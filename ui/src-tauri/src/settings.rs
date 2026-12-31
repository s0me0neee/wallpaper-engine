//! A wallpaper's own settings (`general.properties` in `project.json`), and what the user has chosen for them.
//!
//! The choices are kept beside this app's other data, never in the wallpaper's folder, which Steam puts back as it was. The
//! engine reads the same file (`--properties`).

use crate::library::{Install, Source};
use anyhow::{Context, Result, bail};
use serde::Serialize;
use serde_json::{Map, Value};
use std::path::{Path, PathBuf};

pub const FOLDER: &str = "settings";

#[derive(Serialize)]
pub struct Settings {
    /// As `project.json` has them, each with its `name`, in the order they are shown.
    published: Vec<Value>,
    /// What the user has chosen, where that is not what is published.
    chosen: Map<String, Value>,
    /// What they have chosen in Wallpaper Engine, if they have.
    elsewhere: Option<Map<String, Value>>,
}

/// The file with the choices for the wallpaper in `dir`, which must be one of the library's.
pub fn file(data: &Path, install: &Install, dir: &Path) -> Result<PathBuf> {
    let folder = install.folders.iter().find(|folder| dir.parent() == Some(folder.path.as_path()));
    let (Some(folder), Some(id)) = (folder, dir.file_name()) else { bail!("{} is not in a detected library folder", dir.display()) };
    let source = match folder.source {
        Source::Workshop => "workshop",
        Source::Default => "default",
        Source::Mine => "mine",
    };
    Ok(data.join(FOLDER).join(format!("{source}-{}.json", id.to_string_lossy())))
}

pub fn read(install: &Install, dir: &Path, file: &Path, language: &str) -> Result<Settings> {
    let published = published(dir)?;
    let language = language.to_ascii_lowercase();
    let stock = install.app.as_ref().map_or_else(Map::new, |app| stock_labels(app, &language));
    let own = localization(&published, &language);
    let mut settings = Vec::new();
    for (name, setting) in properties(&published) {
        let Some(mut setting) = setting.as_object().cloned() else { continue };
        translate(&mut setting, &own, &stock);
        setting.insert("name".to_string(), Value::String(name.clone()));
        settings.push(setting);
    }
    let place = |setting: &Map<String, Value>, key: &str| setting.get(key).and_then(Value::as_f64).unwrap_or(f64::MAX);
    settings.sort_by(|a, b| place(a, "order").total_cmp(&place(b, "order")).then(place(a, "index").total_cmp(&place(b, "index"))));

    let known = |mut values: Map<String, Value>| {
        values.retain(|name, value| settings.iter().any(|setting| setting["name"] == **name && setting.get("value") != Some(value)));
        values
    };
    let chosen = known(chosen(file)?);
    let elsewhere = install.app.as_ref().and_then(|app| elsewhere(&app.join("config.json"), dir)).map(known).filter(|values| !values.is_empty());
    Ok(Settings { published: settings.into_iter().map(Value::Object).collect(), chosen, elsewhere })
}

fn json(path: &Path) -> Result<Value> {
    let bytes = std::fs::read(path).with_context(|| format!("reading {}", path.display()))?;
    let bytes = bytes.strip_prefix(b"\xef\xbb\xbf").unwrap_or(&bytes);
    serde_json::from_slice(bytes).with_context(|| format!("reading {}", path.display()))
}

fn published(dir: &Path) -> Result<Value> {
    json(&dir.join("project.json"))
}

fn properties(project: &Value) -> Map<String, Value> {
    project.pointer("/general/properties").and_then(Value::as_object).cloned().unwrap_or_default()
}

fn chosen(file: &Path) -> Result<Map<String, Value>> {
    if !file.exists() {
        return Ok(Map::new());
    }
    Ok(json(file)?.as_object().cloned().unwrap_or_default())
}

/// Written beside it first: the engine may be reading.
pub fn save(file: &Path, values: &Map<String, Value>) -> Result<()> {
    let folder = file.parent().context("the settings have no folder")?;
    std::fs::create_dir_all(folder).with_context(|| format!("making {}", folder.display()))?;
    let fresh = file.with_extension("new");
    std::fs::write(&fresh, serde_json::to_vec_pretty(values)?).with_context(|| format!("writing {}", fresh.display()))?;
    std::fs::rename(&fresh, file).with_context(|| format!("writing {}", file.display()))
}

/// The wallpaper's own words for `language`, or else in English.
fn localization(project: &Value, language: &str) -> Map<String, Value> {
    let Some(all) = project.pointer("/general/localization").and_then(Value::as_object) else { return Map::new() };
    let pick = |wanted: &str| all.iter().find(|(name, _)| name.to_ascii_lowercase() == wanted).and_then(|(_, words)| words.as_object());
    let mut words = pick("en-us").cloned().unwrap_or_default();
    words.extend(pick(&we_language(language)).cloned().unwrap_or_default());
    words
}

/// WE's own words, for the labels its editor gives (`ui_browse_properties_scheme_color`).
fn stock_labels(app: &Path, language: &str) -> Map<String, Value> {
    let read = |language: &str| json(&app.join(format!("locale/ui_{language}.json"))).ok().and_then(|words| words.as_object().cloned());
    let mut words = read("en-us").unwrap_or_default();
    words.extend(read(&we_language(language)).unwrap_or_default());
    words
}

/// A system's name for a language, as WE has it.
fn we_language(language: &str) -> String {
    let known = |start: &str| language.starts_with(start);
    if known("zh-tw") || known("zh-hk") || known("zh-hant") {
        "zh-cht".to_string()
    } else if known("zh") {
        "zh-chs".to_string()
    } else if known("en") {
        "en-us".to_string()
    } else {
        // It comes from the window, and becomes part of a file's name.
        language.chars().filter(|letter| letter.is_ascii_alphanumeric() || *letter == '-').collect()
    }
}

fn translate(setting: &mut Map<String, Value>, own: &Map<String, Value>, stock: &Map<String, Value>) {
    let word = |value: &mut Value| {
        let found = value.as_str().and_then(|text| own.get(text).or_else(|| stock.get(text).filter(|_| text.starts_with("ui_")))).filter(|word| word.is_string());
        if let Some(found) = found.cloned() {
            *value = found;
        }
    };
    if let Some(text) = setting.get_mut("text") {
        word(text);
    }
    for option in setting.get_mut("options").and_then(Value::as_array_mut).into_iter().flatten() {
        if let Some(label) = option.get_mut("label") {
            word(label);
        }
    }
}

/// WE's `config.json` has, for each user, the values changed for a wallpaper's file on each monitor.
fn elsewhere(config: &Path, dir: &Path) -> Option<Map<String, Value>> {
    let plain = |path: &str| path.replace('\\', "/").to_lowercase();
    let folder = format!("{}/", plain(&dir.to_string_lossy()));
    let config = json(config).ok()?;
    config.as_object()?.values().find_map(|user| {
        let (_, monitors) = user.get("wproperties")?.as_object()?.iter().find(|(path, _)| plain(path).starts_with(&folder))?;
        monitors.as_object()?.values().next()?.as_object().cloned()
    })
}

/// What to offer for a setting that takes a file: a name for the kind, and endings.
pub fn wanted(dir: &Path, name: &str) -> Result<Wanted> {
    let setting = properties(&published(dir)?).remove(name).with_context(|| format!("the wallpaper has no setting `{name}`"))?;
    let text = |key: &str| setting.get(key).and_then(Value::as_str).unwrap_or_default().to_ascii_lowercase();
    match (text("type").as_str(), text("fileType").as_str()) {
        ("directory", _) => Ok(Wanted::Folder),
        ("scenetexture", _) => Ok(Wanted::File("Pictures", &["jpg", "jpeg", "png", "webp", "bmp", "gif"])),
        ("file", "video") => Ok(Wanted::File("Videos", &["webm", "mp4", "ogv", "ogg", "m4v"])),
        ("file", _) => Ok(Wanted::File("Pictures", &["jpg", "jpeg", "png", "webp", "bmp", "gif", "svg", "avif"])),
        _ => bail!("`{name}` does not take a file"),
    }
}

#[derive(Debug, PartialEq)]
pub enum Wanted {
    Folder,
    File(&'static str, &'static [&'static str]),
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::library::Folder;
    use serde_json::json;

    fn library(project: &Value) -> (tempfile::TempDir, Install, PathBuf) {
        let root = tempfile::tempdir().expect("a folder");
        let (items, app) = (root.path().join("431960"), root.path().join("we"));
        let dir = items.join("77");
        std::fs::create_dir_all(&dir).expect("made");
        std::fs::create_dir_all(app.join("locale")).expect("made");
        std::fs::write(dir.join("project.json"), project.to_string()).expect("written");
        std::fs::write(app.join("locale/ui_en-us.json"), r#"{"ui_x":"Scheme color"}"#).expect("written");
        let install = Install { app: Some(app), folders: vec![Folder { path: items, source: Source::Workshop }], ..Install::default() };
        (root, install, dir)
    }

    #[test]
    fn settings_come_in_order_with_their_words_and_what_was_chosen() {
        let project = json!({"general": {
            "localization": {"en-us": {"k": "Size"}, "zh-chs": {"k": "大小"}},
            "properties": {"b": {"order": 2, "text": "ui_x", "value": 1}, "a": {"order": 1.5, "text": "k", "value": 3}}}});
        let (root, install, dir) = library(&project);
        let file = file(root.path(), &install, &dir).expect("a library folder");
        assert!(file.ends_with("settings/workshop-77.json"));
        save(&file, json!({"a": 4, "b": 1, "gone": 2}).as_object().expect("an object")).expect("saved");
        let config = json!({"?x": 1, "me": {"wproperties": {format!("{}/scene.pkg", dir.to_string_lossy().replace('\\', "/").to_uppercase()): {"Monitor0": {"b": 9, "volume": 50}}}}});
        std::fs::write(root.path().join("we/config.json"), config.to_string()).expect("written");

        let read = read(&install, &dir, &file, "zh-CN").expect("read");
        let words: Vec<_> = read.published.iter().map(|setting| (setting["name"].as_str(), setting["text"].as_str())).collect();
        assert_eq!(words, [(Some("a"), Some("大小")), (Some("b"), Some("Scheme color"))]);
        assert_eq!(Value::Object(read.chosen), json!({"a": 4}));
        assert_eq!(read.elsewhere.map(Value::Object), Some(json!({"b": 9})));
    }

    #[test]
    fn only_a_librarys_wallpapers_have_settings() {
        let (root, install, _) = library(&json!({}));
        assert!(file(root.path(), &install, Path::new("C:/elsewhere/77")).is_err());
    }

    #[test]
    fn only_a_setting_that_takes_a_file_opens_a_dialog() {
        let project = json!({"general": {"properties": {"v": {"type": "file", "fileType": "video"}, "d": {"type": "directory"}, "s": {"type": "slider"}}}});
        let (_root, _, dir) = library(&project);
        assert!(matches!(wanted(&dir, "v"), Ok(Wanted::File("Videos", _))));
        assert_eq!(wanted(&dir, "d").expect("a folder"), Wanted::Folder);
        assert!(wanted(&dir, "s").is_err() && wanted(&dir, "none").is_err());
    }
}
