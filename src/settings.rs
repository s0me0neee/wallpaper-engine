//! What the user has chosen for a wallpaper, over what `project.json` publishes (`general.properties`).
//!
//! It is a file of `{"name": value}` that whoever started us writes, and may write again while the wallpaper plays: a web page is
//! told of what changed, as WE does. A scene is built around its settings, and is started anew instead (plan.md §4.55).

use anyhow::{Context, Result};
use serde_json::{Map, Value};
use std::path::{Path, PathBuf};
use std::time::SystemTime;

/// The file, and what it was when last read.
pub struct Chosen {
    path: PathBuf,
    stamp: Option<(SystemTime, u64)>,
}

impl Chosen {
    /// What is in it now, which is nothing while there is no such file.
    pub fn open(path: &Path) -> Result<(Self, Map<String, Value>)> {
        let mut chosen = Chosen { path: path.to_path_buf(), stamp: None };
        chosen.stamp = chosen.now();
        let values = chosen.read()?;
        Ok((chosen, values))
    }

    /// What is in it, when that is new.
    pub fn changed(&mut self) -> Option<Result<Map<String, Value>>> {
        let now = self.now();
        (now != self.stamp).then(|| {
            self.stamp = now;
            self.read()
        })
    }

    fn now(&self) -> Option<(SystemTime, u64)> {
        let file = std::fs::metadata(&self.path).ok()?;
        Some((file.modified().ok()?, file.len()))
    }

    fn read(&self) -> Result<Map<String, Value>> {
        match std::fs::read(&self.path) {
            Ok(bytes) => serde_json::from_slice(&bytes).with_context(|| format!("reading the settings in {}", self.path.display())),
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => Ok(Map::new()),
            Err(error) => Err(error).with_context(|| format!("reading {}", self.path.display())),
        }
    }
}

/// `published`, with what the user has chosen in place of the values there. A choice for no setting there is, or one its
/// control could not have made, is passed over: a wallpaper changes with its updates, and the file does not.
pub fn over(published: &Map<String, Value>, chosen: &Map<String, Value>) -> Map<String, Value> {
    let mut settings = published.clone();
    for (name, value) in chosen {
        if let Some(setting) = settings.get_mut(name).and_then(Value::as_object_mut)
            && fits(setting, value)
        {
            setting.insert("value".to_string(), value.clone());
        }
    }
    settings
}

fn fits(setting: &Map<String, Value>, value: &Value) -> bool {
    match kind(setting).as_str() {
        "bool" => value.is_boolean(),
        "slider" => value.is_number(),
        "combo" => value.is_string() || value.is_number() || value.is_boolean(),
        "color" | "textinput" | "file" | "directory" | "scenetexture" => value.is_string(),
        _ => false,
    }
}

pub fn kind(setting: &Map<String, Value>) -> String {
    setting.get("type").and_then(Value::as_str).unwrap_or_default().to_ascii_lowercase()
}

/// The file or folder chosen for a setting of one of `kinds`.
pub fn picked<'a>(setting: &'a Value, kinds: &[&str]) -> Option<&'a Path> {
    let setting = setting.as_object()?;
    let path = setting.get("value")?.as_str().filter(|path| !path.is_empty())?;
    kinds.contains(&kind(setting).as_str()).then(|| Path::new(path))
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn map(value: &Value) -> Map<String, Value> {
        value.as_object().expect("an object").clone()
    }

    #[test]
    fn a_choice_replaces_the_value_and_nothing_else() {
        let published = map(&json!({"size": {"type": "slider", "value": 1, "max": 5}, "on": {"type": "bool", "value": true}, "line": {"type": "text"}}));
        let settings = over(&published, &map(&json!({"size": 2.5, "on": "yes", "gone": 1, "line": "x"})));
        assert_eq!(settings["size"], json!({"type": "slider", "value": 2.5, "max": 5}));
        assert_eq!((&settings["on"], &settings["line"], settings.len()), (&published["on"], &published["line"], 3));
    }

    #[test]
    fn a_file_is_read_again_only_when_it_changed() {
        let dir = tempfile::tempdir().expect("a folder");
        let path = dir.path().join("chosen.json");
        let (mut chosen, values) = Chosen::open(&path).expect("no file is no choice");
        assert!(values.is_empty() && chosen.changed().is_none());
        std::fs::write(&path, r#"{"a":true}"#).expect("written");
        assert_eq!(chosen.changed().expect("changed").expect("read"), map(&json!({"a": true})));
        assert!(chosen.changed().is_none());
        std::fs::remove_file(&path).expect("removed");
        assert!(chosen.changed().expect("changed").expect("read").is_empty());
    }
}
