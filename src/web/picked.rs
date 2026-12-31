//! Files of the user's own for a page: an image for the background, or a folder of them.
//!
//! WE's pages are read from `file:` and build `'file:///' + value` out of a setting. Ours may not read files, so what is picked is
//! linked into a folder of its own, one for each wallpaper and with nothing else in it, which the page reaches under a second
//! address; `host.js` puts that in the place of `file:///picked/`. Nor does a page learn where on the disk a file was, which
//! usually has the user's name in it.

use crate::settings;
use anyhow::{Context, Result};
use serde_json::{Map, Value};
use std::collections::hash_map::DefaultHasher;
use std::collections::{BTreeMap, HashSet};
use std::hash::{Hash, Hasher};
use std::path::{Path, PathBuf};

/// What a page can show, of all there may be in a folder.
const SHOWN: [&str; 13] = ["jpg", "jpeg", "png", "gif", "webp", "bmp", "svg", "avif", "webm", "mp4", "ogv", "ogg", "m4v"];
/// More than anyone leafs through.
const MOST: usize = 5000;

pub struct Picked {
    /// Where the links are.
    pub folder: PathBuf,
}

/// The files of each folder that was picked, by the setting it was picked for, as the page is told of them.
pub type Folders = BTreeMap<String, Vec<String>>;

impl Picked {
    pub fn new(folder: PathBuf) -> Result<Self> {
        std::fs::create_dir_all(&folder).with_context(|| format!("making {}", folder.display()))?;
        Ok(Picked { folder })
    }

    /// Have the page's settings name the links, and drop the links nothing names any more.
    pub fn share(&self, settings: &mut Map<String, Value>) -> Folders {
        let mut kept = HashSet::new();
        let mut folders = Folders::new();
        for (name, setting) in settings.iter_mut() {
            let value = if let Some(file) = settings::picked(setting, &["file"]) {
                self.link(file, &mut kept).unwrap_or_else(|| {
                    println!("  {name}: {} cannot be read", file.display());
                    String::new()
                })
            } else if let Some(folder) = settings::picked(setting, &["directory"]) {
                let files = files(folder).iter().filter_map(|file| self.link(file, &mut kept)).collect();
                folders.insert(name.clone(), files);
                "picked".to_string()
            } else {
                continue;
            };
            setting["value"] = Value::String(value);
        }
        for link in std::fs::read_dir(&self.folder).into_iter().flatten().flatten() {
            if !kept.contains(&link.file_name().to_string_lossy().into_owned()) {
                // One the page is showing stays until the next time.
                let _ = std::fs::remove_file(link.path());
            }
        }
        folders
    }

    /// `picked/<name>`, percent-encoded as WE has it, for pages put it into `url()` without quotes.
    fn link(&self, file: &Path, kept: &mut HashSet<String>) -> Option<String> {
        let about = std::fs::metadata(file).ok().filter(std::fs::Metadata::is_file)?;
        let mut hasher = DefaultHasher::new();
        (file, about.len(), about.modified().ok()).hash(&mut hasher);
        let name = format!("{:016x}-{}", hasher.finish(), file.file_name()?.to_string_lossy());
        let link = self.folder.join(&name);
        // On another disk it takes a copy.
        if !link.exists() && std::fs::hard_link(file, &link).is_err() {
            std::fs::copy(file, &link).ok()?;
        }
        let address = format!("picked/{}", super::encoded(&name));
        kept.insert(name);
        Some(address)
    }
}

fn files(folder: &Path) -> Vec<PathBuf> {
    let shown = |path: &Path| path.extension().is_some_and(|kind| SHOWN.contains(&kind.to_string_lossy().to_ascii_lowercase().as_str()));
    let entries = std::fs::read_dir(folder).into_iter().flatten().flatten().map(|entry| entry.path());
    let mut files: Vec<PathBuf> = entries.filter(|path| shown(path)).take(MOST).collect();
    files.sort();
    files
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn a_page_is_told_of_links_and_not_of_the_users_folders() {
        let (mine, links) = (tempfile::tempdir().expect("a folder"), tempfile::tempdir().expect("a folder"));
        for name in ["my cat (1).png", "b.jpg", "notes.txt"] {
            std::fs::write(mine.path().join(name), name).expect("written");
        }
        let picked = Picked::new(links.path().join("w1")).expect("made");
        let choose = |file: &Path| {
            let settings = json!({"bg": {"type": "file", "value": file.to_string_lossy()}, "all": {"type": "directory", "value": mine.path().to_string_lossy()}, "gone": {"type": "file", "value": "C:/no.png"}});
            settings.as_object().expect("an object").clone()
        };
        let mut settings = choose(&mine.path().join("my cat (1).png"));
        let folders = picked.share(&mut settings);
        let value = settings["bg"]["value"].as_str().expect("text");
        assert!(value.starts_with("picked/") && value.ends_with("-my%20cat%20%281%29.png"), "{value}");
        assert_eq!((settings["gone"]["value"].as_str(), folders["all"].len()), (Some(""), 2));
        assert!(!settings["all"]["value"].to_string().contains("Temp"));

        // What is not picked any more is not there any more, and the user's own files are.
        let mut settings = choose(&mine.path().join("b.jpg"));
        settings.remove("all");
        picked.share(&mut settings);
        assert_eq!(std::fs::read_dir(&picked.folder).expect("there").count(), 1);
        assert_eq!(std::fs::read_dir(mine.path()).expect("there").count(), 3);
    }
}
