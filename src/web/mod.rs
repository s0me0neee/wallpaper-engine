//! Web wallpapers: a page, shown by the browser the system has, with what Wallpaper Engine adds to it (`host.js`).
//!
//! What a page is given, and when, was read off Wallpaper Engine with two pages that wrote down everything they were told
//! (plan.md §4.53). The browser is `WebView2` so far, which Windows brings along (`view`).

use crate::desktop;
use crate::export::Resolution;
use crate::project::{self, Project};
use crate::settings;
use anyhow::{Context, Result};
use serde_json::{Map, Value, json};
mod picked;
#[cfg(windows)]
mod runtime;
#[cfg(windows)]
mod view;

const HOST: &str = include_str!("host.js");

/// How to show a page.
pub struct Settings {
    /// What the page is told its frame rate should be; nothing holds it to that, in WE either.
    pub fps: Option<f32>,
    /// The window's size, in place of the display's.
    pub resolution: Option<Resolution>,
    /// From 0 to 1.
    pub volume: f32,
    /// Set to be the desktop background, not a window.
    pub background: Option<desktop::Settings>,
    /// What the user has chosen for the page, and the file that is from.
    pub chosen: Option<(settings::Chosen, Map<String, Value>)>,
}

#[cfg(windows)]
pub fn run(project: &Project, settings: Settings) -> Result<()> {
    view::run(project, settings)
}

#[cfg(not(windows))]
pub fn run(_: &Project, _: Settings) -> Result<()> {
    anyhow::bail!("web wallpapers play on Windows only so far")
}

/// Where a wallpaper's files are, for its page. Each has a place of its own, so that none reads what another has stored.
/// `localhost` is trusted as `https` is, and may still load what is only there as `http`.
fn origin(project: &Project) -> String {
    let name = std::path::absolute(&project.root).unwrap_or_else(|_| project.root.clone());
    let name = name.file_name().map_or_else(String::new, |name| name.to_string_lossy().to_ascii_lowercase());
    let label: String = name.chars().take(50).map(|c| if c.is_ascii_alphanumeric() { c } else { '-' }).collect();
    format!("w{label}w.wallpaper.localhost")
}

/// The page's address.
fn address(project: &Project) -> Result<String> {
    let entry = project::require_entry(project)?;
    let inside = entry.strip_prefix(&project.root).context("the page is not in the wallpaper's folder")?;
    let mut address = format!("http://{}", origin(project));
    for part in inside.components() {
        address.push('/');
        address.push_str(&encoded(&part.as_os_str().to_string_lossy()));
    }
    Ok(address)
}

/// `part` of an address, percent-encoded.
fn encoded(part: &str) -> String {
    let mut encoded = String::new();
    for byte in part.bytes() {
        if byte.is_ascii_alphanumeric() || b"-._~".contains(&byte) {
            encoded.push(char::from(byte));
        } else {
            encoded.extend(format!("%{byte:02X}").chars());
        }
    }
    encoded
}

/// Where the files are that the user picked for the page (`picked`).
fn picked_origin(project: &Project) -> String {
    format!("p{}", origin(project))
}

/// What runs in the page before its own scripts.
fn script(properties: &Map<String, Value>, (folders, at): (&picked::Folders, &str), fps: f32, volume: f32) -> String {
    let host = json!({ "properties": properties, "folders": folders, "picked": format!("http://{at}/"), "fps": fps.round(), "volume": volume });
    format!("(() => {{ const HOST = {host};\n{HOST}}})();")
}

/// A scene script's news as a page is told it: `Playback` for `mediaPlaybackChanged`, and colours as `#C82727`. A
/// `cover` is a PNG in the event itself.
fn news(handler: &str, mut event: Value, cover: Option<&image::RgbaImage>) -> Option<Value> {
    let kind = handler.strip_prefix("media")?.strip_suffix("Changed")?;
    if let Some(fields) = event.as_object_mut() {
        for value in fields.values_mut() {
            if let Some([r, g, b]) = value.as_array().and_then(|colour| <&[Value; 3]>::try_from(colour.as_slice()).ok()) {
                #[expect(clippy::cast_possible_truncation, clippy::cast_sign_loss, reason = "a channel of 0 to 1")]
                let [r, g, b] = [r, g, b].map(|channel| (channel.as_f64().unwrap_or(0.0) * 255.0).round() as u8);
                *value = json!(format!("#{r:02X}{g:02X}{b:02X}"));
            }
        }
        if fields.remove("hasThumbnail").is_some() {
            fields.insert("thumbnail".to_string(), json!(format!("data:image/png;base64,{}", cover.map_or_else(String::new, png))));
        }
    }
    Some(json!({ "media": kind, "event": event }))
}

fn png(image: &image::RgbaImage) -> String {
    use base64::Engine;
    let mut bytes = std::io::Cursor::new(Vec::new());
    // Writing to memory does not fail; without a picture the page has none to show.
    let _ = image.write_to(&mut bytes, image::ImageFormat::Png);
    base64::engine::general_purpose::STANDARD.encode(bytes.into_inner())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn wallpaper(file: &str) -> (tempfile::TempDir, Project) {
        let dir = tempfile::tempdir().expect("a folder");
        let path = dir.path().join(file);
        std::fs::create_dir_all(path.parent().expect("a parent")).expect("a folder");
        std::fs::write(path, "").expect("a page");
        std::fs::write(dir.path().join("project.json"), json!({ "type": "web", "file": file }).to_string()).expect("a manifest");
        let project = project::load(dir.path()).expect("a project");
        (dir, project)
    }

    #[test]
    fn a_page_is_found_whatever_its_name() {
        let (_dir, project) = wallpaper("my page/主页 #1.html");
        let address = address(&project).expect("an address");
        assert!(address.starts_with("http://w") && address.ends_with(".localhost/my%20page/%E4%B8%BB%E9%A1%B5%20%231.html"), "{address}");
    }

    /// What WE sent for a cover of these colours, and for a song without one.
    #[test]
    fn a_page_is_told_colours_as_css_has_them() {
        let red = 39.0_f32 / 255.0;
        let event = json!({ "hasThumbnail": true, "primaryColor": [200.0_f32 / 255.0, red, red], "textColor": [0.0, 0.0, 0.0] });
        let told = news("mediaThumbnailChanged", event.clone(), Some(&image::RgbaImage::new(1, 1))).expect("news");
        assert_eq!((&told["media"], &told["event"]["primaryColor"], &told["event"]["textColor"]), (&json!("Thumbnail"), &json!("#C82727"), &json!("#000000")));
        assert!(told["event"]["thumbnail"].as_str().is_some_and(|url| url.starts_with("data:image/png;base64,iVBORw0KGgo")));
        assert_eq!(news("mediaThumbnailChanged", event, None).expect("news")["event"]["thumbnail"], json!("data:image/png;base64,"));
        assert_eq!(news("mediaPlaybackChanged", json!({ "state": 2 }), None), Some(json!({ "media": "Playback", "event": { "state": 2 } })));
    }
}
