//! Simplex noise, in one dimension as in Stefan Gustavson's public-domain `simplexnoise1234`.
//!
//! Wallpaper Engine steers a `turbulentvelocityrandom` by it, and by the same table: a system launching straight up at
//! 60 units/s was recorded there, and the angle its particles had left at, read off their places, is this times π to
//! within what the picture resolves (peaks of 113°, 35°, 51°, -49° against 114°, 34°, 51°, -49°).
//!
//! Its `turbulence` is a field of the same noise in three dimensions, with the twelve edges of a cube for slopes and a slip
//! in one corner (`noise3`). Read off the paths of some 1500 recorded particles.

use glam::Vec3;

/// Ken Perlin's permutation of 0..256.
const PERM: [u8; 256] = [
    151, 160, 137, 91, 90, 15, 131, 13, 201, 95, 96, 53, 194, 233, 7, 225, 140, 36, 103, 30, 69, 142, 8, 99, 37, 240, 21, 10, 23,
    190, 6, 148, 247, 120, 234, 75, 0, 26, 197, 62, 94, 252, 219, 203, 117, 35, 11, 32, 57, 177, 33, 88, 237, 149, 56, 87, 174, 20,
    125, 136, 171, 168, 68, 175, 74, 165, 71, 134, 139, 48, 27, 166, 77, 146, 158, 231, 83, 111, 229, 122, 60, 211, 133, 230, 220,
    105, 92, 41, 55, 46, 245, 40, 244, 102, 143, 54, 65, 25, 63, 161, 1, 216, 80, 73, 209, 76, 132, 187, 208, 89, 18, 169, 200, 196,
    135, 130, 116, 188, 159, 86, 164, 100, 109, 198, 173, 186, 3, 64, 52, 217, 226, 250, 124, 123, 5, 202, 38, 147, 118, 126, 255,
    82, 85, 212, 207, 206, 59, 227, 47, 16, 58, 17, 182, 189, 28, 42, 223, 183, 170, 213, 119, 248, 152, 2, 44, 154, 163, 70, 221,
    153, 101, 155, 167, 43, 172, 9, 129, 22, 39, 253, 19, 98, 108, 110, 79, 113, 224, 232, 178, 185, 112, 104, 218, 246, 97, 228,
    251, 34, 242, 193, 238, 210, 144, 12, 191, 179, 162, 241, 81, 51, 145, 235, 249, 14, 239, 107, 49, 192, 214, 31, 181, 199, 106,
    157, 184, 84, 204, 176, 115, 121, 50, 45, 127, 4, 150, 254, 138, 236, 205, 93, 222, 114, 67, 29, 24, 72, 243, 141, 128, 195, 78,
    66, 215, 61, 156, 180,
];

/// The noise at `x`, within ±1 and zero at every whole number.
pub fn noise1(x: f32) -> f32 {
    let cell = x.floor();
    let near = x - cell;
    let from = |corner: i32, off: f32| {
        let hash = PERM[corner.rem_euclid(256) as usize];
        let slope = f32::from(1 + (hash & 7)) * if hash & 8 == 0 { 1.0 } else { -1.0 };
        (1.0 - off * off).powi(4) * slope * off
    };
    #[expect(clippy::cast_possible_truncation, reason = "a time in seconds, times a rate")]
    let cell = cell as i32;
    0.395 * (from(cell, near) + from(cell.wrapping_add(1), near - 1.0))
}

/// The edges of a cube, one of which each corner slopes along.
const EDGES: [Vec3; 12] = [
    Vec3::new(1.0, 1.0, 0.0),
    Vec3::new(-1.0, 1.0, 0.0),
    Vec3::new(1.0, -1.0, 0.0),
    Vec3::new(-1.0, -1.0, 0.0),
    Vec3::new(1.0, 0.0, 1.0),
    Vec3::new(-1.0, 0.0, 1.0),
    Vec3::new(1.0, 0.0, -1.0),
    Vec3::new(-1.0, 0.0, -1.0),
    Vec3::new(0.0, 1.0, 1.0),
    Vec3::new(0.0, -1.0, 1.0),
    Vec3::new(0.0, 1.0, -1.0),
    Vec3::new(0.0, -1.0, -1.0),
];

/// The noise at a point of space, within ±1.
///
/// WE looks the far corner of a cell up as (1, 1, 0) where the noise has (1, 1, 1). A sixth of the cell leans on that corner
/// most, and there a particle would leave quite another way.
fn noise3(at: Vec3) -> f32 {
    let cell = (at + at.element_sum() / 3.0).floor();
    let near = at - (cell - cell.element_sum() / 6.0);
    let (xy, yz, xz) = (near.x >= near.y, near.y >= near.z, near.x >= near.z);
    // From the near corner to the far one along the longest side first.
    let first = [xy && xz, !xy && yz, !(xy && xz || !xy && yz)];
    let second = [xy || xz, !xy || yz, !(xz && yz)];
    #[expect(clippy::cast_possible_truncation, reason = "wrapped into the table")]
    let index = |along: f32, step: bool, inner: u8| PERM[((along as i32 + i32::from(step)).rem_euclid(256) as usize + usize::from(inner)) % 256];
    let from = |step: [bool; 3], depth: bool, shift: f32| {
        let off = near - Vec3::from(step.map(|step| f32::from(u8::from(step)))) + shift;
        let hash = index(cell.x, step[0], index(cell.y, step[1], index(cell.z, depth, 0)));
        (0.6 - off.length_squared()).max(0.0).powi(4) * EDGES[usize::from(hash % 12)].dot(off)
    };
    let sum = from([false; 3], false, 0.0) + from(first, first[2], 1.0 / 6.0) + from(second, second[2], 1.0 / 3.0) + from([true; 3], false, 0.5);
    32.0 * sum
}

/// Which way, and how hard, `turbulence` pushes at a point: a noise for each axis, the same one with the axes taken in turn.
pub fn flow(at: Vec3) -> Vec3 {
    Vec3::new(noise3(at), noise3(Vec3::new(at.z, at.x, at.y)), noise3(Vec3::new(at.y, at.z, at.x)))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_value_of_the_table_is_there_once() {
        let mut seen = PERM.to_vec();
        seen.sort_unstable();
        assert!(seen.iter().copied().eq(0..=255));
    }

    /// The turns of WE's launch over its first four seconds, in degrees off straight up.
    #[test]
    fn it_turns_where_wallpaper_engine_does() {
        for (at, turned) in [(0.30, 113.0), (1.52, 35.4), (2.67, 51.4), (3.24, -49.0), (3.74, 33.2)] {
            let ours = noise1(at) * 180.0;
            assert!((ours - turned).abs() < 4.0, "{ours} at {at}, not {turned}");
        }
        assert!([0.0, 1.0, 7.0, 255.0, 256.0, 1000.0].into_iter().all(|whole| noise1(whole).abs() < 1e-6));
    }

    /// Values of the noise that the recorded paths were fitted with.
    #[test]
    fn the_flow_has_the_slip_of_wallpaper_engine() {
        for (at, seen) in [((0.3, 0.2, 0.1), 0.7472), ((-1.7, 2.4, 0.6), -0.2765), ((5.25, -3.5, -0.75), 0.3974), ((300.1, -40.6, 12.3), 0.466)] {
            let ours = noise3(at.into());
            assert!((ours - seen).abs() < 1e-3, "{ours} at {at:?}, not {seen}");
        }
    }
}
