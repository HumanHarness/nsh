//! The pointers NSH draws itself: a [`Cursor`]'s shape filled with a
//! color (`cursorColor`), which no system draws. One set of outlines
//! serves every platform, as pixels or as an SVG.

use crate::{Color, Cursor};

/// The outline around the fill, which keeps the pointer readable on a
/// background of its own color.
const EDGE: Color = Color(0x1b1b_1fff);
/// The outline's width (points), half of it outside the shape.
const EDGE_WIDTH: f32 = 1.5;

/// Arrows to both sides, around the hot spot.
const BOTH_WAYS: [(f32, f32); 10] = [
    (-12.0, 0.0),
    (-5.0, -7.0),
    (-5.0, -3.0),
    (5.0, -3.0),
    (5.0, -7.0),
    (12.0, 0.0),
    (5.0, 7.0),
    (5.0, 3.0),
    (-5.0, 3.0),
    (-5.0, 7.0),
];

/// The arrow, its tip on the hot spot.
const ARROW: [(f32, f32); 7] = [
    (0.0, 0.0),
    (0.0, 16.5),
    (3.8, 12.9),
    (6.6, 19.3),
    (9.6, 18.0),
    (6.9, 11.8),
    (12.0, 11.6),
];

/// A pointer filled with a color (`cursorColor`), drawn by NSH
/// ([`Cursor::art`]).
#[derive(Debug, Clone, PartialEq)]
pub struct CursorArt {
    /// Width and height in points.
    pub size: (u32, u32),
    /// The point of it that points, from its top left corner.
    pub hot_spot: (u32, u32),
    /// The fill.
    pub color: Color,
    outline: Vec<(f32, f32)>,
}

impl Cursor {
    /// This pointer filled with `color`: the arrow and the resize arrows
    /// (a one-way or divider's resize cursor shows its axis's two-way
    /// arrows). `None` for the other shapes, which keep the system's look,
    /// and for a transparent color.
    pub fn art(self, color: Color) -> Option<CursorArt> {
        if color.is_transparent() {
            return None;
        }
        // Eighths of a turn of the sideways arrows, clockwise.
        let (turn, size) = match self {
            Cursor::Default => {
                return Some(CursorArt {
                    size: (16, 24),
                    hot_spot: (2, 2),
                    color,
                    outline: ARROW.iter().map(|(x, y)| (x + 2.0, y + 2.0)).collect(),
                });
            }
            Cursor::ColResize | Cursor::EwResize | Cursor::EResize | Cursor::WResize => {
                (0.0, (28, 20))
            }
            Cursor::NwseResize | Cursor::NwResize | Cursor::SeResize => (1.0, (24, 24)),
            Cursor::RowResize | Cursor::NsResize | Cursor::NResize | Cursor::SResize => {
                (2.0, (20, 28))
            }
            Cursor::NeswResize | Cursor::NeResize | Cursor::SwResize => (3.0, (24, 24)),
            _ => return None,
        };
        let (sin, cos) = (turn * std::f32::consts::FRAC_PI_4).sin_cos();
        let (cx, cy) = (size.0 as f32 / 2.0, size.1 as f32 / 2.0);
        Some(CursorArt {
            size,
            hot_spot: (size.0 / 2, size.1 / 2),
            color,
            outline: BOTH_WAYS
                .iter()
                .map(|(x, y)| (cx + x * cos - y * sin, cy + x * sin + y * cos))
                .collect(),
        })
    }
}

impl CursorArt {
    /// Width and height in pixels at `scale` pixels a point.
    pub fn pixel_size(&self, scale: f32) -> (u32, u32) {
        (
            (self.size.0 as f32 * scale).round() as u32,
            (self.size.1 as f32 * scale).round() as u32,
        )
    }

    /// Its pixels at `scale` pixels a point: rows from the top, red, green,
    /// blue and alpha (not premultiplied).
    pub fn pixels(&self, scale: f32) -> Vec<u8> {
        let (width, height) = self.pixel_size(scale);
        let mut out = Vec::with_capacity((width * height * 4) as usize);
        let (fill, edge) = (self.color.to_f64(), EDGE.to_f64());
        for y in 0..height {
            for x in 0..width {
                let at = ((x as f32 + 0.5) / scale, (y as f32 + 0.5) / scale);
                let away = self.distance(at);
                // How much of the pixel is within `reach` of the shape.
                let covered = |reach: f32| ((reach - away) * scale + 0.5).clamp(0.0, 1.0) as f64;
                let all = covered(EDGE_WIDTH / 2.0);
                let inner = covered(-EDGE_WIDTH / 2.0);
                let mix = |f: f64, e: f64| ((e + (f - e) * inner) * 255.0).round() as u8;
                out.extend([
                    mix(fill.0, edge.0),
                    mix(fill.1, edge.1),
                    mix(fill.2, edge.2),
                    (all * 255.0).round() as u8,
                ]);
            }
        }
        out
    }

    /// It as an SVG document, for the browser's `cursor: url(..)`.
    pub fn svg(&self) -> String {
        use std::fmt::Write;
        let hex = |c: Color| format!("#{:06x}", c.0 >> 8);
        let mut path = String::new();
        for (i, (x, y)) in self.outline.iter().enumerate() {
            let _ = write!(path, "{}{x:.2} {y:.2}", if i == 0 { 'M' } else { 'L' });
        }
        format!(
            "<svg xmlns='http://www.w3.org/2000/svg' width='{0}' height='{1}' \
             viewBox='0 0 {0} {1}'><path d='{path}Z' fill='{2}' stroke='{3}' \
             stroke-width='{EDGE_WIDTH}' stroke-linejoin='round'/></svg>",
            self.size.0,
            self.size.1,
            hex(self.color),
            hex(EDGE),
        )
    }

    /// The distance from `p` to the outline, negative inside.
    fn distance(&self, p: (f32, f32)) -> f32 {
        let mut nearest = f32::INFINITY;
        let mut inside = false;
        let mut a = self.outline[self.outline.len() - 1];
        for &b in &self.outline {
            let (ex, ey) = (b.0 - a.0, b.1 - a.1);
            let (px, py) = (p.0 - a.0, p.1 - a.1);
            let t = ((px * ex + py * ey) / (ex * ex + ey * ey)).clamp(0.0, 1.0);
            nearest = nearest.min((px - ex * t).hypot(py - ey * t));
            if (a.1 > p.1) != (b.1 > p.1) && p.0 < a.0 + ex * (p.1 - a.1) / ey {
                inside = !inside;
            }
            a = b;
        }
        if inside { -nearest } else { nearest }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const RED: Color = Color(0xff71_6cff);

    fn pixel(art: &CursorArt, scale: f32, x: u32, y: u32) -> [u8; 4] {
        let at = ((y * art.pixel_size(scale).0 + x) * 4) as usize;
        art.pixels(scale)[at..at + 4].try_into().unwrap()
    }

    #[test]
    fn a_colored_pointer_is_filled_outlined_and_clear_around() {
        for scale in [1.0, 1.5, 2.0] {
            let art = Cursor::EwResize.art(RED).unwrap();
            let (w, h) = art.pixel_size(scale);
            assert_eq!(art.pixels(scale).len() as u32, w * h * 4);
            assert_eq!(pixel(&art, scale, w / 2, h / 2), [0xff, 0x71, 0x6c, 0xff]);
            assert_eq!(pixel(&art, scale, 0, 0)[3], 0);
            assert_eq!(pixel(&art, scale, w - 1, h - 1)[3], 0);
        }
        // Its edge, at the shaft's top: the outline's color.
        let art = Cursor::EwResize.art(RED).unwrap();
        assert_eq!(pixel(&art, 4.0, 14 * 4, 7 * 4), [0x1b, 0x1b, 0x1f, 0xff]);
    }

    #[test]
    fn every_drawn_pointer_fits_its_picture() {
        for cursor in [
            Cursor::Default,
            Cursor::EwResize,
            Cursor::NsResize,
            Cursor::NwseResize,
            Cursor::NeswResize,
        ] {
            let art = cursor.art(RED).unwrap();
            let room = EDGE_WIDTH / 2.0;
            for (x, y) in &art.outline {
                assert!(
                    *x >= room && *x <= art.size.0 as f32 - room,
                    "{cursor:?} {x}"
                );
                assert!(
                    *y >= room && *y <= art.size.1 as f32 - room,
                    "{cursor:?} {y}"
                );
            }
        }
    }

    #[test]
    fn other_shapes_and_clear_colors_are_left_to_the_system() {
        assert_eq!(Cursor::Text.art(RED), None);
        assert_eq!(Cursor::None.art(RED), None);
        assert_eq!(Cursor::Auto.art(RED), None);
        assert_eq!(Cursor::EwResize.art(Color::TRANSPARENT), None);
    }

    #[test]
    fn the_svg_names_the_fill() {
        let svg = Cursor::EwResize.art(RED).unwrap().svg();
        assert!(svg.contains("width='28' height='20'"), "{svg}");
        assert!(svg.contains("fill='#ff716c'"), "{svg}");
    }
}
