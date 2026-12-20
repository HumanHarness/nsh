//! A colored cursor (`cursorColor`) set while the mouse is held down shows
//! at once, also once the drag has left its view for one with another
//! cursor; the view's plain cursor comes back with the color gone, and the
//! cursor of what is under the mouse with the release. Read from a real
//! `AppView` in a window.
//!
//! `NSH_DRAG_CURSOR_CHECK_ONLY=1` runs this check alone.

use std::{
    sync::atomic::{AtomicU32, Ordering},
    time::{Duration, Instant},
};

use nsh_core::prelude::*;
use nsh_platform_macos::{
    self as platform,
    objc2::{MainThreadMarker, MainThreadOnly, Message, rc::Retained},
    objc2_app_kit::{
        NSAccessibility, NSApplication, NSBackingStoreType, NSBitmapImageRep, NSCursor, NSEvent,
        NSEventModifierFlags, NSEventType, NSGraphicsContext, NSView, NSWindow, NSWindowStyleMask,
    },
    objc2_foundation::{NSDate, NSDefaultRunLoopMode, NSPoint, NSRect, NSRunLoop, NSSize},
};

const RED: u32 = 0xff716c;
const AMBER: u32 = 0xffb95c;
/// The field's `cursorColor` (0: none).
static COLOR: AtomicU32 = AtomicU32::new(0);

#[component]
fn Page() -> impl IntoElement {
    let color = signal(0u32);
    set_interval(Duration::from_millis(5), move || {
        color.set(COLOR.load(Ordering::SeqCst));
    });
    view()
        .size_full()
        .bg(rgb(0xffffff))
        .child(
            view()
                .test_id("field")
                .w(px(200.0))
                .h(px(40.0))
                .cursor(Cursor::EwResize)
                .cursor_color(move || match color.get() {
                    0 => None,
                    hex => Some(AdaptiveColor::from(rgb(hex))),
                })
                .on_press(|| {}),
        )
        .child(view().w(px(200.0)).h(px(160.0)).cursor(Cursor::Crosshair))
}

fn find(view: &NSView, id: &str) -> Option<Retained<NSView>> {
    if view
        .accessibilityIdentifier()
        .is_some_and(|v| v.to_string() == id)
    {
        return Some(view.retain());
    }
    view.subviews().iter().find_map(|v| find(&v, id))
}

fn pump_ms(ms: u64) {
    let until = NSDate::dateWithTimeIntervalSinceNow(ms as f64 / 1000.0);
    // SAFETY: AppKit's immutable default run-loop mode, on the main thread.
    unsafe {
        NSRunLoop::currentRunLoop().runMode_beforeDate(NSDefaultRunLoopMode, &until);
    }
}

/// The color in the middle of the cursor's picture, for the ones NSH draws.
fn shown() -> String {
    let cursor = NSCursor::currentCursor();
    if *cursor == *NSCursor::crosshairCursor() {
        return "crosshair".into();
    }
    let image = cursor.image();
    let size = image.size();
    let drawn = size == NSSize::new(28.0, 20.0);
    let rep = image
        .TIFFRepresentation()
        .and_then(|data| NSBitmapImageRep::imageRepWithData(&data));
    let Some(rep) = rep.filter(|_| drawn) else {
        return "plain".into();
    };
    let color = rep
        .colorAtX_y(rep.pixelsWide() / 2, rep.pixelsHigh() / 2)
        .expect("a pixel");
    let byte = |v: f64| (v * 255.0).round() as u32;
    let hex = byte(color.redComponent()) << 16
        | byte(color.greenComponent()) << 8
        | byte(color.blueComponent());
    format!("{hex:06x}")
}

pub(super) fn run() {
    let mtm = MainThreadMarker::new().expect("main thread");
    let app = NSApplication::sharedApplication(mtm);
    app.finishLaunching();
    // SAFETY: created and retained on the main thread until closed.
    let window = unsafe {
        NSWindow::initWithContentRect_styleMask_backing_defer(
            NSWindow::alloc(mtm),
            NSRect::new(NSPoint::new(200.0, 200.0), NSSize::new(200.0, 200.0)),
            NSWindowStyleMask::Titled,
            NSBackingStoreType::Buffered,
            false,
        )
    };
    // SAFETY: retained window lives until closed below.
    unsafe { window.setReleasedWhenClosed(false) };
    let surface = platform::AppView::new(
        mtm,
        platform::AppOptions {
            size: (200, 200),
            ..Default::default()
        },
    );
    let container = surface.view();
    window.setContentView(Some(&container));
    surface.load(platform::App::Rust(platform::Root::of::<Page>()));
    window.orderFront(None);

    let deadline = Instant::now() + Duration::from_secs(5);
    while find(&container, "field").is_none_or(|v| v.frame().size.height == 0.0) {
        assert!(Instant::now() < deadline, "the field did not mount");
        pump_ms(10);
    }
    pump_ms(100);
    let root = container.subviews().firstObject().expect("surface root");
    let field = find(&container, "field").unwrap();

    // `(x, y)` in the field's coordinates (y from its top).
    let send = |ty: NSEventType, x: f64, y: f64| {
        let at = field.convertPoint_toView(NSPoint::new(x, y), None);
        // AppKit makes enter events with another constructor: a move
        // carries the same location.
        let kind = if ty == NSEventType::MouseEntered {
            NSEventType::MouseMoved
        } else {
            ty
        };
        let event = NSEvent::mouseEventWithType_location_modifierFlags_timestamp_windowNumber_context_eventNumber_clickCount_pressure(
            kind,
            at,
            NSEventModifierFlags::empty(),
            0.0,
            window.windowNumber(),
            None::<&NSGraphicsContext>,
            0,
            1,
            1.0,
        )
        .expect("synthetic NSEvent");
        match ty {
            NSEventType::LeftMouseDown => root.mouseDown(&event),
            NSEventType::LeftMouseUp => root.mouseUp(&event),
            NSEventType::LeftMouseDragged => root.mouseDragged(&event),
            NSEventType::MouseMoved => root.mouseMoved(&event),
            NSEventType::MouseEntered => root.mouseEntered(&event),
            _ => unreachable!(),
        }
        pump_ms(30);
        shown()
    };
    // The mouse rests: only the style says so.
    let color = |hex: u32| {
        COLOR.store(hex, Ordering::SeqCst);
        for _ in 0..10 {
            pump_ms(10);
        }
        shown()
    };

    let mut got = Vec::new();
    send(NSEventType::MouseEntered, 100.0, 20.0);
    got.push(("over the field", send(NSEventType::MouseMoved, 101.0, 20.0)));
    send(NSEventType::LeftMouseDown, 101.0, 20.0);
    got.push((
        "dragged below it",
        send(NSEventType::LeftMouseDragged, 110.0, 100.0),
    ));
    got.push(("red while held there", color(RED)));
    got.push((
        "dragged on",
        send(NSEventType::LeftMouseDragged, 120.0, 110.0),
    ));
    got.push(("amber while held", color(AMBER)));
    got.push(("no color while held", color(0)));
    got.push(("red again", color(RED)));
    got.push((
        "released below it",
        send(NSEventType::LeftMouseUp, 120.0, 110.0),
    ));
    got.push((
        "back over the field",
        send(NSEventType::MouseMoved, 100.0, 20.0),
    ));
    for (when, cursor) in &got {
        println!("drag_cursor: {when}: {cursor}");
    }
    let cursors: Vec<_> = got.iter().map(|(_, c)| c.as_str()).collect();
    assert_eq!(
        cursors,
        [
            "plain",
            "plain",
            "ff716c",
            "ff716c",
            "ffb95c",
            "plain",
            "ff716c",
            "crosshair",
            "ff716c"
        ],
        "{got:?}"
    );

    NSCursor::arrowCursor().set();
    surface.stop();
    window.close();
    println!("drag_cursor: a held press shows its view's color wherever the mouse is");
}
