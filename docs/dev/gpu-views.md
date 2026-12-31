# GPU views

A GPU view (`gpuView(name, spec)` from `nsh`, the `gpuview` host element; Rust `nsh_core::element::gpu_view()`) is a
view whose box a renderer of the app's own draws with wgpu, every frame it needs one, over the view's background and
under its children. It is for what neither `Canvas` (recorded by JS, replayed by the platform's 2D API) nor `Shader`
(one fragment function, no buffers of its own) can draw at the display's rate: drawings of many primitives, 3D scenes,
simulations. The module docs of `crates/nsh-gpu/src/lib.rs` (the app's API), `crates/nsh-core/src/gpu.rs` (the core's
handle) and `crates/nsh-engine/src/gpu.rs` (the runtime) are the reference; this page is the overview.

## The pieces

- **`nsh-gpu`** is what an app's crate depends on: the `GpuRenderer` trait (`prepare`, `set_prop`,
  `set_animated_number` / `set_animated_color`, `animating`, `render`), `GpuContext` (device, queue, original
  adapter and instance, cloneable `GpuWaker` via `waker()`), `GpuFrame` (device, queue, target view, format, pixel size, scale, time,
  `shown_at`, `refresh_period`, `keep`, encoder, `emit`, `on_gpu_done`), and the registration: `GpuRegistry::gpu_renderer(name, make)` on a UI
  set's `Registry` (from its `#[native_module]` function), `GpuViewExt::renderer(make)` on a Rust `gpu_view()`. It
  re-exports `wgpu` so the app's code and NSH's runtime use one version. Native and WebGPU runtimes lend
  the same adapter and instance that created the shared device to each renderer in `prepare`. A context
  built with `GpuContext::new(device, queue)` alone returns `None` from `adapter()` and `instance()`.
- **The core** never names wgpu. A renderer's factory is a `GpuSource` (`Arc<dyn Any + Send + Sync>`, equal by
  identity). `Tag::GpuView` / `Kind::GpuView` is a container view (background, border, children) with native
  component state: `Prop::Component(name)` resolves the name in the engine's merged registry
  (`Registry::registered_gpu_renderer`), `Prop::GpuRenderer` takes a Rust element's source. The platform gets
  `MountItem::GpuView { id, source }` after the view's `Create`, then its own props as a native component's
  (`ComponentProps`, `ComponentPropSlots` for animated values); a new source resends all props. A name nothing
  registered logs a warning and the view draws nothing of its own.
- **JS**: `gpuView(name, spec)` (`platform_modules.rs`, beside `nativeComponent`) returns a component taking the view
  props, children, the renderer's props (`spec.props`, plain or animated values) and its events (`spec.events` as
  `on<Name>`). Its declaration is generated with the module's.
- **The runtime** (`nsh_engine::gpu::GpuViews`, feature `shader`; `gpu_off.rs` without it) is one per surface. The first
  view starts a render thread that opens the device (the default adapter on Windows Direct3D 12 so it matches the
  window's Direct3D 11 device for shared textures, otherwise a high-performance adapter; first the backend the view's
  renderer names in `GpuRenderer::preferred_backend`, if it has one, then the shaders' backend order; Android
  `VulkanGuard`; all of the
  adapter's features except the experimental ones, its limits with `max_non_sampler_bindings` cut to 65,536, as Direct3D
  12 allocates a descriptor heap of that size up front; no backend validation layer, in debug builds too: Direct3D
  12's is process-wide and would take the shaders' device away) and owns the renderers. The main thread sends it
  commands (source, props, animated values, size, visibility) and, on its frame clock, asks for the frames due
  (`tick`): a view whose renderer animates, or that changed. An animated value's command names its prop with the
  string the view made the first time (`Names`, at most 64, gone with the view), not one made per frame. Each view
  renders into a `FrameTarget` (`frames.rs`, the shaders' frame targets), whose lock is held only to pick a destination
  and to submit, never while the renderer encodes. A view with no destination free (the GPU is behind) waits for the
  next tick: the main thread never waits for the GPU or a renderer. Events the renderer emits come back with
  `take_events` and reach the view's `NativeEvent` listeners. Surfaces whose views draw on Vulkan alone share one
  instance (`shader::opening`): another costs some 200 ms on Windows, and one device is opened at a time in the process,
  as Vulkan's loader before 1.4.345 can crash when two are. A surface left without views closes its device after a
  while and gives its memory back; the next view opens another, so a renderer never relies on an earlier one's device.
  Renderers that are driven by external threads (such as a media clock or off-screen producer) clone
  [`GpuContext::waker`] in `prepare` and call `GpuWaker::wake()` to schedule a single frame on demand without setting
  `animating() == true`; multiple wakes before the next render coalesce into
  one host wake-up (`GpuViews::on_ready`, gated by each backend's `ticking` flag so running clocks avoid extra
  main-thread hops), and per-renderer generation counters invalidate stale wakers on replacement, removal or drop.
  Callbacks registered via `GpuFrame::on_gpu_done` run via `wgpu::Queue::on_submitted_work_done`, and the render thread
  polls with bounded exponential backoff while any are pending (until all complete or the device is lost) so they fire
  even after the display clock pauses.
  With no view for `IDLE_DEVICE` (30 s: the window went to the tray, the page with the view was left) the render thread
  lets go of the device and waits for the next view, which opens another. A device holds more than its views made: wgpu
  never gives back a command encoder, and on Direct3D 12 each keeps the memory of the largest frame it recorded, hundreds
  of MB for a heavy one. A renderer gets the device in `prepare`, so an app that keeps a clone of it past its renderers
  keeps all of that too.
  A device can be lost under its views (a driver reset or update, a GPU removed, an error the backend does not recover
  from): wgpu says so as either thread submits or polls, its callback tells the render thread (`Command::Lost`), and
  nothing renders on it again. The render thread then opens another
  (`Ended::Lost`), makes each view's renderer anew from its source, hands it the last value of every prop it was given
  (`RenderView::reopen`) and wakes the main thread, which asks for a frame of each. A device lost at rest is found by the
  next frame asked. Pixels read back stay shown meanwhile; a surface of the lost device does not. A device lost before it
  finished one frame was lost to what the views draw: no other is opened, and they draw nothing.
  When the app stops, each backend drops its `GpuViews`, which waits for the render thread to end with its renderers
  and device: the process may exit next, and a renderer's own threads must not be using the GPU then.

## Display timing and kept frames

- **When a frame is shown** (`GpuFrame::shown_at`): a backend that knows its display's timing calls
  `GpuViews::set_display(shown, period)` before a tick on its display clock: when what the tick shows reaches the
  screen, and the refresh period. The tick sends it with `Command::Frame`; each frame submitted records the display
  frame it was asked at (`SharedFrames::asked`), and the tick that collects it counts the display frames told
  between (`Lag`, at most `MAX_LAG`, else a stall that says nothing of the next frame). It counts the display frames that
  had a tick, however many each had, not time: a late tick shows a frame late that was ready long before, and by time the
  next frame was told one refresh too many. A frame is told `shown + lag ×
  period`, and `period` itself (`GpuFrame::refresh_period`): a renderer playing at a rate of its own draws the picture due in
  the middle of the refresh, which a prediction a little off does not change. Ticks off the display clock (a wake-up's `ready`, a deadline's frame) set nothing: their frames are told
  `None` and measure nothing.
  - **macOS**: the display link's `targetTimestamp` (`Surface::display_target`, converted from `CACurrentMediaTime`
    to `Instant`); a frame asked at one display frame is collected at the next, so the lag is 1.
  - **Windows**: `DwmGetCompositionTimingInfo`: the vertical blank after now (the window's swap chain presents with
    `Present(1)`) plus one refresh for the compositor, converted from QPC to `Instant`. A prediction: nothing reports
    when the compositor actually showed the frame.
  - **Linux, Wayland**: the compositor says when each frame was shown (`wp_presentation`, asked on GDK's connection
    before GDK commits the frame, `presentation.rs`). Those times and the refresh interval give every later refresh; a
    tick's frame is told the one nearest to `began` + the usual latency (the median of the last nine frames'), so a
    tick a little early or late is told no other refresh.
  - **Linux, X11**, and Wayland until a first frame is reported: the frame clock's `current_timings`, GDK's predicted
    presentation time, converted from GLib's monotonic clock to `Instant`, with `refresh_info`'s interval. On Wayland,
    GTK up to 4.22 only guesses it from when the compositor asked for the next frame, up to half a refresh off and
    moving as it plays. `None` where nothing reports a time (Xvfb).
  - **iOS, Android, web**: not told yet (`None`).
- **Kept frames** (`GpuFrame::keep`): a renderer that animates to play something at its own rate (a film at 24 or 30
  fps on a 60 or 120 Hz display) keeps the frame on screen at a display frame that would show the same picture.
  Nothing is submitted, `SharedFrames::asked` is left as it was, and the tick collects nothing new, so a kept frame
  costs a render-thread round and no GPU work. Android presents a window texture once acquired and the web's canvas
  shows each texture asked for, so neither is keepable: `keep` answers `false` and the renderer draws.
  `keep` also answers `false` where no frame of the renderer at this size is on screen: its first frame, the first
  after the view had no area (its frame was cleared), and one of another size (`RenderView::submitted`).

## Renderers that panic

A renderer is the app's code on a thread it shares with the surface's other views, so the runtime catches a panic in
each of its callbacks (its factory, its methods, its drop, its `on_gpu_done` callbacks) and logs it. A renderer that
panicked in a method is dropped and its waker does nothing more: the view usually keeps its last frame and asks for no
other until it is given a new renderer, and the other views go on. Call a renderer only through `RenderView::call`. Should
the render thread itself end, `wants_frame` and `due_out_of_sight` are `false`, so no backend's frame clock keeps
running for it. On the web a panic ends the page's engine.

## External wake and completion callbacks

- **Wake path per platform**: `GpuWaker::wake()` sets `external_dirty` (`SeqCst` swap) and `due` (`SeqCst` store); only
  the `false -> true` transition invokes `GpuViews::on_ready`, coalescing multiple wakes per frame into one host
  notification. Every native GPU backend gates `on_ready` on an atomic `ticking` flag (`SeqCst`) so running display
  clocks do not hop to the main thread per frame, and performs a Dekker trailing re-check (clear `ticking`, then drain
  `take_events()` and re-check `wants_frame()` / `due_out_of_sight()`) before stopping:
  - **macOS**: `DispatchQueue::main().exec_async` → `ready(&surface)` (delivers events, calls `start`); re-schedules on
    `try_borrow_mut()` contention.
  - **iOS**: `DispatchQueue::main().exec_async` → `Mounter::gpu_ready` (delivers events, calls `reveal`); re-schedules on
    `try_borrow_mut()` contention.
  - **Linux**: `glib::idle_add_once` (strictly asynchronous, avoiding `MainContext::invoke` main-thread reentrancy) →
    `ready(&surface)`; `ticking_active` mirrors `ticking: Option<NshView>`.
  - **Android**: `NshView.gpuReady` when `!ticking`; `tick()` clears `ticking` then re-checks both `take_events()` and
    `wants_frame() || due_out_of_sight()`.
  - **Windows**: existing `surface.gpu_waker()` → `WM_NSH_SHADER_READY` → `ready(&surface)` (delivers events and calls
    `start`).
- **Lifetime and invalidation**: `make_waker` holds `Weak<Shared>` and `Weak<Mutex<Option<Wake>>>` plus a per-renderer
  generation (`waker_gen`), bumped on `Set`, `Remove`, and `Drop for GpuViews`. Detached wakers retain no GPU frame
  pools and become no-ops; `render()` clears any stale `external_dirty` if a wake raced with `Set(id, None)`.
- **`on_gpu_done` polling policy**: while `pending_gpu_done > 0` on a live device (`!device.lost`), the render thread
  uses `recv_timeout` with bounded exponential backoff (`2 -> 4 -> 8 -> 16 -> 32 ms`, resetting to `2 ms` whenever a
  command arrives or a callback completes). There is no arbitrary time cutoff: polling continues at 32 ms until every
  pending callback fires or `wgpu::Device::set_device_lost_callback` fires, then returns to blocking `rx.recv()`.
- **Rejected alternatives**:
  - Keeping `animating() == true` for 24/30 fps media views wastes 60/120 Hz display-link renders and battery while idle,
    unless the renderer keeps the frames it would only repeat (`GpuFrame::keep`). A media view that must land on the
    display frame its picture is due at (a film played against a sound clock) animates while it plays and keeps them;
    a waker driven by a timer thread wakes by that thread's lateness (about 15.6 ms on Windows' default timer) and then
    waits for the next display frame, which makes uneven gaps between frames shown.
  - Calling `frame.queue().on_submitted_work_done(...)` directly inside `GpuRenderer::render` binds to the *previous*
    submission because `nsh-engine` submits the current frame's encoder after `render()` returns.
  - A fixed 2 s poll cutoff risks leaking externally imported `IOSurface` / `DMA-BUF` handles under heavy GPU load.
  - Exposing `GpuWaker::new` / `Default` / `GpuContext::with_waker` publicly would let apps construct orphan wakers not
    connected to the engine; they stay `#[doc(hidden)]` for runtime/test use only.

## Platforms

| Platform | Shows frames | Status |
|---|---|---|
| Linux (GTK) | read back into a `GdkMemoryTexture` drawn under the children, clipped to the rounded box; tick callback on the root (`crates/nsh-platform-linux/src/gpu.rs`) | done |
| macOS, iOS (and Mac Catalyst) | each frame's IOSurface set as the contents of a sublayer under the children, shaped as a shader's fill (rounded, continuous corners), no copy; a frame without a surface is read back as a CGImage. macOS ticks on the surface's display link draw callback (`crates/nsh-platform-macos/src/gpu_view.rs`), iOS on a `CADisplayLink` up to 120 Hz (`crates/nsh-platform-ios/src/gpu.rs`) | done |
| Android | presented by the render thread straight into the window (`ANativeWindow`) of a `TextureView` under the children (`Box.setGpuView`), clipped to the box's shape, never read back; ticks on the `NshView`'s `Choreographer` frames, which park while its window does not show (`crates/nsh-platform-android/src/gpu.rs`) | done |
| Windows | each frame rendered on a texture shared with the window's Direct3D 11 device (Direct3D 12 or, where a renderer prefers it, Vulkan, on the same adapter) and drawn as a Direct2D bitmap under the children, clipped to the rounded box as a shader's fill, no copy; the fence is signalled after `EndDraw`; a texture that cannot be opened (another adapter, no shared fences) sends the view back to frames read back into a bitmap. Ticks on the surface's frame ticker; the render thread wakes the window for events (`crates/nsh-platform-windows/src/gpu_view.rs`) | done |
| Web | a WebGPU `<canvas>` first among the view's children (`nsh.js`, `op_gpu`), inheriting its corners, composited by the browser with no copy; the renderer runs on the page's main thread (no render thread on `wasm32`), the device requested once asynchronously, frames on `requestAnimationFrame`, sized by a `ResizeObserver` (`devicePixelContentBoxSize`) times zoom and paused out of sight by an `IntersectionObserver` (`crates/nsh-gpu/src/web.rs`, `crates/nsh-platform-web/src/gpu.rs`). Only apps whose crate makes GPU renderers link it (`nsh_core::gpu::web`); browsers without WebGPU show the view's own style and children and log once | in progress: no animated props yet |
| GPUI | readback / a canvas of its own | not yet: draws nothing |

A view out of sight (unmapped, or outside a clipping ancestor or the window) renders nothing until it comes into sight.

On Android a view renders only while it has a window (`GpuViews::show_on_window`): Android destroys a `TextureView`'s
`SurfaceTexture` when the app goes to the background or the view leaves its window, and makes a new one when it shows
again. Java lets go of the old window (`onSurfaceTextureDestroyed`, before the texture is released) and passes the new
one (`onSurfaceTextureAvailable`); the render thread drops the wgpu surface made on the old window before its reference
to that window, makes one on the new window and renders a frame into it at once, without waiting for a change. A window
that refuses its configuration (abandoned while a frame was on its way) is let go of rather than asked for a texture,
which wgpu does not survive on a surface never configured. Frames come only from ticks, so none is rendered while the
window does not show; a renderer's events after the last tick ask Java for one (`NshView.gpuReady`). The `GpuViews` of a
surface are dropped on a thread of their own: the render thread may be waiting for one of the window's buffers, which
HWUI releases, and the UI thread never waits for it.

## Tests

`crates/nsh-gpu` tests the registration, `crates/nsh-engine/src/gpu.rs` renders offscreen and reads pixels back (skipped
where no GPU answers), `core/tests/` the mount items (`a_gpu_view_…`), `crates/nsh-platform-linux/src/gpu.rs` a frame
shown by GTK, `crates/nsh-engine/src/gpu.rs` also the visibility and lock rules Android relies on
(`a_view_out_of_sight_waits_for_sight`, `the_main_thread_does_not_wait_for_frames_held_by_the_render_thread`) and
renderers that panic (`a_panicking_renderer_stops_alone`),
`crates/nsh-platform-macos/tests/native/gpu_view.rs` a frame shown as a layer's IOSurface (`NSH_GPU_VIEW_CHECK_ONLY=1 cargo test -p nsh-platform-macos --test native -- --ignored`), `crates/nsh-platform-windows/src/gpu_view.rs` a frame drawn by Direct2D in an offscreen snapshot, clipped to its rounded box, and its event (`cargo test -p nsh-platform-windows --lib gpu_view`, on Windows; skipped where no GPU answers). The compat case `tests/compat/cases/core/core-gpu-view.tsx` covers the export.
