//! When the frames of a window reach the screen, as the Wayland compositor
//! says (`wp_presentation`). GTK up to 4.22 only guesses it: it takes the
//! time the compositor asked for the next frame, which moves within a
//! refresh with how long the compositor expects to draw, so its predictions
//! are off by up to half a refresh and shift while a window plays.
//!
//! The requests go out on GDK's own connection, before GDK commits the
//! frame they ask about, and the answers come to a queue of ours, which GDK
//! fills as it reads the connection: nothing here waits.

use std::time::Duration;

use gdk4_wayland::{WaylandDisplay, WaylandSurface, prelude::*};
use gtk4::gdk;
use wayland_client::{
    Connection, Dispatch, EventQueue, Proxy, QueueHandle,
    protocol::{wl_registry, wl_surface::WlSurface},
};
use wayland_protocols::wp::presentation_time::client::{wp_presentation, wp_presentation_feedback};

/// `CLOCK_MONOTONIC`, the clock of `glib::monotonic_time`.
const MONOTONIC: u32 = 1;

/// How long after a frame was shown its time still tells when later
/// refreshes are: the display keeps its rate, but no two clocks agree for
/// ever.
const KEPT: Duration = Duration::from_secs(60);

/// The frames [`Refreshes`] takes the usual latency from: a few held up among
/// them change nothing, and a latency that changed is the usual one after half
/// of them.
const FRAMES: usize = 9;

/// The refreshes of the display a window shows on, and how long a frame takes
/// to be shown. Times are in nanoseconds on the monotonic clock.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct Refreshes {
    /// When the last frame known of was shown (zero: none).
    shown: i64,
    period: i64,
    /// From a frame's begin to the refresh it was shown at, for the last
    /// frames: `seen` of them so far, the next at `seen % FRAMES`.
    latencies: [i64; FRAMES],
    seen: usize,
    /// The middle one of them.
    latency: i64,
}

impl Refreshes {
    /// A frame begun at `began` was shown at `shown`.
    fn saw(&mut self, began: i64, shown: i64, period: i64) {
        if period <= 0 {
            // A display that refreshes when there is something to show.
            *self = Self::default();
            return;
        }
        if self.period != period {
            *self = Self::default();
        }
        self.latencies[self.seen % FRAMES] = shown - began;
        self.seen += 1;
        let mut latencies = self.latencies;
        let latencies = &mut latencies[..self.seen.min(FRAMES)];
        latencies.sort_unstable();
        self.latency = latencies[latencies.len() / 2];
        self.shown = shown;
        self.period = period;
    }

    /// When a frame begun at `began` is shown: at the refresh nearest to the
    /// time frames take. Frames begin at about one place in a refresh, so that
    /// is half a refresh from where a frame would be told another one: a
    /// little early or late changes nothing. When exactly the compositor stops
    /// taking frames for a refresh would tell a late one better, but no answer
    /// says it, it moves, and told by a guess of it that lies where frames
    /// begin, they are told now one refresh and now the next.
    fn next(&self, began: i64) -> Option<i64> {
        if self.period == 0 || began - self.shown > KEPT.as_nanos() as i64 {
            return None;
        }
        let from = began + self.latency - self.shown;
        Some(self.shown + (from + self.period / 2).div_euclid(self.period) * self.period)
    }
}

/// What the compositor answers, on our queue.
#[derive(Default)]
struct Answers {
    presentation: Option<wp_presentation::WpPresentation>,
    /// Its times are on the monotonic clock.
    monotonic: bool,
    /// The surface asked about: a window on another display starts afresh.
    surface: Option<WlSurface>,
    refreshes: Refreshes,
}

/// Asks the compositor when a window's frames are shown.
pub(crate) struct Presentation {
    queue: EventQueue<Answers>,
    answers: Answers,
}

impl Presentation {
    /// `None` where the display is no Wayland one.
    pub(crate) fn new(display: &gdk::Display) -> Option<Self> {
        let display = display.downcast_ref::<WaylandDisplay>()?.wl_display()?;
        let connection = Connection::from_backend(display.backend().upgrade()?);
        let queue = connection.new_event_queue();
        // Told of the compositor's globals by the time of a later tick.
        connection.display().get_registry(&queue.handle(), ());
        Some(Self {
            queue,
            answers: Answers::default(),
        })
    }

    /// When a frame begun at `began` (`glib::monotonic_time`, microseconds)
    /// is shown, on the same clock, and how long a refresh lasts. `None`
    /// until the compositor has said when a frame was shown.
    pub(crate) fn next(&mut self, began: i64) -> Option<(i64, Duration)> {
        self.queue.dispatch_pending(&mut self.answers).ok()?;
        let refreshes = &self.answers.refreshes;
        let shown = refreshes.next(began * 1000)?;
        Some((
            (shown + 500) / 1000,
            Duration::from_nanos(refreshes.period as u64),
        ))
    }

    /// The frame begun at `began` changes what `surface` shows: asks when it
    /// is shown. Before GDK commits it.
    pub(crate) fn ask(&mut self, surface: &gdk::Surface, began: i64) {
        let Some(surface) = surface
            .downcast_ref::<WaylandSurface>()
            .and_then(|s| s.wl_surface())
        else {
            return;
        };
        let answers = &mut self.answers;
        if answers.surface.as_ref() != Some(&surface) {
            answers.refreshes = Refreshes::default();
            answers.surface = Some(surface.clone());
        }
        if let Some(presentation) = &answers.presentation
            && answers.monotonic
        {
            let queue = self.queue.handle();
            presentation.feedback(&surface, &queue, (surface.clone(), began * 1000));
        }
    }
}

impl Dispatch<wl_registry::WlRegistry, ()> for Answers {
    fn event(
        answers: &mut Self,
        registry: &wl_registry::WlRegistry,
        event: wl_registry::Event,
        (): &(),
        _: &Connection,
        queue: &QueueHandle<Self>,
    ) {
        if let wl_registry::Event::Global {
            name, interface, ..
        } = event
            && interface == wp_presentation::WpPresentation::interface().name
        {
            answers.presentation = Some(registry.bind(name, 1, queue, ()));
        }
    }
}

impl Dispatch<wp_presentation::WpPresentation, ()> for Answers {
    fn event(
        answers: &mut Self,
        _: &wp_presentation::WpPresentation,
        event: wp_presentation::Event,
        (): &(),
        _: &Connection,
        _: &QueueHandle<Self>,
    ) {
        if let wp_presentation::Event::ClockId { clk_id } = event {
            answers.monotonic = clk_id == MONOTONIC;
        }
    }
}

impl Dispatch<wp_presentation_feedback::WpPresentationFeedback, (WlSurface, i64)> for Answers {
    fn event(
        answers: &mut Self,
        _: &wp_presentation_feedback::WpPresentationFeedback,
        event: wp_presentation_feedback::Event,
        (surface, began): &(WlSurface, i64),
        _: &Connection,
        _: &QueueHandle<Self>,
    ) {
        if let wp_presentation_feedback::Event::Presented {
            tv_sec_hi,
            tv_sec_lo,
            tv_nsec,
            refresh,
            ..
        } = event
            && answers.surface.as_ref() == Some(surface)
        {
            let seconds = (i64::from(tv_sec_hi) << 32) | i64::from(tv_sec_lo);
            let shown = seconds * 1_000_000_000 + i64::from(tv_nsec);
            answers.refreshes.saw(*began, shown, i64::from(refresh));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const PERIOD: i64 = 16_665_731;

    /// Frames that begin within a millisecond of one place in a refresh, but
    /// for a few late ones, shown by a compositor that takes what came a time
    /// before a refresh nobody tells, and that starts and stops keeping a frame
    /// more on the way: the refreshes told go on one by one with the frames,
    /// and are those the frames are shown at.
    #[test]
    fn frames_are_told_one_refresh_after_another() {
        for seed in 0..200_u64 {
            let mut state = seed;
            let mut random = |below: i64| {
                state = state
                    .wrapping_mul(6_364_136_223_846_793_005)
                    .wrapping_add(1);
                (state >> 33) as i64 % below
            };
            // The compositor takes what came this long before a refresh: not a
            // time within the millisecond, where it shows the frames themselves
            // now at one refresh and now at the next.
            let mut ahead = 1 + random(PERIOD - 1_000_000) + random(3) * PERIOD;
            let mut refreshes = Refreshes::default();
            let mut on_its_way = std::collections::VecDeque::<(i64, i64)>::new();
            let (mut told, mut uneven, mut wrong, mut late) = (0, 0, 0, 0);
            let mut last = None;
            for n in 0..1200 {
                let refresh = 1_000_000_000 + n * PERIOD;
                let held_up = random(40) == 0;
                let by = if held_up { PERIOD } else { 1_000_000 };
                let began = refresh + random(by);
                if n % 400 == 399 {
                    ahead += if n == 399 { PERIOD } else { -PERIOD };
                }
                while let Some(&(began, shown)) = on_its_way.front()
                    && shown < refresh
                {
                    refreshes.saw(began, shown, PERIOD);
                    on_its_way.pop_front();
                }
                let shown = (began + ahead + PERIOD - 1).div_euclid(PERIOD) * PERIOD;
                let next = refreshes.next(began);
                if let Some(next) = next {
                    assert_eq!((next - shown) % PERIOD, 0, "seed {seed}: between refreshes");
                    told += 1;
                    late += i32::from(held_up);
                    if !held_up {
                        wrong += i32::from(next != shown);
                        uneven +=
                            i32::from(last.is_some_and(|(before, told)| {
                                next - told != (n - before) * PERIOD
                            }));
                        last = Some((n, next));
                    }
                }
                // A film at half the display's rate changes every other one.
                if n % 2 == 0 {
                    on_its_way.push_back((began, shown));
                }
            }
            assert!(told > 1190 && late > 0, "seed {seed}: told {told}");
            // One refresh more, then one less, as the latency changes.
            assert!(uneven <= 4, "seed {seed}: {uneven} uneven of {told}");
            assert!(wrong * 20 < told, "seed {seed}: {wrong} wrong of {told}");
        }
    }

    #[test]
    fn a_frame_held_up_tells_nothing_of_the_next() {
        let mut refreshes = Refreshes::default();
        assert_eq!(refreshes.next(5), None);
        for n in 1..4 {
            refreshes.saw(n * PERIOD, (n + 2) * PERIOD, PERIOD);
        }
        assert_eq!(refreshes.next(4 * PERIOD), Some(6 * PERIOD));
        // Shown a refresh later than it would be: the next that is not says so.
        refreshes.saw(4 * PERIOD, 7 * PERIOD, PERIOD);
        refreshes.saw(5 * PERIOD, 7 * PERIOD, PERIOD);
        assert_eq!(refreshes.next(6 * PERIOD), Some(8 * PERIOD));
        // Too long ago, and a display with no rate of its own.
        assert_eq!(
            refreshes.next(7 * PERIOD + KEPT.as_nanos() as i64 + 1),
            None
        );
        refreshes.saw(6 * PERIOD, 8 * PERIOD, 0);
        assert_eq!(refreshes.next(7 * PERIOD), None);
    }
}
