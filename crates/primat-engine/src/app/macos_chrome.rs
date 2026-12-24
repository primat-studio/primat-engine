use std::ffi::c_void;

use objc2_app_kit::{NSView, NSWindowButton, NSWindowStyleMask};
use objc2_foundation::NSPoint;
use raw_window_handle::{HasWindowHandle, RawWindowHandle};
use winit::window::Window;

fn extract_ns_view_ptr(window: &Window) -> Result<*mut c_void, String> {
    let wh = window
        .window_handle()
        .map_err(|e| format!("window_handle error: {e}"))?;
    match wh.as_raw() {
        RawWindowHandle::AppKit(handle) => Ok(handle.ns_view.as_ptr()),
        other => Err(format!(
            "expected AppKit NSView handle on macOS, got {other:?}"
        )),
    }
}

pub(super) fn sync_transparent_titlebar_chrome(
    window: &Window,
    transparent_titlebar: bool,
    macos_titlebar_height: Option<f64>,
    macos_traffic_light_offset: Option<[f64; 2]>,
    traffic_light_baseline: &mut Option<[(f64, f64); 3]>,
) {
    if !transparent_titlebar
        || (macos_titlebar_height.is_none() && macos_traffic_light_offset.is_none())
        || window.fullscreen().is_some()
    {
        return;
    }
    let Ok(raw_view) = extract_ns_view_ptr(window) else {
        return;
    };
    if raw_view.is_null() {
        return;
    }
    let ns_view = unsafe { &*(raw_view as *const NSView) };
    let Some(ns_window) = ns_view.window() else {
        return;
    };
    if ns_window.styleMask().contains(NSWindowStyleMask::FullScreen) {
        return;
    }

    let Some(close_btn) = ns_window.standardWindowButton(NSWindowButton::CloseButton) else {
        return;
    };
    let Some(mini_btn) = ns_window.standardWindowButton(NSWindowButton::MiniaturizeButton) else {
        return;
    };
    let Some(zoom_btn) = ns_window.standardWindowButton(NSWindowButton::ZoomButton) else {
        return;
    };
    let buttons = [&close_btn, &mini_btn, &zoom_btn];

    let Some(titlebar_view) = (unsafe { close_btn.superview() }) else {
        return;
    };
    let init_sh = titlebar_view.frame().size.height;
    if init_sh <= 1.0 {
        return;
    }
    for btn in &buttons {
        if btn.frame().size.height <= 1.0 {
            return;
        }
    }

    // Snapshot unshifted native `(x, top_inset)` in logical points on first valid sync.
    let baseline = *traffic_light_baseline.get_or_insert_with(|| {
        let mut snap = [(0.0f64, 0.0f64); 3];
        for (i, btn) in buttons.iter().enumerate() {
            let f = btn.frame();
            let sv = unsafe { btn.superview() };
            let sh = sv.as_ref().map(|v| v.frame().size.height).unwrap_or(init_sh);
            let flipped = sv.as_ref().is_some_and(|v| v.isFlipped());
            let top_inset = if flipped {
                f.origin.y
            } else {
                sh - (f.origin.y + f.size.height)
            };
            snap[i] = (f.origin.x, top_inset);
        }
        snap
    });

    let [dx, dy] = macos_traffic_light_offset.unwrap_or([0.0, 0.0]);
    let btn_h = close_btn.frame().size.height;
    let max_target_top = baseline
        .iter()
        .map(|&(_, native_top)| native_top + dy)
        .fold(0.0f64, f64::max);
    let requested_container_h = macos_titlebar_height
        .map(|h| (h - 6.0).max(0.0))
        .unwrap_or(0.0);
    let min_titlebar_h = (max_target_top + btn_h + 4.0).max(requested_container_h);

    let mut changed_any = false;
    let titlebar_container = unsafe { titlebar_view.superview() };
    if let Some(ref container) = titlebar_container {
        let mut cf = container.frame();
        if cf.size.height < min_titlebar_h - 0.05 {
            let parent_flipped = unsafe { container.superview() }.is_some_and(|p| p.isFlipped());
            if !parent_flipped {
                let top_edge = cf.origin.y + cf.size.height;
                cf.origin.y = top_edge - min_titlebar_h;
            }
            cf.size.height = min_titlebar_h;
            container.setFrame(cf);
            changed_any = true;
        }
    }

    let mut tf = titlebar_view.frame();
    if tf.size.height < min_titlebar_h - 0.05 {
        let parent_flipped = titlebar_container.as_ref().is_some_and(|c| c.isFlipped());
        if !parent_flipped {
            let top_edge = tf.origin.y + tf.size.height;
            tf.origin.y = top_edge - min_titlebar_h;
        }
        tf.size.height = min_titlebar_h;
        titlebar_view.setFrame(tf);
        changed_any = true;
    }

    if macos_traffic_light_offset.is_some() {
        let cur_sh = titlebar_view.frame().size.height;
        let is_flipped = titlebar_view.isFlipped();
        for (btn, &(native_x, native_top)) in buttons.iter().zip(baseline.iter()) {
            let f = btn.frame();
            let target_x = native_x + dx;
            let target_top = native_top + dy;
            let target_y = if is_flipped {
                target_top
            } else {
                cur_sh - (target_top + f.size.height)
            };
            if (f.origin.x - target_x).abs() > 0.05 || (f.origin.y - target_y).abs() > 0.05 {
                btn.setFrameOrigin(NSPoint::new(target_x, target_y));
                changed_any = true;
            }
        }
    }

    if changed_any {
        titlebar_view.updateTrackingAreas();
    }
}
