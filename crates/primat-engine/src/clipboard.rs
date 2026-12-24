/// Native macOS clipboard (`NSPasteboard`) helper for `TextInput` Copy/Cut/Paste (§6.2).
pub fn read_clipboard_text() -> Option<String> {
    #[cfg(target_os = "macos")]
    {
        use objc2_app_kit::{NSPasteboard, NSPasteboardTypeString};
        let pb = NSPasteboard::generalPasteboard();
        unsafe { pb.stringForType(NSPasteboardTypeString) }.map(|s| s.to_string())
    }
    #[cfg(not(target_os = "macos"))]
    {
        None
    }
}

pub fn write_clipboard_text(text: &str) {
    #[cfg(target_os = "macos")]
    {
        use objc2_app_kit::{NSPasteboard, NSPasteboardTypeString};
        use objc2_foundation::NSString;
        let pb = NSPasteboard::generalPasteboard();
        pb.clearContents();
        let ns = NSString::from_str(text);
        unsafe {
            let _ = pb.setString_forType(&ns, NSPasteboardTypeString);
        }
    }
    #[cfg(not(target_os = "macos"))]
    {
        let _ = text;
    }
}
