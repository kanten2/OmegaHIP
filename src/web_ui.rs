//! Same-origin chat assets shared by the inference servers and the model router.
use axum::{Router, http::header, routing::get};
use std::net::SocketAddr;

pub(crate) fn routes() -> Router {
    let mut app = Router::new();
    for (path, mime, source) in [
        ("/", "text/html; charset=utf-8", include_str!("../web/index.html")),
        ("/assets/chat.css", "text/css; charset=utf-8", include_str!("../web/chat.css")),
        ("/assets/i18n.js", "text/javascript; charset=utf-8", include_str!("../web/i18n.js")),
        ("/assets/doc_extract.js", "text/javascript; charset=utf-8", include_str!("../web/doc_extract.js")),
        ("/assets/chat.js", "text/javascript; charset=utf-8", include_str!("../web/chat.js")),
    ] {
        app = app.route(path, get(move || async move {
            ([
                (header::CONTENT_TYPE, mime),
                (header::CACHE_CONTROL, "no-store"),
                (header::X_CONTENT_TYPE_OPTIONS, "nosniff"),
                (header::CONTENT_SECURITY_POLICY,
                    "default-src 'none'; style-src 'self'; script-src 'self'; connect-src 'self'; img-src 'self' data:; base-uri 'none'; form-action 'none'; frame-ancestors 'none'"),
            ], source)
        }));
    }
    app
}

pub(crate) fn announce(addr: SocketAddr, open: bool) {
    eprintln!("Web UI: http://{addr}/");
    if open {
        eprintln!("{}", crate::i18n_cli::press_ctrl_c());
        #[cfg(windows)]
        tokio::task::spawn_blocking(move || open_browser(addr));
    }
}

#[cfg(windows)]
fn open_browser(addr: SocketAddr) {
    #[link(name = "shell32")]
    unsafe extern "system" {
        fn ShellExecuteW(hwnd: isize, verb: *const u16, file: *const u16,
            args: *const u16, dir: *const u16, show: i32) -> isize;
    }
    let url = format!("http://{addr}/");
    let wide: Vec<_> = url.encode_utf16().chain([0]).collect();
    let null = std::ptr::null();
    // SAFETY: NUL-terminated URL from a bound loopback socket, valid throughout the call.
    let status = unsafe { ShellExecuteW(0, null, wide.as_ptr(), null, null, 1) };
    if status <= 32 {
        eprintln!("Warning: browser launch failed ({status}). Open {url} manually.");
    }
}
