//! CORS preflight + optional Bearer API key middleware for Open WebUI and LAN clients.
//! Zero external crates; keeps admin endpoints protected by `control::allowed`.
use axum::{
    extract::{Request, State},
    http::{HeaderMap, HeaderName, HeaderValue, Method, StatusCode, header},
    middleware::Next,
    response::{IntoResponse, Response},
};
use serde_json::json;
use std::sync::Arc;

#[derive(Clone, Debug, Default)]
pub struct ApiGuard {
    pub api_key: Option<String>,
    pub cors_origins: Vec<String>,
    pub allow_any_origin: bool,
}

impl ApiGuard {
    pub fn from_opts(api_key: Option<String>, cors_origin: Option<String>) -> Self {
        let key = api_key
            .or_else(|| std::env::var("OMEGA_API_KEY").ok())
            .map(|s| s.trim().to_owned())
            .filter(|s| !s.is_empty());
        let raw_cors = cors_origin
            .or_else(|| std::env::var("OMEGA_CORS_ORIGIN").ok())
            .unwrap_or_default();
        let mut cors_origins = Vec::new();
        let mut allow_any_origin = false;
        for part in raw_cors.split(',').map(str::trim).filter(|s| !s.is_empty()) {
            if part == "*" {
                allow_any_origin = true;
            } else {
                cors_origins.push(part.trim_end_matches('/').to_owned());
            }
        }
        Self { api_key: key, cors_origins, allow_any_origin }
    }

    pub fn has_api_key(&self) -> bool {
        self.api_key.is_some()
    }

    pub fn verify_bearer(&self, headers: &HeaderMap) -> bool {
        let Some(expected) = self.api_key.as_deref() else {
            return false;
        };
        if let Some(auth) = headers.get(header::AUTHORIZATION).and_then(|v| v.to_str().ok())
            && let Some(token) = auth.strip_prefix("Bearer ").or_else(|| auth.strip_prefix("bearer "))
            && const_time_eq(token.trim().as_bytes(), expected.as_bytes())
        {
            return true;
        }
        if let Some(key) = headers.get("x-api-key").and_then(|v| v.to_str().ok())
            && const_time_eq(key.trim().as_bytes(), expected.as_bytes())
        {
            return true;
        }
        false
    }

    fn matched_origin(&self, headers: &HeaderMap, path: &str) -> Option<String> {
        // Never grant cross-origin access to sensitive system admin endpoints.
        if is_strict_admin_path(path) {
            return None;
        }
        let origin = headers.get(header::ORIGIN)?.to_str().ok()?.trim();
        if origin.is_empty() {
            return None;
        }
        if self.allow_any_origin {
            return Some(if self.api_key.is_some() { origin.to_owned() } else { "*".to_owned() });
        }
        let norm = origin.trim_end_matches('/');
        if self.cors_origins.iter().any(|o| o.eq_ignore_ascii_case(norm)) {
            return Some(origin.to_owned());
        }
        if is_loopback_origin(norm) {
            return Some(origin.to_owned());
        }
        None
    }
}

fn const_time_eq(a: &[u8], b: &[u8]) -> bool {
    if a.len() != b.len() {
        return false;
    }
    let mut diff = 0u8;
    for (&x, &y) in a.iter().zip(b.iter()) {
        diff |= x ^ y;
    }
    diff == 0
}

fn is_loopback_origin(origin: &str) -> bool {
    let Some(rest) = origin.strip_prefix("http://").or_else(|| origin.strip_prefix("https://")) else {
        return false;
    };
    let host = if let Some(h) = rest.strip_prefix('[') {
        h.split(']').next().unwrap_or("")
    } else {
        rest.split(':').next().unwrap_or("")
    };
    host.eq_ignore_ascii_case("localhost") || host == "127.0.0.1" || host == "::1"
}

fn is_strict_admin_path(path: &str) -> bool {
    path.starts_with("/api/system/") || path == "/api/models/rescan" || path == "/api/models/cancel"
}

fn requires_auth(path: &str) -> bool {
    if path == "/health" || path == "/" || path.starts_with("/assets/") {
        return false;
    }
    path.starts_with("/v1/")
        || matches!(
            path,
            "/api/version"
                | "/api/tags"
                | "/api/ps"
                | "/api/show"
                | "/api/chat"
                | "/api/generate"
                | "/api/embed"
                | "/api/embeddings"
                | "/api/models/load"
                | "/api/models/unload"
                | "/api/status"
        )
}

fn apply_cors(headers: &mut HeaderMap, allow_origin: &str) {
    if let Ok(v) = HeaderValue::from_str(allow_origin) {
        headers.insert(header::ACCESS_CONTROL_ALLOW_ORIGIN, v);
    }
    headers.insert(
        header::ACCESS_CONTROL_ALLOW_METHODS,
        HeaderValue::from_static("GET, POST, OPTIONS"),
    );
    headers.insert(
        header::ACCESS_CONTROL_ALLOW_HEADERS,
        HeaderValue::from_static(
            "Authorization, Content-Type, X-Requested-With, x-api-key, anthropic-version, anthropic-beta",
        ),
    );
    headers.insert(
        HeaderName::from_static("access-control-max-age"),
        HeaderValue::from_static("600"),
    );
    headers.insert(header::VARY, HeaderValue::from_static("Origin"));
}

pub async fn middleware(
    State(guard): State<Arc<ApiGuard>>,
    req: Request,
    next: Next,
) -> Response {
    let path = req.uri().path().to_owned();
    let cors = guard.matched_origin(req.headers(), &path);
    if req.method() == Method::OPTIONS {
        let mut resp = StatusCode::NO_CONTENT.into_response();
        if let Some(origin) = cors {
            apply_cors(resp.headers_mut(), &origin);
        }
        return resp;
    }
    if guard.api_key.is_some() && requires_auth(&path) && !guard.verify_bearer(req.headers()) {
        let mut resp = (
            StatusCode::UNAUTHORIZED,
            axum::Json(json!({"error": {"message": "Invalid or missing Bearer API key", "code": 401}})),
        )
            .into_response();
        resp.headers_mut().insert(
            header::WWW_AUTHENTICATE,
            HeaderValue::from_static("Bearer realm=\"OmegaHIP\""),
        );
        if let Some(origin) = cors {
            apply_cors(resp.headers_mut(), &origin);
        }
        return resp;
    }
    let mut resp = next.run(req).await;
    if let Some(origin) = cors {
        apply_cors(resp.headers_mut(), &origin);
    }
    resp
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bearer_and_loopback_cors_rules() {
        let g = ApiGuard::from_opts(Some("secret-123".into()), Some("http://192.168.1.50:3000".into()));
        let mut h = HeaderMap::new();
        assert!(!g.verify_bearer(&h));
        h.insert(header::AUTHORIZATION, HeaderValue::from_static("Bearer wrong"));
        assert!(!g.verify_bearer(&h));
        h.insert(header::AUTHORIZATION, HeaderValue::from_static("Bearer secret-123"));
        assert!(g.verify_bearer(&h));

        let mut xk = HeaderMap::new();
        xk.insert("x-api-key", HeaderValue::from_static("secret-123"));
        assert!(g.verify_bearer(&xk));

        let mut ch = HeaderMap::new();
        ch.insert(header::ORIGIN, HeaderValue::from_static("http://localhost:3000"));
        assert_eq!(g.matched_origin(&ch, "/v1/chat/completions").as_deref(), Some("http://localhost:3000"));
        assert_eq!(g.matched_origin(&ch, "/api/system/shutdown"), None);

        ch.insert(header::ORIGIN, HeaderValue::from_static("http://192.168.1.50:3000"));
        assert_eq!(g.matched_origin(&ch, "/api/tags").as_deref(), Some("http://192.168.1.50:3000"));

        ch.insert(header::ORIGIN, HeaderValue::from_static("https://evil.example"));
        assert_eq!(g.matched_origin(&ch, "/v1/models"), None);
    }
}
