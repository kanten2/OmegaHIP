"""
title: OmegaHIP Control Tool
author: OmegaHIP
description: Inspect GPU VRAM/speed status, list local GGUF models, switch Standard/Fast mode, rescan models, and unload VRAM directly from Open WebUI.
version: 0.1.6
"""

import json
import urllib.error
import urllib.request
from typing import Optional
from pydantic import BaseModel, Field


class Tools:
    class Valves(BaseModel):
        omegahip_url: str = Field(
            default="http://127.0.0.1:19486",
            description="Base URL of the running OmegaHIP router (e.g. http://127.0.0.1:19486).",
        )
        api_key: str = Field(
            default="",
            description="Optional Bearer API key if OmegaHIP was started with --api-key.",
        )
        timeout_sec: int = Field(
            default=120,
            description="HTTP timeout in seconds (allow enough time for model loading).",
        )

    def __init__(self):
        self.valves = self.Valves()

    def _request(self, method: str, path: str, payload: Optional[dict] = None) -> dict:
        base = self.valves.omegahip_url.rstrip("/")
        url = f"{base}{path}"
        headers = {"Accept": "application/json"}
        if self.valves.api_key.strip():
            headers["Authorization"] = f"Bearer {self.valves.api_key.strip()}"
        data = None
        if payload is not None:
            data = json.dumps(payload).encode("utf-8")
            headers["Content-Type"] = "application/json"
        req = urllib.request.Request(url, data=data, headers=headers, method=method)
        try:
            with urllib.request.urlopen(req, timeout=self.valves.timeout_sec) as resp:
                raw = resp.read().decode("utf-8")
                return json.loads(raw) if raw.strip() else {"status": "ok"}
        except urllib.error.HTTPError as e:
            body = e.read().decode("utf-8", errors="replace")
            raise RuntimeError(f"HTTP {e.code}: {body}") from e

    def get_omegahip_status(self) -> str:
        """Show OmegaHIP GPU status, loaded model, VRAM/RAM usage, prefill mode, and recent speeds."""
        s = self._request("GET", "/api/status")
        gpu = s.get("gpu") or {}
        sys_mem = s.get("system") or {}
        vram_gib = (s.get("vram_mib") or 0.0) / 1024.0 if s.get("vram_mib") is not None else None
        total_vram = (gpu.get("vram_bytes") or 0) / (1024**3)
        ram_total = (sys_mem.get("ram_bytes") or 0) / (1024**3)
        ram_used = ram_total - (sys_mem.get("available_ram_bytes") or 0) / (1024**3)
        lines = [
            f"OmegaHIP v{s.get('version', '?')} | State: {s.get('state', 'unknown')}",
            f"Model: {s.get('model') or '(none)'} | Mode: {s.get('prefill_mode') or '-'} | Context: {s.get('context') or '-'}",
            f"GPU: {gpu.get('name') or 'unknown'} | VRAM: {f'{vram_gib:.2f}' if vram_gib is not None else '—'} / {total_vram:.1f} GiB | RAM: {ram_used:.1f} / {ram_total:.1f} GiB",
        ]
        last = s.get("last")
        if isinstance(last, dict) and last:
            lines.append(
                f"Last speed: Prefill {last.get('prefill', '—')} tok/s | Decode {last.get('decode', '—')} tok/s | TTFT {last.get('ttft', '—')} ms"
            )
        return "\n".join(lines)

    def list_omegahip_models(self) -> str:
        """List local models discovered by OmegaHIP, including Fast aliases, Vision, and Embedding capabilities."""
        res = self._request("GET", "/v1/models")
        rows = []
        for m in res.get("data", []):
            mid = m.get("id", "")
            caps = ((m.get("info") or {}).get("meta") or {}).get("capabilities") or {}
            tags = []
            if m.get("variant") == "fast":
                tags.append("Fast")
            if caps.get("vision"):
                tags.append("Vision")
            if caps.get("embedding"):
                tags.append("Embedding")
            tag_str = f" [{', '.join(tags)}]" if tags else ""
            rows.append(f"- {mid}{tag_str}")
        return "\n".join(rows) if rows else "No models found in OmegaHIP."

    def load_omegahip_model(
        self,
        model_id: str,
        prefill_mode: str = "standard",
        context: Optional[int] = None,
    ) -> str:
        """Load or switch a model onto the GPU. prefill_mode can be 'standard' or 'fast'."""
        payload = {"model": model_id, "prefill_mode": prefill_mode}
        if context is not None:
            payload["context"] = int(context)
        res = self._request("POST", "/api/models/load", payload)
        return f"Loaded {res.get('model', model_id)} (status={res.get('status')}, prefill_mode={res.get('prefill_mode', prefill_mode)})."

    def unload_omegahip_model(self) -> str:
        """Immediately unload the active model from GPU VRAM (returns dedicated VRAM to 0 B)."""
        res = self._request("POST", "/v1/models/unload", {})
        return f"OmegaHIP unload result: {res.get('status', 'ok')} (GPU VRAM freed)."

    def rescan_omegahip_models(self) -> str:
        """Rescan the models directory for newly added GGUF/mmproj/draft files without restarting."""
        res = self._request("POST", "/api/models/rescan", {})
        return f"Models directory rescanned (catalog revision {res.get('revision', '?')})."
