"""
title: OmegaHIP Control Tool
author: OmegaHIP
description: Inspect GPU VRAM/speed status, list local GGUF models, switch Standard/Fast mode, rescan models, and unload VRAM directly from Open WebUI.
version: 0.1.7
"""

import json
import urllib.error
import urllib.request
from typing import Optional
from pydantic import BaseModel, Field


class Tools:
    class Valves(BaseModel):
        omegahip_url: str = Field(
            default="http://127.0.0.1:19488",
            description="Base URL of the running OmegaHIP router (default 19488 for start-webui.bat; 19486 for CLI router).",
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
        """現在のGPU名、VRAM使用量、RAM、ロード中モデル、直近の速度を取得。Read live OmegaHIP status. No arguments."""
        s = self._request("GET", "/api/status")
        gpu = s.get("gpu") or {}
        sys_mem = s.get("system") or {}
        vram_gib = (s.get("vram_mib") or 0.0) / 1024.0 if s.get("vram_mib") is not None else None
        total_vram = (gpu.get("vram_bytes") or 0) / (1024**3)
        vram_pct = f" ({(vram_gib / total_vram) * 100.0:.1f}%)" if (vram_gib is not None and total_vram > 0) else ""
        ram_total = (sys_mem.get("ram_bytes") or 0) / (1024**3)
        ram_used = ram_total - (sys_mem.get("available_ram_bytes") or 0) / (1024**3)
        spec_parts = []
        if s.get("mtp") is not None:
            spec_parts.append(f"MTP: {'ON' if s.get('mtp') else 'OFF'}")
        if s.get("dflash2") is not None:
            spec_parts.append(f"DFlash2: {'ON' if s.get('dflash2') else 'OFF'}")
        spec_suffix = f" | {' / '.join(spec_parts)}" if spec_parts else ""
        lines = [
            f"OmegaHIP v{s.get('version', '?')} | State: {s.get('state', 'unknown')}",
            f"Model: {s.get('model') or '(none)'} | Mode: {s.get('prefill_mode') or '-'} | Context: {s.get('context') or '-'}{spec_suffix}",
            f"GPU: {gpu.get('name') or 'unknown'} | Dedicated VRAM: {f'{vram_gib:.2f}' if vram_gib is not None else '—'} / {total_vram:.1f} GiB{vram_pct} | GPU compute utilization: not reported | RAM: {ram_used:.1f} / {ram_total:.1f} GiB",
        ]
        last = s.get("last")
        if isinstance(last, dict) and last:
            def metric(key):
                value = last.get(key)
                return f"{value:.2f}" if isinstance(value, (int, float)) else "—"
            lines.append(
                f"Last speed: Prefill {metric('prefill')} tok/s | Decode {metric('decode')} tok/s | TTFT {metric('ttft')} ms"
            )
        return "\n".join(lines)

    def list_omegahip_models(self) -> str:
        """ローカルモデル一覧と画像認識対応を取得。引数・parameter タグは不要。List available models and Vision support. Call with {}."""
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
        """明示依頼時のみモデルをロード・切替。Load a model in standard or fast mode only on request."""
        payload = {"model": model_id, "prefill_mode": prefill_mode}
        if context is not None:
            payload["context"] = int(context)
        res = self._request("POST", "/api/models/load", payload)
        return f"Loaded {res.get('model', model_id)} (status={res.get('status')}, prefill_mode={res.get('prefill_mode', prefill_mode)})."

    def unload_omegahip_model(self) -> str:
        """明示依頼時のみモデルを解放。Unload only on explicit request, never for status queries."""
        res = self._request("POST", "/v1/models/unload", {})
        return f"OmegaHIP unload result: {res.get('status', 'ok')} (GPU VRAM freed)."

    def rescan_omegahip_models(self) -> str:
        """明示依頼時のみフォルダーを再スキャン。Rescan only on request, not for listing models."""
        res = self._request("POST", "/api/models/rescan", {})
        return f"Models directory rescanned (catalog revision {res.get('revision', '?')})."
