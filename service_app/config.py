"""Configuration loader for the FinServe-LLM customer service application."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict

try:
    from dotenv import load_dotenv
except ImportError:  # pragma: no cover
    load_dotenv = None


REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG_PATH = REPO_ROOT / "configs" / "service_app.json"

if load_dotenv is not None:
    env_file = REPO_ROOT / ".env"
    if env_file.is_file():
        load_dotenv(env_file, override=False)


@dataclass
class BusinessRules:
    max_auto_refund_cny: float = 500.0
    auto_settle_duplicate_max_cny: float = 100.0
    refund_window_days: int = 30
    max_failed_attempts_before_handoff: int = 2


@dataclass
class ProviderSpec:
    key: str
    label: str
    mode: str
    model: str = ""
    base_url: str = ""
    base_url_env: str = ""
    model_env: str = ""
    api_key_env: str = ""
    model_path_env: str = ""
    default_model_path: str = ""
    temperature: float = 0.1
    max_tokens: int = 768

    def resolve_base_url(self, override: str = "") -> str:
        if override.strip():
            return override.strip()
        if self.base_url_env:
            env_val = os.environ.get(self.base_url_env, "").strip()
            if env_val:
                return env_val
        return self.base_url

    def resolve_model(self, override: str = "") -> str:
        if override.strip():
            return override.strip()
        if self.model_env:
            env_val = os.environ.get(self.model_env, "").strip()
            if env_val:
                return env_val
        if self.mode == "local_transformers":
            env_path = os.environ.get(self.model_path_env, "").strip() if self.model_path_env else ""
            if env_path:
                return env_path
            return str(REPO_ROOT / self.default_model_path)
        return self.model

    def resolve_api_key(self, override: str = "") -> str:
        if override.strip():
            return override.strip()
        if self.api_key_env:
            return os.environ.get(self.api_key_env, "").strip()
        return ""


@dataclass
class AppConfig:
    app_name: str
    default_provider: str
    default_enable_reflection: bool
    default_user_id: str
    db_path: Path
    reference_date: str
    business_rules: BusinessRules = field(default_factory=BusinessRules)
    providers: Dict[str, ProviderSpec] = field(default_factory=dict)


def load_app_config(config_path: Path | None = None) -> AppConfig:
    path = Path(config_path) if config_path else DEFAULT_CONFIG_PATH
    raw: Dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
    rules_raw = raw.get("business_rules", {})
    rules = BusinessRules(
        max_auto_refund_cny=float(rules_raw.get("max_auto_refund_cny", 500.0)),
        auto_settle_duplicate_max_cny=float(rules_raw.get("auto_settle_duplicate_max_cny", 100.0)),
        refund_window_days=int(rules_raw.get("refund_window_days", 30)),
        max_failed_attempts_before_handoff=int(rules_raw.get("max_failed_attempts_before_handoff", 2)),
    )
    providers: Dict[str, ProviderSpec] = {}
    for key, spec in raw.get("providers", {}).items():
        providers[key] = ProviderSpec(
            key=key,
            label=spec.get("label", key),
            mode=spec.get("mode", "openai_compatible"),
            model=spec.get("model", ""),
            base_url=spec.get("base_url", ""),
            base_url_env=spec.get("base_url_env", ""),
            model_env=spec.get("model_env", ""),
            api_key_env=spec.get("api_key_env", ""),
            model_path_env=spec.get("model_path_env", ""),
            default_model_path=spec.get("default_model_path", ""),
            temperature=float(spec.get("temperature", 0.1)),
            max_tokens=int(spec.get("max_tokens", 768)),
        )
    db_rel = raw.get("db_path", "service_data/finserve_mock.db")
    db_path = Path(db_rel)
    if not db_path.is_absolute():
        db_path = REPO_ROOT / db_path
    return AppConfig(
        app_name=raw.get("app_name", "FinServe 智能客服系统"),
        default_provider=raw.get("default_provider", "dashscope_qwen25"),
        default_enable_reflection=bool(raw.get("default_enable_reflection", False)),
        default_user_id=raw.get("default_user_id", "U1001"),
        db_path=db_path,
        reference_date=raw.get("reference_date", "2026-12-08"),
        business_rules=rules,
        providers=providers,
    )
