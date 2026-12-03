"""Gateway configuration, read from ``EVARISTE_*`` environment variables."""

from __future__ import annotations

from pathlib import Path
from typing import List, Optional

from pydantic_settings import BaseSettings, SettingsConfigDict


class ServerSettings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="EVARISTE_", extra="ignore")

    host: str = "0.0.0.0"
    port: int = 8080

    tenants_db: Optional[str] = None
    scan_path: Optional[Path] = None
    auth_token: Optional[str] = None
    openapi: bool = True

    cors_origins: str = ""
    cors_local: bool = True

    @property
    def multi_tenant(self) -> bool:
        return bool(self.tenants_db)

    @property
    def cors_origin_list(self) -> List[str]:
        return [o.strip() for o in self.cors_origins.split(",") if o.strip()]
