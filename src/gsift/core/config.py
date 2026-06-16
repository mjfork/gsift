"""Configuration loading for gsift.

This module provides XDG-compliant configuration handling:
- Config files stored in ~/.config/gsift/
- Data files stored in ~/.local/share/gsift/<profile>/
- YAML configuration with Pydantic validation
"""

import os
import re
from pathlib import Path
from typing import Optional

import yaml
from platformdirs import user_config_dir, user_data_dir
from pydantic import BaseModel, Field, field_validator

# Regex pattern for extracting Drive IDs from URLs
_DRIVE_URL_PATTERN = re.compile(r'(?:folders/|file/d/|open\?id=|id=)([-\w]{19,})')
# Bare ID pattern: 19+ chars (shared drives are 19, folders/files are 25+)
_BARE_ID_PATTERN = re.compile(r'^[-\w]{19,}$')


def extract_drive_id(url_or_id: str) -> Optional[str]:
    """Extract Google Drive folder/file ID from URL or bare ID.

    Args:
        url_or_id: Either a bare Drive ID, a full Drive URL, or "root" for My Drive.

    Returns:
        The extracted Drive ID, or None if no valid ID found.

    Examples:
        >>> extract_drive_id("1ABC123DEF456GHI789JKL012MNO")
        '1ABC123DEF456GHI789JKL012MNO'
        >>> extract_drive_id("https://drive.google.com/drive/folders/1ABC123DEF456GHI789JKL012MNO")
        '1ABC123DEF456GHI789JKL012MNO'
        >>> extract_drive_id("root")
        'root'
    """
    # Handle special "root" alias for My Drive
    if url_or_id.lower() == "root":
        return "root"

    # Check if it's a bare ID first
    if _BARE_ID_PATTERN.match(url_or_id):
        return url_or_id

    # Try to extract from URL
    match = _DRIVE_URL_PATTERN.search(url_or_id)
    if match:
        return match.group(1)

    return None

APP_NAME = "gsift"


def get_config_dir() -> Path:
    """Get XDG config directory (~/.config/gsift/).

    Returns:
        Path to the configuration directory.
    """
    return Path(user_config_dir(APP_NAME))


def get_data_dir(profile: str = "default") -> Path:
    """Get XDG data directory for a profile (~/.local/share/gsift/<profile>/).

    If GSIFT_DATA_DIR is set, it overrides the XDG base directory.

    Args:
        profile: Profile name for data isolation.

    Returns:
        Path to the profile's data directory.
    """
    base = os.environ.get("GSIFT_DATA_DIR")
    if base:
        return Path(base) / profile
    return Path(user_data_dir(APP_NAME)) / profile


def get_config_file() -> Path:
    """Get path to config.yaml.

    Returns:
        Path to the configuration file.
    """
    return get_config_dir() / "config.yaml"


class LLMConfig(BaseModel):
    """LLM configuration for summarization."""

    provider: str = Field(
        default="litellm",
        description="Provider: 'litellm' for API, 'claude-cli' for Claude Code CLI",
    )
    model: str = Field(
        default="claude-sonnet-4-20250514",
        description="LiteLLM model identifier (ignored for claude-cli)",
    )
    max_tokens_short: int = Field(
        default=100,
        description="Max tokens for short docs (<1000 chars)",
    )
    max_tokens_medium: int = Field(
        default=300,
        description="Max tokens for medium docs (1000-10000 chars)",
    )
    max_tokens_long: int = Field(
        default=500,
        description="Max tokens for long docs (>10000 chars)",
    )
    temperature: float = Field(
        default=0.3,
        description="Lower temp for consistent summaries",
    )


class EmbeddingConfig(BaseModel):
    """Embedding configuration for a profile."""

    model: str = Field(
        default="sentence-transformers/all-MiniLM-L6-v2",
        description="Sentence-transformers model identifier",
    )
    batch_size: int = Field(
        default=32,
        description="Batch size for encoding (32 for GPU, 8-16 for CPU)",
    )
    device: str | None = Field(
        default=None,
        description="Device override (cuda, mps, cpu). None = auto-detect",
    )


class VisionConfig(BaseModel):
    """Vision model configuration for image descriptions."""

    provider: str = Field(
        default="litellm",
        description="Provider: 'litellm' for API, 'claude-cli' for Claude Code CLI",
    )
    model: str = Field(
        default="claude-sonnet-4-20250514",
        description="LiteLLM model identifier with vision support (ignored for claude-cli)",
    )
    max_tokens: int = Field(
        default=500,
        description="Max tokens for image description",
    )
    temperature: float = Field(
        default=0.3,
        description="Lower temp for consistent descriptions",
    )


class MediaConfig(BaseModel):
    """Media processing configuration."""

    enabled: bool = Field(
        default=True,
        description="Enable/disable media processing entirely",
    )
    vision: VisionConfig = Field(
        default_factory=VisionConfig,
        description="Vision model settings for images",
    )
    whisper_model: str = Field(
        default="base",
        description="Whisper model size: tiny, base, small, medium, large, turbo",
    )
    max_video_duration: int = Field(
        default=3600,
        description="Max video duration in seconds (default 1 hour)",
    )


class ServerConfig(BaseModel):
    """HTTP server configuration."""

    api_key: Optional[str] = Field(
        default=None,
        description="API key for Bearer token auth. None = no auth required.",
    )
    admin_api_key: Optional[str] = Field(
        default=None,
        description="Separate API key for /admin/* routes. None = no auth required.",
    )
    cors_origins: list[str] = Field(
        default_factory=lambda: ["http://localhost", "http://127.0.0.1"],
        description="Allowed CORS origins. Defaults to localhost only.",
    )
    host: str = Field(
        default="127.0.0.1",
        description="Bind address. Use 0.0.0.0 for all interfaces, 127.0.0.1 for local only.",
    )
    require_tailscale: bool = Field(
        default=False,
        description="Require Tailscale interface for binding (legacy behavior).",
    )


class IndexPathConfig(BaseModel):
    """Configuration for a single Drive path to index."""

    path: str = Field(
        description="Folder ID or full Drive URL",
    )
    label: Optional[str] = Field(
        default=None,
        description="Human-readable label for this path",
    )


class IndexConfig(BaseModel):
    """Configuration for index command."""

    paths: list[IndexPathConfig] = Field(
        default_factory=list,
        description="Drive paths to crawl",
    )
    permission_refresh_enabled: bool = Field(
        default=True,
        description="Enable periodic permission refresh for indexed files",
    )
    permission_refresh_interval_hours: int = Field(
        default=24,
        description="Refresh permissions for files not updated in this many hours",
    )
    permission_refresh_batch_size: int = Field(
        default=100,
        description="Maximum files to refresh per sync run (prevents quota exhaustion)",
    )

    @field_validator('paths', mode='before')
    @classmethod
    def _convert_paths(cls, v: list) -> list[dict]:
        """Convert string paths to IndexPathConfig dicts."""
        if not isinstance(v, list):
            return v
        result = []
        for item in v:
            if isinstance(item, str):
                result.append({"path": item})
            else:
                result.append(item)
        return result


class ProfileConfig(BaseModel):
    """Configuration for a single profile."""

    service_account: Optional[str] = Field(
        default=None,
        description="Path to service account JSON file",
    )
    oauth_client_secret: Optional[str] = Field(
        default=None,
        description="Path to OAuth client_secret.json file for user authentication",
    )
    index: IndexConfig = Field(
        default_factory=IndexConfig,
        description="Index command configuration",
    )
    llm: LLMConfig = Field(
        default_factory=LLMConfig,
        description="LLM configuration for summarization",
    )
    embedding: EmbeddingConfig = Field(
        default_factory=EmbeddingConfig,
        description="Embedding configuration for vector generation",
    )
    media: MediaConfig = Field(
        default_factory=MediaConfig,
        description="Media processing configuration for images/videos",
    )
    server: ServerConfig = Field(
        default_factory=ServerConfig,
        description="HTTP server configuration",
    )


class GsiftConfig(BaseModel):
    """Root configuration model for gsift."""

    require_profile: bool = Field(
        default=False,
        description="Require explicit --profile flag (no default profile)",
    )
    default_profile: str = Field(
        default="default",
        description="Default profile name when --profile not specified",
    )
    profiles: dict[str, ProfileConfig] = Field(
        default_factory=dict,
        description="Profile-specific configurations",
    )


def load_config(config_path: Optional[Path] = None) -> GsiftConfig:
    """Load and validate configuration from YAML file.

    Args:
        config_path: Path to config file. If None, uses default XDG location.

    Returns:
        Validated GsiftConfig instance.

    If the config file doesn't exist or is empty, returns default configuration.
    """
    # GSIFT_CONFIG_FILE overrides the config file path (used in Docker deployments
    # to point at a volume-mounted config rather than the XDG default).
    if config_path is None:
        config_file_env = os.environ.get("GSIFT_CONFIG_FILE")
        config_path = Path(config_file_env) if config_file_env else get_config_file()

    if not config_path.exists():
        config = GsiftConfig()
    else:
        with open(config_path) as f:
            raw = yaml.safe_load(f)

        # Handle empty YAML files
        if raw is None:
            config = GsiftConfig()
        else:
            config = GsiftConfig.model_validate(raw)

    # If env var overrides are set but no profiles exist (e.g. Docker deployment
    # with only env vars and no config.yaml volume mount), auto-create the default
    # profile so the overrides below have something to apply to.
    _env_overrides = (
        os.environ.get("GSIFT_API_KEY"),
        os.environ.get("GSIFT_ADMIN_API_KEY"),
        os.environ.get("GSIFT_CORS_ORIGINS"),
        os.environ.get("GSIFT_EMBEDDING_MODEL"),
    )
    if not config.profiles and any(_env_overrides):
        config.profiles[config.default_profile] = ProfileConfig()

    # Apply GSIFT_EMBEDDING_MODEL env var override (takes precedence over config file).
    # This allows switching models without editing config, e.g. in CI or migrations.
    embedding_model_env = os.environ.get("GSIFT_EMBEDDING_MODEL")
    if embedding_model_env:
        for profile in config.profiles.values():
            profile.embedding.model = embedding_model_env

    # Apply GSIFT_API_KEY / GSIFT_ADMIN_API_KEY env var overrides.
    # Env vars take precedence over config file so secrets can be injected
    # without writing them to disk (e.g. Docker secrets, CI environments).
    gsift_api_key_env = os.environ.get("GSIFT_API_KEY")
    if gsift_api_key_env:
        for profile in config.profiles.values():
            profile.server.api_key = gsift_api_key_env

    gsift_admin_key_env = os.environ.get("GSIFT_ADMIN_API_KEY")
    if gsift_admin_key_env:
        for profile in config.profiles.values():
            profile.server.admin_api_key = gsift_admin_key_env

    # GSIFT_CORS_ORIGINS: comma-separated list overrides cors_origins in config.
    # Example: GSIFT_CORS_ORIGINS="https://app.example.com,https://admin.example.com"
    cors_origins_env = os.environ.get("GSIFT_CORS_ORIGINS")
    if cors_origins_env:
        origins = [o.strip() for o in cors_origins_env.split(",") if o.strip()]
        for profile in config.profiles.values():
            profile.server.cors_origins = origins

    return config


def save_config(config: GsiftConfig, config_path: Optional[Path] = None) -> None:
    """Save configuration to YAML file.

    Args:
        config: The GsiftConfig instance to serialize and write.
        config_path: Path to config file. If None, uses default XDG location.
    """
    if config_path is None:
        config_path = get_config_file()

    config_path.parent.mkdir(parents=True, exist_ok=True)

    # Serialize to dict, dropping fields that are None so the YAML stays minimal
    raw = config.model_dump(exclude_none=True)
    with open(config_path, "w") as f:
        yaml.dump(raw, f, default_flow_style=False, allow_unicode=True, sort_keys=False)


def ensure_data_dir(profile: str = "default") -> Path:
    """Ensure profile data directory exists.

    Args:
        profile: Profile name for data isolation.

    Returns:
        Path to the profile's data directory (created if needed).
    """
    data_dir = get_data_dir(profile)
    data_dir.mkdir(parents=True, exist_ok=True)
    return data_dir
