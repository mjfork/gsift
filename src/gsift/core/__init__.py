"""gsift core module.

This module provides core functionality for gsift:
- Configuration loading and validation
- XDG-compliant directory resolution
- Google Drive API client wrapper
"""

from gsift.core.config import (
    GsiftConfig,
    IndexConfig,
    IndexPathConfig,
    ProfileConfig,
    ServerConfig,
    ensure_data_dir,
    extract_drive_id,
    get_config_dir,
    get_config_file,
    get_data_dir,
    load_config,
)
from gsift.core.drive import (
    DriveService,
    create_drive_service,
)

__all__ = [
    "DriveService",
    "GsiftConfig",
    "IndexConfig",
    "IndexPathConfig",
    "ProfileConfig",
    "ServerConfig",
    "create_drive_service",
    "ensure_data_dir",
    "extract_drive_id",
    "get_config_dir",
    "get_config_file",
    "get_data_dir",
    "load_config",
]
