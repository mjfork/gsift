"""Tests for load_config() env var overrides when no profiles exist (SIF-32).

Covers the Docker cold-start scenario where GSIFT_API_KEY (and related env vars)
are set but there is no config.yaml — previously the env vars were silently ignored.
"""
import os
from pathlib import Path
from unittest.mock import patch

import pytest

from gsift.core.config import load_config, GsiftConfig, ProfileConfig


class TestEnvVarAutoProfile:
    """GSIFT_API_KEY et al. must work even when config.yaml has no profiles."""

    def test_api_key_creates_default_profile(self, tmp_path):
        """GSIFT_API_KEY set + no config file → default profile auto-created with key."""
        config_path = tmp_path / "nonexistent.yaml"
        with patch.dict(os.environ, {"GSIFT_API_KEY": "secret-token"}, clear=False):
            cfg = load_config(config_path)

        assert "default" in cfg.profiles
        assert cfg.profiles["default"].server.api_key == "secret-token"

    def test_admin_api_key_creates_default_profile(self, tmp_path):
        """GSIFT_ADMIN_API_KEY set + no config file → default profile auto-created."""
        config_path = tmp_path / "nonexistent.yaml"
        with patch.dict(os.environ, {"GSIFT_ADMIN_API_KEY": "admin-secret"}, clear=False):
            cfg = load_config(config_path)

        assert "default" in cfg.profiles
        assert cfg.profiles["default"].server.admin_api_key == "admin-secret"

    def test_api_key_with_empty_yaml(self, tmp_path):
        """GSIFT_API_KEY set + empty config.yaml → default profile auto-created."""
        config_path = tmp_path / "config.yaml"
        config_path.write_text("")  # empty YAML → raw is None

        with patch.dict(os.environ, {"GSIFT_API_KEY": "key-from-env"}, clear=False):
            cfg = load_config(config_path)

        assert "default" in cfg.profiles
        assert cfg.profiles["default"].server.api_key == "key-from-env"

    def test_both_keys_applied_to_auto_profile(self, tmp_path):
        """Both GSIFT_API_KEY and GSIFT_ADMIN_API_KEY applied to auto-created profile."""
        config_path = tmp_path / "nonexistent.yaml"
        env = {"GSIFT_API_KEY": "user-key", "GSIFT_ADMIN_API_KEY": "admin-key"}
        with patch.dict(os.environ, env, clear=False):
            cfg = load_config(config_path)

        profile = cfg.profiles["default"]
        assert profile.server.api_key == "user-key"
        assert profile.server.admin_api_key == "admin-key"

    def test_cors_origins_applied_to_auto_profile(self, tmp_path):
        """GSIFT_CORS_ORIGINS applied to auto-created profile when no config exists."""
        config_path = tmp_path / "nonexistent.yaml"
        env = {"GSIFT_API_KEY": "k", "GSIFT_CORS_ORIGINS": "https://app.example.com,https://other.com"}
        with patch.dict(os.environ, env, clear=False):
            cfg = load_config(config_path)

        assert cfg.profiles["default"].server.cors_origins == [
            "https://app.example.com",
            "https://other.com",
        ]

    def test_embedding_model_applied_to_auto_profile(self, tmp_path):
        """GSIFT_EMBEDDING_MODEL applied to auto-created profile when no config exists."""
        config_path = tmp_path / "nonexistent.yaml"
        env = {"GSIFT_EMBEDDING_MODEL": "sentence-transformers/all-mpnet-base-v2"}
        with patch.dict(os.environ, env, clear=False):
            cfg = load_config(config_path)

        assert "default" in cfg.profiles
        assert cfg.profiles["default"].embedding.model == "sentence-transformers/all-mpnet-base-v2"

    def test_no_env_vars_no_auto_profile(self, tmp_path):
        """Without any env var overrides, no profiles are auto-created."""
        config_path = tmp_path / "nonexistent.yaml"
        env_keys = ["GSIFT_API_KEY", "GSIFT_ADMIN_API_KEY", "GSIFT_CORS_ORIGINS", "GSIFT_EMBEDDING_MODEL"]
        env_patch = {k: "" for k in env_keys}
        # Remove these keys entirely from the environment
        with patch.dict(os.environ, {}, clear=False):
            for k in env_keys:
                os.environ.pop(k, None)
            cfg = load_config(config_path)

        assert cfg.profiles == {}

    def test_existing_profiles_not_duplicated(self, tmp_path):
        """When profiles already exist in config, auto-create logic does not fire."""
        import yaml
        config_path = tmp_path / "config.yaml"
        config_path.write_text(yaml.dump({
            "profiles": {
                "work": {"server": {"api_key": "from-file"}}
            }
        }))

        with patch.dict(os.environ, {"GSIFT_API_KEY": "from-env"}, clear=False):
            cfg = load_config(config_path)

        # Only the profile from the file should exist; env var overrides it but doesn't add "default"
        assert list(cfg.profiles.keys()) == ["work"]
        assert cfg.profiles["work"].server.api_key == "from-env"
