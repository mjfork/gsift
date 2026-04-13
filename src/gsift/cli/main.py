"""CLI entry point for gsift.

This module provides the main Typer CLI application with:
- Structured error output (JSON or human-readable) - CLI-07
- Proper exit codes (0 for success, 1 for failure) - CLI-06
- Profile support via --profile flag
- Global --json flag for machine-readable output
"""

import json
import os
import sys
from dataclasses import dataclass, field as dataclass_field
from pathlib import Path
from typing import Any, Optional

import typer

from gsift import __version__
from gsift.cli.errors import GsiftError, format_error, format_response, handle_exception
from gsift.core import load_config


@dataclass
class HealthCheck:
    """Result of a single health check."""
    name: str
    status: str  # "pass", "warn", "fail"
    message: str
    details: dict[str, Any] = dataclass_field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """Convert to dictionary for JSON output."""
        result = {
            "name": self.name,
            "status": self.status,
            "message": self.message,
        }
        if self.details:
            result["details"] = self.details
        return result


app = typer.Typer(
    name="gsift",
    help="Semantic search for Google Drive",
    no_args_is_help=True,
    add_completion=True,
    pretty_exceptions_show_locals=False,  # Don't leak sensitive data
)

auth_app = typer.Typer(help="Authentication commands")
app.add_typer(auth_app, name="auth")


# Context key for storing CLI state
CTX_KEY = "gsift_ctx"


def get_ctx(ctx: typer.Context) -> dict[str, Any]:
    """Get the gsift CLI context from Typer context.

    Args:
        ctx: The Typer context.

    Returns:
        Dictionary with CLI state (profile, json_output, verbose).
    """
    return ctx.obj or {}


@app.callback(invoke_without_command=True)
def main(
    ctx: typer.Context,
    profile: Optional[str] = typer.Option(
        None, "--profile", "-p", help="Profile name"
    ),
    json_output: bool = typer.Option(
        False, "--json", help="Output as JSON"
    ),
    verbose: bool = typer.Option(
        False, "--verbose", "-v", help="Verbose output"
    ),
    cron: bool = typer.Option(
        False, "--cron", help="Cron mode: one-line summaries, no progress bars"
    ),
    remote: Optional[str] = typer.Option(
        None, "--remote", help="Remote server URL (e.g., http://100.x.x.x:8080)"
    ),
    show_version: bool = typer.Option(
        False, "--version", "-V", help="Show version and exit"
    ),
) -> None:
    """gsift: Semantic search for Google Drive."""
    # Handle --version flag
    if show_version:
        if json_output:
            typer.echo(json.dumps({"version": __version__}))
        else:
            typer.echo(f"gsift {__version__}")
        raise typer.Exit(code=0)

    # Load configuration
    from gsift.core.config import get_config_file
    config = load_config()
    _config_file_exists = get_config_file().exists()

    # Determine effective profile
    effective_profile = profile
    if effective_profile is None:
        effective_profile = config.default_profile

    # Store context for subcommands
    ctx.obj = {
        "profile": effective_profile,
        "json_output": json_output,
        "verbose": verbose,
        "cron": cron,
        "remote": remote,
        "config": config,
    }

    # First-run detection: if no config.yaml exists and the user isn't already
    # running `init` or `version`, print a one-line hint to stderr.
    if (
        not _config_file_exists
        and ctx.invoked_subcommand not in (None, "init", "version")
        and not show_version
    ):
        typer.echo(
            "Hint: no config found — run 'gsift init' to get started.",
            err=True,
        )

    # Show help if no subcommand
    if ctx.invoked_subcommand is None:
        typer.echo(ctx.get_help())


@app.command()
def init(ctx: typer.Context) -> None:
    """Interactive setup wizard — from zero to first search in 10 minutes.

    Creates ~/.config/gsift/config.yaml with your chosen authentication method,
    Drive folder, and API key.

    Examples:
        gsift init
        gsift --profile work init
    """
    import secrets
    import shutil

    from gsift.core.config import (
        IndexConfig,
        IndexPathConfig,
        ProfileConfig,
        ServerConfig,
        extract_drive_id,
        get_config_dir,
        get_config_file,
        save_config,
    )

    cli_ctx = get_ctx(ctx)
    profile_name = cli_ctx.get("profile", "default")
    config = cli_ctx.get("config")

    config_file = get_config_file()
    config_dir = get_config_dir()
    config_dir.mkdir(parents=True, exist_ok=True)

    typer.echo(f"gsift init — setting up profile '{profile_name}'")
    typer.echo()

    # ── Step 1: Auth method ───────────────────────────────────────────────────
    typer.echo("Authentication method:")
    typer.echo("  [1] OAuth (personal Drive — recommended for most users)")
    typer.echo("  [2] Service account (shared Drive / server deployments)")
    auth_choice = typer.prompt("Choose", default="1").strip()

    service_account_path: Optional[str] = None
    oauth_client_secret_path: Optional[str] = None

    if auth_choice == "2":
        raw_sa = typer.prompt("Path to service account JSON file").strip()
        sa_path = Path(raw_sa).expanduser()
        if not sa_path.exists():
            typer.echo(f"Error: file not found: {sa_path}", err=True)
            raise typer.Exit(code=1)
        dest = config_dir / sa_path.name
        if dest != sa_path:
            shutil.copy2(sa_path, dest)
            typer.echo(f"  Copied to {dest}")
        service_account_path = str(dest)
    else:
        raw_cs = typer.prompt("Path to client_secret.json").strip()
        cs_path = Path(raw_cs).expanduser()
        if not cs_path.exists():
            typer.echo(f"Error: file not found: {cs_path}", err=True)
            raise typer.Exit(code=1)
        dest = config_dir / cs_path.name
        if dest != cs_path:
            shutil.copy2(cs_path, dest)
            typer.echo(f"  Copied to {dest}")
        oauth_client_secret_path = str(dest)

    # ── Step 2: Folder to index ───────────────────────────────────────────────
    typer.echo()
    raw_folder = typer.prompt(
        'Folder to index (Drive URL, folder ID, or "root" for all of My Drive)',
        default="root",
    ).strip()
    folder_id = extract_drive_id(raw_folder)
    if not folder_id:
        typer.echo(f"Error: could not extract a Drive folder ID from: {raw_folder}", err=True)
        raise typer.Exit(code=1)

    # ── Step 3: Server API key ────────────────────────────────────────────────
    typer.echo()
    raw_key = typer.prompt(
        "Server API key (leave blank to auto-generate)",
        default="",
        hide_input=False,
    ).strip()
    api_key: Optional[str] = raw_key if raw_key else secrets.token_hex(32)
    generated = not raw_key

    # ── Step 4: Write config ──────────────────────────────────────────────────
    # Preserve any existing profiles; update or create the target profile.
    profile = config.profiles.get(profile_name, ProfileConfig())
    if service_account_path:
        profile.service_account = service_account_path
    if oauth_client_secret_path:
        profile.oauth_client_secret = oauth_client_secret_path
    profile.index = IndexConfig(paths=[IndexPathConfig(path=folder_id)])
    profile.server = ServerConfig(api_key=api_key)
    config.profiles[profile_name] = profile

    try:
        save_config(config)
    except OSError as e:
        typer.echo(f"Error: failed to write config: {e}", err=True)
        raise typer.Exit(code=1)

    typer.echo()
    typer.echo(f"✓ Config written to {config_file}")
    if oauth_client_secret_path:
        typer.echo(f"✓ client_secret.json copied to {config_dir}")
    if generated:
        typer.echo(f"✓ Generated API key: {api_key}")
    typer.echo()
    typer.echo("Next steps:")
    if oauth_client_secret_path:
        typer.echo("  gsift auth login          → Authenticate with Google (search)")
        typer.echo("  gsift auth login-index    → Authenticate with Google (Drive indexing)")
    typer.echo("  gsift index               → Crawl Drive")
    typer.echo("  gsift process             → Extract text")
    typer.echo("  gsift embed               → Generate embeddings")
    typer.echo("  gsift serve               → Start search server")
    typer.echo()
    typer.echo("Tip: run with --copy-url on headless/SSH hosts:")
    typer.echo("  gsift auth login --copy-url")

    raise typer.Exit(code=0)


@app.command()
def version(ctx: typer.Context) -> None:
    """Show version information."""
    cli_ctx = get_ctx(ctx)
    json_output = cli_ctx.get("json_output", False)

    if json_output:
        typer.echo(json.dumps({"version": __version__}))
    else:
        typer.echo(f"gsift {__version__}")
    raise typer.Exit(code=0)


@app.command()
def index(
    ctx: typer.Context,
    full: bool = typer.Option(
        False, "--full", help="Force full re-index, discarding existing token"
    ),
    dry_run: bool = typer.Option(
        False, "--dry-run", help="Preview changes without modifying index"
    ),
    resume: bool = typer.Option(
        False, "--resume", help="Resume interrupted crawl (full index only)"
    ),
    quiet: bool = typer.Option(
        False, "--quiet", "-q", help="No output, just exit code (for cron)"
    ),
) -> None:
    """Crawl configured Drive paths and update index.

    Automatically uses incremental sync if a change token exists.
    Use --full to force a complete re-index.
    Use --dry-run to preview what would change without modifying the index.
    """
    import logging
    from datetime import datetime

    from googleapiclient.errors import HttpError
    from rich.progress import Progress, SpinnerColumn, TextColumn, BarColumn, TaskProgressColumn

    from gsift.core import extract_drive_id
    from gsift.core.config import ensure_data_dir
    from gsift.core.drive import create_drive_service
    from gsift.crawler import CheckpointStore, DriveIndexer, IncrementalSync, hash_paths
    from gsift.crawler.perm_refresh import run_permission_refresh_batch
    from gsift.storage.metadata import SQLiteMetadataStore

    cli_ctx = get_ctx(ctx)
    config = cli_ctx.get("config")
    profile_name = cli_ctx.get("profile", "default")
    verbose = cli_ctx.get("verbose", False)
    json_output = cli_ctx.get("json_output", False)
    cron_mode = cli_ctx.get("cron", False)

    # Set up logging
    if verbose:
        logging.basicConfig(
            level=logging.INFO,
            format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        )

    # Get profile config
    profile_config = config.profiles.get(profile_name)
    if not profile_config:
        error = GsiftError(
            code="CONFIG_ERROR",
            message=f"Profile '{profile_name}' not found in config",
        )
        typer.echo(format_error(error, json_output), err=True)
        raise typer.Exit(code=1)

    # Determine authentication method: service account or OAuth
    use_oauth = False
    oauth_creds = None

    if not profile_config.service_account:
        # No service account - try OAuth
        if profile_config.oauth_client_secret:
            from gsift.auth.oauth import OAuthManager

            oauth_manager = OAuthManager(
                profile=profile_name,
                client_secrets_path=Path(profile_config.oauth_client_secret).expanduser(),
            )

            oauth_creds = oauth_manager.get_drive_credentials()
            if not oauth_creds:
                if not quiet:
                    typer.echo("No service account configured. Using OAuth for indexing.")
                    typer.echo("Drive access required - opening browser...")
                try:
                    oauth_creds = oauth_manager.login_for_drive()
                except Exception as e:
                    error = GsiftError(
                        code="AUTH_ERROR",
                        message=f"OAuth login failed: {e}",
                    )
                    typer.echo(format_error(error, json_output), err=True)
                    raise typer.Exit(code=1)

            use_oauth = True
        else:
            error = GsiftError(
                code="CONFIG_ERROR",
                message=f"No service_account or oauth_client_secret configured for profile '{profile_name}'",
                details={"hint": "Add service_account or oauth_client_secret to your config.yaml"},
            )
            typer.echo(format_error(error, json_output), err=True)
            raise typer.Exit(code=1)

    # Check index paths
    index_paths = profile_config.index.paths
    if not index_paths:
        error = GsiftError(
            code="CONFIG_ERROR",
            message=f"No index paths configured for profile '{profile_name}'",
            details={"hint": "Add 'index.paths' to your config.yaml"},
        )
        typer.echo(format_error(error, json_output), err=True)
        raise typer.Exit(code=1)

    # Extract folder IDs and labels from paths/URLs
    root_folders: list[tuple[str, str]] = []  # (folder_id, label)
    for path_config in index_paths:
        folder_id = extract_drive_id(path_config.path)
        if not folder_id:
            error = GsiftError(
                code="CONFIG_ERROR",
                message=f"Invalid Drive path: {path_config.path}",
                details={"label": path_config.label},
            )
            typer.echo(format_error(error, json_output), err=True)
            raise typer.Exit(code=1)
        root_folders.append((folder_id, path_config.label))

    try:
        # Create Drive service (service account or OAuth)
        if use_oauth:
            drive = create_drive_service(oauth_credentials=oauth_creds)
        else:
            drive = create_drive_service(service_account_path=profile_config.service_account)

        # Acquire lock to prevent duplicate instances
        data_dir = ensure_data_dir(profile_name)

        from gsift.core.lock import acquire_lock

        with acquire_lock(data_dir, "index") as lock:
            if not lock.acquired:
                if cron_mode:
                    typer.echo("index: skipped (locked)")
                elif json_output:
                    typer.echo(json.dumps({"status": "skipped", "reason": "locked"}))
                elif not quiet:
                    typer.echo(lock.message)
                raise typer.Exit(code=0)

            # Set up storage
            db_path = data_dir / "metadata.db"

            metadata_store = SQLiteMetadataStore(db_path)
            metadata_store.initialize()

            # Compute path hash for change detection
            path_hash = hash_paths([p.path for p in index_paths])

            # Determine sync mode
            sync = IncrementalSync(
                drive_service=drive,
                metadata_store=metadata_store,
                indexed_paths=[p.path for p in index_paths],
                verbose=verbose,
            )

            can_incremental, reason = sync.should_do_incremental(force_full=full)

            if can_incremental:
                # Incremental sync
                sync_state = metadata_store.get_sync_state()
                token = sync_state["change_token"]

                if not quiet and not json_output and not cron_mode:
                    typer.echo("Running incremental sync...")

                try:
                    if not quiet and not json_output and not cron_mode:
                        # Use Rich progress bar
                        with Progress(
                            SpinnerColumn(),
                            TextColumn("[progress.description]{task.description}"),
                            BarColumn(),
                            TaskProgressColumn(),
                            disable=dry_run,  # No progress for dry run
                        ) as progress:
                            task = progress.add_task("Syncing changes...", total=None)
                            stats, new_token = sync.sync(token, dry_run=dry_run)
                            progress.update(task, completed=True, total=1)
                    else:
                        stats, new_token = sync.sync(token, dry_run=dry_run)

                    # Update sync state (only if not dry-run and got new token)
                    if not dry_run and new_token:
                        metadata_store.update_sync_state(
                            change_token=new_token,
                            last_sync_time=datetime.utcnow(),
                            indexed_path_hash=path_hash,
                        )

                    # Process retry queue
                    if not dry_run:
                        retried = sync.process_retry_queue()
                        if retried > 0 and verbose:
                            typer.echo(f"Retried {retried} previously failed files")

                    # Periodic permission refresh (runs after sync, skipped on dry-run)
                    perm_refreshed = 0
                    perm_errors = 0
                    if not dry_run and profile_config.index.permission_refresh_enabled:
                        perm_refreshed, perm_errors = run_permission_refresh_batch(
                            drive_service=drive,
                            metadata_store=metadata_store,
                            interval_hours=profile_config.index.permission_refresh_interval_hours,
                            batch_size=profile_config.index.permission_refresh_batch_size,
                        )

                    # Output results
                    if json_output:
                        output = stats.to_dict()
                        output["dry_run"] = dry_run
                        if profile_config.index.permission_refresh_enabled:
                            output["permission_refresh"] = {
                                "refreshed": perm_refreshed,
                                "errors": perm_errors,
                            }
                        typer.echo(json.dumps(output, indent=2))
                    elif cron_mode:
                        typer.echo(f"index: {stats.format_summary()}")
                        if profile_config.index.permission_refresh_enabled:
                            typer.echo(
                                f"perm-refresh: {perm_refreshed} refreshed, {perm_errors} errors"
                            )
                    elif not quiet:
                        prefix = "[DRY RUN] " if dry_run else ""
                        typer.echo(f"{prefix}Sync complete: {stats.format_summary()}")
                        if stats.failed > 0:
                            typer.echo(f"  {stats.failed} failed (will retry on next sync)", err=True)
                        if not dry_run and profile_config.index.permission_refresh_enabled and (
                            perm_refreshed > 0 or perm_errors > 0
                        ):
                            typer.echo(
                                f"  Permission refresh: {perm_refreshed} files updated"
                                + (f", {perm_errors} errors" if perm_errors else "")
                            )

                    raise typer.Exit(code=0 if stats.failed == 0 else 1)

                except HttpError as e:
                    if e.resp.status == 410:
                        # Token expired - fall back to full
                        if not quiet:
                            typer.echo(
                                "Warning: Change token expired. Performing full re-index.",
                                err=True,
                            )
                        can_incremental = False
                        reason = "Token expired (410 error)"
                        # Clear the invalid sync state
                        metadata_store.clear_sync_state()
                    else:
                        raise

            if not can_incremental:
                # Full crawl
                if not quiet and not json_output:
                    if reason:
                        typer.echo(f"Note: {reason}", err=True)
                    typer.echo("Running full index...")

                # Set up checkpoint store
                checkpoint_db = data_dir / "checkpoints.db"
                crawl_id = None
                if resume:
                    # Try to find existing crawl to resume
                    temp_store = CheckpointStore(checkpoint_db)
                    crawl_id = temp_store.get_latest_crawl_id()
                    if crawl_id and verbose:
                        typer.echo(f"Resuming crawl: {crawl_id}")

                checkpoint_store = CheckpointStore(checkpoint_db, crawl_id)

                # Create indexer
                indexer = DriveIndexer(
                    drive_service=drive,
                    checkpoint_store=checkpoint_store,
                    metadata_store=metadata_store,
                    verbose=verbose,
                )

                # Run crawl
                if dry_run:
                    if json_output:
                        typer.echo(json.dumps({
                            "status": "dry_run",
                            "mode": "full",
                            "message": "Full index would be performed",
                            "paths": len(root_folders),
                        }))
                    else:
                        typer.echo("[DRY RUN] Would perform full index")
                    raise typer.Exit(code=0)

                stats = indexer.crawl(root_folders)

                # Get new token after full crawl
                new_token = drive.get_start_page_token()

                # Save sync state
                metadata_store.update_sync_state(
                    change_token=new_token,
                    last_sync_time=datetime.utcnow(),
                    last_full_sync_time=datetime.utcnow(),
                    indexed_path_hash=path_hash,
                )

                # Periodic permission refresh after full crawl
                # (full crawl already stamps permissions_refreshed_at on every
                # file via upsert_file_with_permissions, so the batch will be
                # empty immediately after a fresh crawl — this is intentional)
                perm_refreshed = 0
                perm_errors = 0
                if profile_config.index.permission_refresh_enabled:
                    perm_refreshed, perm_errors = run_permission_refresh_batch(
                        drive_service=drive,
                        metadata_store=metadata_store,
                        interval_hours=profile_config.index.permission_refresh_interval_hours,
                        batch_size=profile_config.index.permission_refresh_batch_size,
                    )

                # Output results
                if json_output:
                    output = {
                        "status": "success" if stats.errors == 0 else "partial",
                        "mode": "full",
                        "files_found": stats.files_found,
                        "folders_processed": stats.folders_processed,
                        "errors": stats.errors,
                        "duration_seconds": stats.duration_seconds,
                    }
                    if profile_config.index.permission_refresh_enabled:
                        output["permission_refresh"] = {
                            "refreshed": perm_refreshed,
                            "errors": perm_errors,
                        }
                    typer.echo(json.dumps(output))
                elif cron_mode:
                    typer.echo(f"index: {stats.files_found} files, {stats.errors} errors")
                    if profile_config.index.permission_refresh_enabled:
                        typer.echo(
                            f"perm-refresh: {perm_refreshed} refreshed, {perm_errors} errors"
                        )
                elif verbose:
                    typer.echo(
                        f"Index complete: {stats.files_found} files, "
                        f"{stats.folders_processed} folders, "
                        f"{stats.errors} errors "
                        f"({stats.duration_seconds:.1f}s)"
                    )
                    if profile_config.index.permission_refresh_enabled and (
                        perm_refreshed > 0 or perm_errors > 0
                    ):
                        typer.echo(
                            f"  Permission refresh: {perm_refreshed} files updated"
                            + (f", {perm_errors} errors" if perm_errors else "")
                        )
                elif not quiet:
                    typer.echo(f"Index complete: {stats.files_found} files indexed")
                elif stats.errors > 0:
                    # Quiet mode: only output errors to stderr
                    typer.echo(
                        f"Indexing completed with {stats.errors} error(s)",
                        err=True
                    )

                raise typer.Exit(code=0 if stats.errors == 0 else 1)

    except FileNotFoundError as e:
        error = GsiftError(
            code="FILE_NOT_FOUND",
            message=str(e),
        )
        typer.echo(format_error(error, json_output), err=True)
        raise typer.Exit(code=1)

    except HttpError as e:
        error = GsiftError(
            code="API_ERROR",
            message=f"Drive API error: {e}",
            details={"status": e.resp.status} if hasattr(e, 'resp') else {},
        )
        typer.echo(format_error(error, json_output), err=True)
        raise typer.Exit(code=1)

    except typer.Exit:
        # Re-raise typer.Exit so it's not caught as a generic exception
        raise

    except Exception as e:
        error = GsiftError(
            code="INDEX_ERROR",
            message=f"Indexing failed: {e}",
        )
        typer.echo(format_error(error, json_output), err=True)
        raise typer.Exit(code=1)


@app.command()
def process(
    ctx: typer.Context,
    retry_failed: bool = typer.Option(
        False, "--retry-failed", help="Retry previously failed extractions"
    ),
    retry_summaries: bool = typer.Option(
        False, "--retry-summaries", help="Retry failed/pending summaries for extracted files"
    ),
    file_id: Optional[str] = typer.Option(
        None, "--file-id", help="Process specific file by ID"
    ),
    embed: bool = typer.Option(
        False, "--embed", help="Also generate embeddings after summarization"
    ),
    skip_media: bool = typer.Option(
        False, "--skip-media", help="Skip image/video processing"
    ),
) -> None:
    """Extract content and generate summaries for indexed files.

    Processes files that have been indexed but not yet extracted/summarized.
    Supports documents (Google Workspace, PDF, DOCX) and media files
    (images, videos) with appropriate extractors.

    Media files (images/videos) are processed via:
    - Images: Vision model generates searchable descriptions
    - Videos: Audio transcription via local Whisper

    Use --retry-failed to re-attempt previously failed files.
    Use --embed to also generate embeddings for semantic search.
    Use --skip-media to process only documents (skip images/videos).

    Examples:
        gsift process                    # Process all pending files
        gsift process --embed            # Process and embed in one pass
        gsift process --skip-media       # Skip image/video processing
        gsift process --retry-failed     # Retry previously failed files
    """
    import logging

    from gsift.core.config import ensure_data_dir
    from gsift.core.drive import create_drive_service
    from gsift.extraction import (
        WorkspaceExtractor,
        BinaryExtractor,
        MediaExtractor,
    )
    from gsift.extraction.summarizer import create_summarizer
    from gsift.storage.metadata import SQLiteMetadataStore

    cli_ctx = get_ctx(ctx)
    config = cli_ctx.get("config")
    profile_name = cli_ctx.get("profile", "default")
    verbose = cli_ctx.get("verbose", False)
    json_output = cli_ctx.get("json_output", False)
    cron_mode = cli_ctx.get("cron", False)

    if verbose:
        logging.basicConfig(
            level=logging.INFO,
            format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        )
    logger = logging.getLogger(__name__)

    # Get profile config
    profile_config = config.profiles.get(profile_name)
    if not profile_config:
        error = GsiftError(
            code="CONFIG_ERROR",
            message=f"Profile '{profile_name}' not found",
        )
        typer.echo(format_error(error, json_output), err=True)
        raise typer.Exit(code=1)

    # Determine authentication method: service account or OAuth
    use_oauth = False
    oauth_creds = None

    if not profile_config.service_account:
        # No service account - try OAuth
        if profile_config.oauth_client_secret:
            from gsift.auth.oauth import OAuthManager

            oauth_manager = OAuthManager(
                profile=profile_name,
                client_secrets_path=Path(profile_config.oauth_client_secret).expanduser(),
            )

            oauth_creds = oauth_manager.get_drive_credentials()
            if not oauth_creds:
                if not json_output:
                    typer.echo("No service account configured. Using OAuth for Drive access.")
                    typer.echo("Drive access required - opening browser...")
                try:
                    oauth_creds = oauth_manager.login_for_drive()
                except Exception as e:
                    error = GsiftError(
                        code="AUTH_ERROR",
                        message=f"OAuth login failed: {e}",
                    )
                    typer.echo(format_error(error, json_output), err=True)
                    raise typer.Exit(code=1)

            use_oauth = True
        else:
            error = GsiftError(
                code="CONFIG_ERROR",
                message=f"No service_account or oauth_client_secret configured for profile '{profile_name}'",
                details={"hint": "Add service_account or oauth_client_secret to your config.yaml"},
            )
            typer.echo(format_error(error, json_output), err=True)
            raise typer.Exit(code=1)

    try:
        # Set up services
        if use_oauth:
            drive = create_drive_service(oauth_credentials=oauth_creds)
        else:
            drive = create_drive_service(service_account_path=profile_config.service_account)

        # Acquire lock to prevent duplicate instances
        data_dir = ensure_data_dir(profile_name)

        from gsift.core.lock import acquire_lock

        with acquire_lock(data_dir, "process") as lock:
            if not lock.acquired:
                if cron_mode:
                    typer.echo("process: skipped (locked)")
                elif json_output:
                    typer.echo(json.dumps({"status": "skipped", "reason": "locked"}))
                else:
                    typer.echo(lock.message)
                raise typer.Exit(code=0)

            db_path = data_dir / "metadata.db"
            metadata_store = SQLiteMetadataStore(db_path)

            # Create extractors
            workspace_extractor = WorkspaceExtractor(
                drive,
                service_account_path=profile_config.service_account if not use_oauth else None,
                oauth_credentials=oauth_creds if use_oauth else None,
            )
            binary_extractor = BinaryExtractor(drive)
            summarizer = create_summarizer(profile_config.llm)

            # Create media extractor (respects config enabled flag)
            media_extractor = None
            if not skip_media and profile_config.media.enabled:
                media_extractor = MediaExtractor(
                    drive_service=drive,
                    media_config=profile_config.media,
                )

            # Set up embedding service if --embed flag is set
            embedder = None
            vector_store = None
            if embed:
                from gsift.embedding import EmbeddingService
                from gsift.storage.vectors import ChromaVectorStore, ModelMismatchError

                embedder = EmbeddingService(profile_config.embedding)
                vector_store = ChromaVectorStore(
                    data_dir, model_slug=profile_config.embedding.model
                )
                try:
                    vector_store.initialize()
                except ModelMismatchError as e:
                    err = GsiftError(code="MODEL_MISMATCH", message=str(e))
                    typer.echo(format_error(err, json_output), err=True)
                    raise typer.Exit(code=1)
                # Validate dimensions before processing
                vector_store.validate_dimensions(embedder.dimensions)

            # Get files to process
            file_ids_list = [file_id] if file_id else None

            # Get files needing extraction
            files = metadata_store.get_files_for_processing(
                retry_failed=retry_failed,
                file_ids=file_ids_list,
            )

            # Also get files needing summarization (already extracted)
            files_for_summary = []
            if retry_summaries:
                files_for_summary = metadata_store.get_files_for_summarization(
                    retry_failed=True,  # Include pending and failed
                    file_ids=file_ids_list,
                )
                # Filter out files already in extraction list
                extracted_ids = {f.file_id for f in files}
                files_for_summary = [f for f in files_for_summary if f.file_id not in extracted_ids]

            if not files and not files_for_summary:
                if json_output:
                    typer.echo(json.dumps({"status": "complete", "processed": 0}))
                elif cron_mode:
                    typer.echo("process: 0 files, 0 errors")
                elif verbose:
                    typer.echo("No files to process")
                raise typer.Exit(code=0)

            # Process each file
            stats = {"processed": 0, "extracted": 0, "summarized": 0, "embedded": 0, "skipped": 0, "failed": 0, "media": 0}

            for file in files:
                if verbose:
                    logger.info(f"Processing: {file.name} ({file.mime_type})")

                # Select extractor
                extractor = None
                is_media = False

                if workspace_extractor.can_extract(file.mime_type):
                    extractor = workspace_extractor
                elif binary_extractor.can_extract(file.mime_type):
                    extractor = binary_extractor
                elif media_extractor and media_extractor.can_extract(file.mime_type):
                    extractor = media_extractor
                    is_media = True
                else:
                    metadata_store.update_processing_status(
                        file.file_id,
                        extraction_status="unsupported",
                        extraction_error=f"Unsupported MIME type: {file.mime_type}",
                    )
                    if vector_store:
                        try:
                            vector_store.delete(file.file_id)
                        except Exception:
                            pass  # Idempotent — OK if no vector exists
                    stats["failed"] += 1
                    continue

                # Extract content
                if is_media:
                    # Media extractor returns description directly (no separate summarization needed)
                    result = extractor.extract(
                        file.file_id,
                        file.mime_type,
                        filename=file.name,
                        folder_path=file.path or "",
                    )

                    if not result.success:
                        metadata_store.update_processing_status(
                            file.file_id,
                            extraction_status="failed",
                            extraction_error=result.error,
                        )
                        stats["failed"] += 1
                        logger.error(
                            "extraction_failed",
                            extra={
                                "event": "extraction_failed",
                                "file_id": file.file_id,
                                "error": result.error,
                                "attempt": 1,
                            },
                        )
                        continue

                    # Store description as summary (media description IS the summary)
                    metadata_store.update_processing_status(
                        file.file_id,
                        extraction_status="completed",
                        summary_status="completed",
                        summary=result.content,
                    )
                    stats["extracted"] += 1
                    stats["summarized"] += 1
                    stats["media"] += 1

                    if verbose:
                        logger.info(f"Media processed: {file.name}")

                    # For embedding, use the description as the summary
                    summary_for_embed = result.content
                else:
                    # Standard extraction + summarization flow
                    result = extractor.extract(file.file_id, file.mime_type)

                    if not result.success:
                        metadata_store.update_processing_status(
                            file.file_id,
                            extraction_status="failed",
                            extraction_error=result.error,
                        )
                        stats["failed"] += 1
                        logger.error(
                            "extraction_failed",
                            extra={
                                "event": "extraction_failed",
                                "file_id": file.file_id,
                                "error": result.error,
                                "attempt": 1,
                            },
                        )
                        continue

                    stats["extracted"] += 1

                    # Mark extraction complete, summarization pending
                    metadata_store.update_processing_status(
                        file.file_id,
                        extraction_status="completed",
                        summary_status="pending",
                    )

                    # Persist extracted text so --retry-summaries can skip re-extraction
                    metadata_store.update_extracted_text(
                        file_id=file.file_id,
                        extracted_text=result.content,
                    )

                    # Generate summary (passes full content - no truncation)
                    summary_result = summarizer.summarize(file.file_id, result.content)

                    if summary_result.success:
                        metadata_store.update_processing_status(
                            file.file_id,
                            summary_status="completed",
                            summary=summary_result.summary,
                        )
                        stats["summarized"] += 1
                    else:
                        metadata_store.update_processing_status(
                            file.file_id,
                            summary_status="failed",
                            summary_error=summary_result.error,
                        )
                        stats["failed"] += 1
                        if verbose:
                            logger.warning(f"Summarization failed: {summary_result.error}")
                        continue

                    # For embedding, use the generated summary
                    summary_for_embed = summary_result.summary

                # Generate embedding if --embed flag is set
                if embed and embedder and vector_store:
                    from gsift.search.permission_filter import (
                        build_permission_metadata,
                        compute_perm_hash,
                    )
                    # Fetch permissions for this file to attach to the vector.
                    _fdata = metadata_store.get_file_with_permissions(file.file_id)
                    _perms = _fdata.get("permissions", []) if _fdata else []
                    perm_meta = build_permission_metadata(_perms)
                    new_perm_hash = compute_perm_hash(_perms)

                    # Get existing hashes for change detection.
                    existing_hash = None
                    existing_perm_hash = None
                    if file.processing_status:
                        existing_hash = file.processing_status.embedding_hash
                        existing_perm_hash = file.processing_status.perm_hash

                    # Permission change → force re-embed even if content is unchanged.
                    if new_perm_hash != existing_perm_hash:
                        existing_hash = None

                    embed_result = embedder.embed_one(
                        file_id=file.file_id,
                        path=file.path or "",
                        name=file.name,
                        summary=summary_for_embed,
                        existing_hash=existing_hash,
                    )

                    if embed_result.success:
                        vector_store.add(
                            file_id=file.file_id,
                            embedding=embed_result.embedding,
                            metadata={
                                "path": file.path or "",
                                "name": file.name,
                                **perm_meta,
                            },
                        )
                        metadata_store.update_embedding_status(
                            file.file_id,
                            embedding_status="completed",
                            embedding_hash=embed_result.content_hash,
                            perm_hash=new_perm_hash,
                        )
                        stats["embedded"] += 1
                    elif embed_result.error and "unchanged" in embed_result.error.lower():
                        if new_perm_hash != existing_perm_hash:
                            vector_store.update_metadata(file.file_id, perm_meta)
                            metadata_store.update_embedding_status(
                                file.file_id,
                                perm_hash=new_perm_hash,
                            )
                        stats["skipped"] += 1
                        if verbose:
                            logger.info(f"Skipped (unchanged): {file.name}")
                    else:
                        metadata_store.update_embedding_status(
                            file.file_id,
                            embedding_status="failed",
                            embedding_error=embed_result.error,
                        )
                        if verbose:
                            logger.warning(f"Embedding failed: {embed_result.error}")

                stats["processed"] += 1

            # Process files needing only summarization (extraction already done)
            for file in files_for_summary:
                if verbose:
                    logger.info(f"Re-summarizing: {file.name}")

                # Use persisted extracted text if available to avoid re-extraction
                extracted_content = None
                if (
                    file.processing_status
                    and file.processing_status.extracted_text
                ):
                    extracted_content = file.processing_status.extracted_text
                else:
                    # Fallback: re-extract from Drive
                    extractor = None
                    if workspace_extractor.can_extract(file.mime_type):
                        extractor = workspace_extractor
                    elif binary_extractor.can_extract(file.mime_type):
                        extractor = binary_extractor

                    if not extractor:
                        stats["failed"] += 1
                        continue

                    result = extractor.extract(file.file_id, file.mime_type)
                    if not result.success:
                        metadata_store.update_processing_status(
                            file.file_id,
                            summary_status="failed",
                            summary_error=f"Re-extraction failed: {result.error}",
                        )
                        stats["failed"] += 1
                        continue

                    extracted_content = result.content

                # Generate summary
                summary_result = summarizer.summarize(file.file_id, extracted_content)

                if summary_result.success:
                    metadata_store.update_processing_status(
                        file.file_id,
                        summary_status="completed",
                        summary=summary_result.summary,
                    )
                    stats["summarized"] += 1

                    # Also embed if requested
                    if embed and embedder and vector_store:
                        from gsift.search.permission_filter import (
                            build_permission_metadata,
                            compute_perm_hash,
                        )
                        _fdata2 = metadata_store.get_file_with_permissions(
                            file.file_id
                        )
                        _perms2 = _fdata2.get("permissions", []) if _fdata2 else []
                        perm_meta2 = build_permission_metadata(_perms2)
                        new_perm_hash2 = compute_perm_hash(_perms2)

                        embed_result = embedder.embed_one(
                            file_id=file.file_id,
                            path=file.path or "",
                            name=file.name,
                            summary=summary_result.summary,
                        )
                        if embed_result.success:
                            vector_store.add(
                                file_id=file.file_id,
                                embedding=embed_result.embedding,
                                metadata={
                                    "path": file.path or "",
                                    "name": file.name,
                                    **perm_meta2,
                                },
                            )
                            metadata_store.update_embedding_status(
                                file.file_id,
                                embedding_status="completed",
                                embedding_hash=embed_result.content_hash,
                                perm_hash=new_perm_hash2,
                            )
                            stats["embedded"] += 1
                else:
                    metadata_store.update_processing_status(
                        file.file_id,
                        summary_status="failed",
                        summary_error=summary_result.error,
                    )
                    stats["failed"] += 1
                    if verbose:
                        logger.warning(f"Summarization failed: {summary_result.error}")

                stats["processed"] += 1

            # Output results
            if json_output:
                typer.echo(json.dumps({
                    "status": "success" if stats["failed"] == 0 else "partial",
                    "processed": stats["processed"],
                    "extracted": stats["extracted"],
                    "summarized": stats["summarized"],
                    "media": stats["media"],
                    "embedded": stats["embedded"],
                    "skipped": stats["skipped"],
                    "failed": stats["failed"],
                }, indent=2))
            elif cron_mode:
                typer.echo(f"process: {stats['processed']} files, {stats['failed']} errors")
            elif verbose:
                media_msg = f", {stats['media']} media" if stats["media"] > 0 else ""
                embed_msg = f", {stats['embedded']} embedded" if embed else ""
                typer.echo(
                    f"Process complete: {stats['processed']} files, "
                    f"{stats['extracted']} extracted, "
                    f"{stats['summarized']} summarized{media_msg}{embed_msg}, "
                    f"{stats['failed']} failed"
                )
            elif stats["failed"] > 0:
                typer.echo(
                    f"Processing completed with {stats['failed']} error(s)", err=True
                )

            raise typer.Exit(code=0 if stats["failed"] == 0 else 1)

    except FileNotFoundError as e:
        error = GsiftError(code="FILE_NOT_FOUND", message=str(e))
        typer.echo(format_error(error, json_output), err=True)
        raise typer.Exit(code=1)

    except ValueError as e:
        # Catch dimension mismatch errors
        error = GsiftError(code="DIMENSION_ERROR", message=str(e))
        typer.echo(format_error(error, json_output), err=True)
        raise typer.Exit(code=1)

    except typer.Exit:
        # Re-raise typer.Exit so it's not caught as a generic exception
        raise

    except Exception as e:
        error = GsiftError(code="PROCESS_ERROR", message=f"Processing failed: {e}")
        typer.echo(format_error(error, json_output), err=True)
        raise typer.Exit(code=1)


@app.command()
def embed(
    ctx: typer.Context,
    retry_failed: bool = typer.Option(
        False, "--retry-failed", help="Retry previously failed embeddings"
    ),
    force: bool = typer.Option(
        False, "--force", help="Re-embed all files (ignore hash checks)"
    ),
    file_id: Optional[str] = typer.Option(
        None, "--file-id", help="Embed specific file by ID"
    ),
    migrate_permissions: bool = typer.Option(
        False,
        "--migrate-permissions",
        help=(
            "Backfill permission metadata for all already-embedded documents "
            "without re-running the embedding model.  Run this once after "
            "upgrading to M2.3 to enable the ChromaDB permission pre-filter."
        ),
    ),
) -> None:
    """Generate embeddings for summarized files.

    Embeds files that have summaries but haven't been embedded yet.
    Use --force to re-embed everything regardless of hash.
    Use --migrate-permissions to backfill permission metadata on existing
    embedded documents (required once after upgrading to M2.3).
    """
    import logging

    from gsift.core.config import ensure_data_dir
    from gsift.embedding import EmbeddingService
    from gsift.storage.metadata import SQLiteMetadataStore
    from gsift.storage.vectors import ChromaVectorStore

    cli_ctx = get_ctx(ctx)
    config = cli_ctx.get("config")
    profile_name = cli_ctx.get("profile", "default")
    verbose = cli_ctx.get("verbose", False)
    json_output = cli_ctx.get("json_output", False)
    cron_mode = cli_ctx.get("cron", False)

    if verbose:
        logging.basicConfig(
            level=logging.INFO,
            format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        )
    logger = logging.getLogger(__name__)

    # Get profile config
    profile_config = config.profiles.get(profile_name)
    if not profile_config:
        error = GsiftError(
            code="CONFIG_ERROR",
            message=f"Profile '{profile_name}' not found",
        )
        typer.echo(format_error(error, json_output), err=True)
        raise typer.Exit(code=1)

    try:
        # Acquire lock to prevent duplicate instances
        data_dir = ensure_data_dir(profile_name)

        from gsift.core.lock import acquire_lock

        with acquire_lock(data_dir, "embed") as lock:
            if not lock.acquired:
                if cron_mode:
                    typer.echo("embed: skipped (locked)")
                elif json_output:
                    typer.echo(json.dumps({"status": "skipped", "reason": "locked"}))
                else:
                    typer.echo(lock.message)
                raise typer.Exit(code=0)

            # Set up services
            db_path = data_dir / "metadata.db"
            metadata_store = SQLiteMetadataStore(db_path)

            embedder = EmbeddingService(profile_config.embedding)
            vector_store = ChromaVectorStore(
                data_dir, model_slug=profile_config.embedding.model
            )
            from gsift.storage.vectors import ModelMismatchError
            try:
                vector_store.initialize()
            except ModelMismatchError as e:
                error = GsiftError(code="MODEL_MISMATCH", message=str(e))
                typer.echo(format_error(error, json_output), err=True)
                raise typer.Exit(code=1)

            # Validate dimensions before processing
            vector_store.validate_dimensions(embedder.dimensions)

            from gsift.search.permission_filter import (
                build_permission_metadata,
                compute_perm_hash,
            )

            # ------------------------------------------------------------------
            # --migrate-permissions: backfill permission metadata on embedded docs
            # without re-running the embedding model.
            # ------------------------------------------------------------------
            if migrate_permissions:
                embedded_files = metadata_store.get_embedded_files()
                mig_stats = {"updated": 0, "skipped": 0, "failed": 0}

                for mfile in embedded_files:
                    if verbose:
                        logger.info(f"Migrating permissions: {mfile.name}")
                    try:
                        perm_list = [
                            {
                                "type": p.type,
                                "email_address": p.email_address,
                                "domain": p.domain,
                                "role": p.role,
                            }
                            for p in mfile.permissions
                        ]
                        perm_meta = build_permission_metadata(perm_list)
                        new_perm_hash = compute_perm_hash(perm_list)

                        # update_metadata merges into existing ChromaDB doc (no
                        # re-embedding); no-op when doc is absent from the store.
                        vector_store.update_metadata(mfile.file_id, perm_meta)

                        metadata_store.update_embedding_status(
                            mfile.file_id,
                            perm_hash=new_perm_hash,
                        )
                        mig_stats["updated"] += 1
                    except Exception as exc:
                        mig_stats["failed"] += 1
                        if verbose:
                            logger.warning(
                                f"Permission migration failed for {mfile.name}: {exc}"
                            )

                if json_output:
                    typer.echo(json.dumps({
                        "status": "success" if mig_stats["failed"] == 0 else "partial",
                        "migrated": mig_stats["updated"],
                        "failed": mig_stats["failed"],
                    }, indent=2))
                elif cron_mode:
                    typer.echo(
                        f"embed --migrate-permissions: "
                        f"{mig_stats['updated']} migrated, "
                        f"{mig_stats['failed']} errors"
                    )
                elif verbose:
                    typer.echo(
                        f"Permission migration complete: "
                        f"{mig_stats['updated']} updated, "
                        f"{mig_stats['failed']} failed"
                    )
                raise typer.Exit(code=0 if mig_stats["failed"] == 0 else 1)

            # ------------------------------------------------------------------
            # Normal embed path
            # ------------------------------------------------------------------

            # Get files to embed
            file_ids = [file_id] if file_id else None
            files = metadata_store.get_files_for_embedding(
                retry_failed=retry_failed,
                force_all=force,
                file_ids=file_ids,
            )

            if not files:
                if json_output:
                    typer.echo(json.dumps({"status": "complete", "embedded": 0}))
                elif cron_mode:
                    typer.echo("embed: 0 embedded, 0 errors")
                elif verbose:
                    typer.echo("No files to embed")
                raise typer.Exit(code=0)

            # Embed each file
            stats = {"embedded": 0, "skipped": 0, "failed": 0}

            for file in files:
                if verbose:
                    logger.info(f"Embedding: {file.name}")

                # Build permission metadata from eagerly loaded permissions.
                perm_list = [
                    {
                        "type": p.type,
                        "email_address": p.email_address,
                        "domain": p.domain,
                        "role": p.role,
                    }
                    for p in file.permissions
                ]
                perm_meta = build_permission_metadata(perm_list)
                new_perm_hash = compute_perm_hash(perm_list)

                # Get existing hashes from processing status for change detection.
                existing_hash = None
                existing_perm_hash = None
                if not force and file.processing_status:
                    existing_hash = file.processing_status.embedding_hash
                    existing_perm_hash = file.processing_status.perm_hash

                # Permission change → force re-embed even if content is unchanged.
                if new_perm_hash != existing_perm_hash:
                    existing_hash = None

                embed_result = embedder.embed_one(
                    file_id=file.file_id,
                    path=file.path or "",
                    name=file.name,
                    summary=file.summary,
                    existing_hash=existing_hash,
                )

                if embed_result.success:
                    vector_store.add(
                        file_id=file.file_id,
                        embedding=embed_result.embedding,
                        metadata={
                            "path": file.path or "",
                            "name": file.name,
                            **perm_meta,
                        },
                    )
                    metadata_store.update_embedding_status(
                        file.file_id,
                        embedding_status="completed",
                        embedding_hash=embed_result.content_hash,
                        perm_hash=new_perm_hash,
                    )
                    stats["embedded"] += 1
                    if verbose:
                        logger.info(f"Embedded: {file.name}")
                elif embed_result.error and "unchanged" in embed_result.error.lower():
                    # Content unchanged but permissions may have changed — update
                    # metadata in ChromaDB and store the new perm_hash.
                    if new_perm_hash != existing_perm_hash:
                        vector_store.update_metadata(file.file_id, perm_meta)
                        metadata_store.update_embedding_status(
                            file.file_id,
                            perm_hash=new_perm_hash,
                        )
                    stats["skipped"] += 1
                    if verbose:
                        logger.info(f"Skipped (unchanged): {file.name}")
                else:
                    metadata_store.update_embedding_status(
                        file.file_id,
                        embedding_status="failed",
                        embedding_error=embed_result.error,
                    )
                    stats["failed"] += 1
                    if verbose:
                        logger.warning(f"Embedding failed: {embed_result.error}")

            # Output results
            if json_output:
                typer.echo(json.dumps({
                    "status": "success" if stats["failed"] == 0 else "partial",
                    "embedded": stats["embedded"],
                    "skipped": stats["skipped"],
                    "failed": stats["failed"],
                }, indent=2))
            elif cron_mode:
                typer.echo(f"embed: {stats['embedded']} embedded, {stats['failed']} errors")
            elif verbose:
                typer.echo(
                    f"Embed complete: {stats['embedded']} embedded, "
                    f"{stats['skipped']} skipped, "
                    f"{stats['failed']} failed"
                )
            elif stats["failed"] > 0:
                typer.echo(
                    f"Embedding completed with {stats['failed']} error(s)", err=True
                )

            raise typer.Exit(code=0 if stats["failed"] == 0 else 1)

    except typer.Exit:
        raise  # Re-raise Exit exceptions (including success)

    except ValueError as e:
        # Catch dimension mismatch errors
        error = GsiftError(code="DIMENSION_ERROR", message=str(e))
        typer.echo(format_error(error, json_output), err=True)
        raise typer.Exit(code=1)

    except Exception as e:
        error = GsiftError(code="EMBED_ERROR", message=f"Embedding failed: {e}")
        typer.echo(format_error(error, json_output), err=True)
        raise typer.Exit(code=1)


@app.command("migrate-embeddings")
def migrate_embeddings(
    ctx: typer.Context,
    to_model: str = typer.Option(
        ..., "--to-model", help="Target embedding model slug (e.g. sentence-transformers/all-mpnet-base-v2)"
    ),
    dry_run: bool = typer.Option(
        False, "--dry-run", help="Preview migration without making changes"
    ),
) -> None:
    """Migrate embeddings to a different embedding model.

    Creates a new ChromaDB collection with embeddings generated by the target
    model, atomically swaps it as the active collection, and archives the old
    one.  The old collection is never deleted — use 'gsift reset --vectors'
    to clean archived collections when you no longer need them.

    The system is never left without an active collection: if the process is
    interrupted, the next run will auto-recover.

    Examples:
        gsift migrate-embeddings --to-model sentence-transformers/all-mpnet-base-v2
        gsift migrate-embeddings --to-model sentence-transformers/all-mpnet-base-v2 --dry-run
    """
    import logging

    from gsift.core.config import ensure_data_dir
    from gsift.embedding import EmbeddingService
    from gsift.core.config import EmbeddingConfig
    from gsift.storage.metadata import SQLiteMetadataStore
    from gsift.storage.vectors import migrate_collection

    cli_ctx = get_ctx(ctx)
    config = cli_ctx.get("config")
    profile_name = cli_ctx.get("profile", "default")
    verbose = cli_ctx.get("verbose", False)
    json_output = cli_ctx.get("json_output", False)

    if verbose:
        logging.basicConfig(
            level=logging.INFO,
            format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        )

    profile_config = config.profiles.get(profile_name)
    if not profile_config:
        error = GsiftError(
            code="CONFIG_ERROR",
            message=f"Profile '{profile_name}' not found",
        )
        typer.echo(format_error(error, json_output), err=True)
        raise typer.Exit(code=1)

    try:
        data_dir = ensure_data_dir(profile_name)
        db_path = data_dir / "metadata.db"

        if not db_path.exists():
            error = GsiftError(
                code="NO_INDEX",
                message="No index found. Run 'gsift embed' first to build the initial index.",
            )
            typer.echo(format_error(error, json_output), err=True)
            raise typer.Exit(code=1)

        metadata_store = SQLiteMetadataStore(db_path)

        # Build a new embedding config for the target model
        target_config = EmbeddingConfig(
            model=to_model,
            batch_size=profile_config.embedding.batch_size,
            device=profile_config.embedding.device,
        )
        embedder = EmbeddingService(target_config)

        if not json_output and not dry_run:
            typer.echo(f"Migrating embeddings to model: {to_model}")
            typer.echo("This may take a while depending on corpus size...")

        embedded_count = [0]
        total_count = [0]

        def _progress(embedded: int, total: int) -> None:
            embedded_count[0] = embedded
            total_count[0] = total
            if not json_output and not dry_run:
                typer.echo(f"\r  Embedded {embedded}/{total}...", nl=False)

        result = migrate_collection(
            data_dir=data_dir,
            to_model_slug=to_model,
            embedder=embedder,
            metadata_store=metadata_store,
            dry_run=dry_run,
            progress_callback=_progress,
        )

        if not json_output and not dry_run and total_count[0] > 0:
            typer.echo()  # newline after progress

        if json_output:
            typer.echo(json.dumps(result, indent=2))
        elif result["status"] == "dry_run":
            typer.echo(
                f"[DRY RUN] Would migrate {result['files_to_migrate']} files "
                f"from '{result.get('from_model', 'unknown')}' to '{result['to_model']}'"
            )
        elif result["status"] == "noop":
            typer.echo(result["message"])
        elif result["status"] == "recovered":
            typer.echo(result["message"])
        elif result["status"] == "success":
            typer.echo(
                f"Migration complete: {result['embedded']} embedded, "
                f"{result['failed']} failed"
            )
            typer.echo(f"  Old collection archived as: {result['archived_collection']}")
            typer.echo(f"  Active collection now uses: {result['to_model']}")
            if result["failed"] > 0:
                typer.echo(
                    f"  Warning: {result['failed']} files failed to embed. "
                    "Run 'gsift embed --retry-failed' after migration.",
                    err=True,
                )

        raise typer.Exit(code=0 if result.get("failed", 0) == 0 else 1)

    except typer.Exit:
        raise

    except RuntimeError as e:
        error = GsiftError(code="MIGRATION_ERROR", message=str(e))
        typer.echo(format_error(error, json_output), err=True)
        raise typer.Exit(code=1)

    except Exception as e:
        error = GsiftError(
            code="MIGRATION_ERROR", message=f"Migration failed: {e}"
        )
        typer.echo(format_error(error, json_output), err=True)
        raise typer.Exit(code=1)


@app.command()
def status(ctx: typer.Context) -> None:
    """Show index status and statistics.

    Displays counts of files at each processing stage and timestamps
    for the most recent crawl and processing activities.

    Examples:
        gsift status
        gsift --json status
        gsift status --profile work
    """
    from gsift.core.config import ensure_data_dir
    from gsift.storage.metadata import SQLiteMetadataStore
    from gsift.storage.vectors import ChromaVectorStore

    cli_ctx = get_ctx(ctx)
    profile_name = cli_ctx.get("profile", "default")
    json_output = cli_ctx.get("json_output", False)

    try:
        # Set up storage
        data_dir = ensure_data_dir(profile_name)
        db_path = data_dir / "metadata.db"

        # Check if database exists
        if not db_path.exists():
            if json_output:
                typer.echo(json.dumps({
                    "status": "empty",
                    "message": "No index found. Run 'gsift index' first.",
                    "profile": profile_name,
                }))
            else:
                typer.echo("No index found. Run 'gsift index' first.")
            raise typer.Exit(code=0)

        metadata_store = SQLiteMetadataStore(db_path)
        stats = metadata_store.get_status_stats()

        # Get vector count
        vector_count = 0
        try:
            vector_store = ChromaVectorStore(data_dir)
            vector_store.initialize()
            vector_count = vector_store.collection.count()
        except Exception:
            pass  # Vector store may not exist yet

        # Get sync state
        sync_state = metadata_store.get_sync_state()
        has_sync_token = sync_state is not None and sync_state.get("change_token") is not None
        last_sync = sync_state.get("last_sync_time") if sync_state else None
        last_full_sync = sync_state.get("last_full_sync_time") if sync_state else None

        if json_output:
            output = {
                "status": "success",
                "profile": profile_name,
                **stats,
                "vectors_stored": vector_count,
                "sync": {
                    "incremental_enabled": has_sync_token,
                    "last_sync": last_sync.isoformat() if last_sync else None,
                    "last_full_sync": last_full_sync.isoformat() if last_full_sync else None,
                },
            }
            typer.echo(json.dumps(output, indent=2))
        else:
            typer.echo(f"Index Status (profile: {profile_name})\n")

            # Main counts
            typer.echo(f"  Files indexed:    {stats['files_indexed']}")
            typer.echo(f"  Unsupported:      {stats['files_unsupported']}  (folders, shortcuts, etc.)")
            typer.echo(f"  Pending:          {stats['files_pending']}")
            typer.echo(f"  Extracted:        {stats['files_extracted']}")
            typer.echo(f"  Summarized:       {stats['files_summarized']}")
            typer.echo(f"  Embedded:         {stats['files_embedded']}")
            typer.echo(f"  Vectors stored:   {vector_count}")

            # Show failures if any
            if stats['files_failed'] > 0:
                typer.echo()
                typer.echo("Failures:")
                if stats['extraction_failed'] > 0:
                    typer.echo(f"  Extraction failed: {stats['extraction_failed']}")
                if stats['summary_failed'] > 0:
                    typer.echo(f"  Summary failed:    {stats['summary_failed']}")
                if stats['embedding_failed'] > 0:
                    typer.echo(f"  Embedding failed:  {stats['embedding_failed']}")

            # Suggest commands if work to do
            needs_action = []
            if stats['files_pending'] > 0:
                needs_action.append(f"gsift process  # process {stats['files_pending']} pending files")
            if stats['files_summarized'] > stats['files_embedded']:
                unembedded = stats['files_summarized'] - stats['files_embedded']
                needs_action.append(f"gsift embed    # embed {unembedded} summarized files")
            if stats['files_failed'] > 0:
                needs_action.append(f"gsift process --retry-failed  # retry {stats['files_failed']} failed")

            if needs_action:
                typer.echo()
                typer.echo("Next steps:")
                for cmd in needs_action:
                    typer.echo(f"  {cmd}")

            typer.echo()
            if stats['last_crawl_time']:
                typer.echo(f"  Last crawl:   {stats['last_crawl_time']}")
            if stats['last_process_time']:
                typer.echo(f"  Last process: {stats['last_process_time']}")
            typer.echo()
            typer.echo("Sync Status:")
            if has_sync_token:
                typer.echo("  Incremental sync: enabled")
                if last_sync:
                    typer.echo(f"  Last sync: {last_sync.isoformat()}")
                if last_full_sync:
                    typer.echo(f"  Last full index: {last_full_sync.isoformat()}")
            else:
                typer.echo("  Incremental sync: not available (run 'gsift index' first)")

        raise typer.Exit(code=0)

    except typer.Exit:
        raise
    except Exception as e:
        error = GsiftError(code="STATUS_ERROR", message=f"Failed to get status: {e}")
        typer.echo(format_error(error, json_output), err=True)
        raise typer.Exit(code=1)


@app.command(name="backfill-permissions")
def backfill_permissions(
    ctx: typer.Context,
    file_id: Optional[str] = typer.Option(None, "--file-id", help="Specific file ID to fetch permissions for"),
    dry_run: bool = typer.Option(False, "--dry-run", help="Show what would be done without making changes"),
) -> None:
    """Backfill permissions for indexed files that are missing them.

    Fetches permissions via Drive API for files (especially Shared Drive files)
    that were indexed without permission data.

    Examples:
        gsift backfill-permissions --file-id 1JqvSuGLdLgSHbgA9KnRdvdau87XY_nZh
        gsift backfill-permissions
        gsift backfill-permissions --dry-run
    """
    import logging
    from googleapiclient.errors import HttpError
    from rich.progress import Progress, SpinnerColumn, TextColumn, BarColumn, TaskProgressColumn

    from gsift.auth.oauth import OAuthManager
    from gsift.core.config import ensure_data_dir
    from gsift.core.drive import DriveService
    from gsift.storage.metadata import SQLiteMetadataStore

    cli_ctx = get_ctx(ctx)
    config = cli_ctx.get("config")
    profile_name = cli_ctx.get("profile", "default")
    json_output = cli_ctx.get("json_output", False)
    verbose = cli_ctx.get("verbose", False)

    if verbose:
        logging.basicConfig(level=logging.INFO)

    try:
        profile_config = config.profiles.get(profile_name)
        if not profile_config:
            error = GsiftError(code="PROFILE_NOT_FOUND", message=f"Profile '{profile_name}' not found")
            typer.echo(format_error(error, json_output), err=True)
            raise typer.Exit(code=1)

        # Set up storage
        data_dir = ensure_data_dir(profile_name)
        db_path = data_dir / "metadata.db"

        if not db_path.exists():
            error = GsiftError(code="NO_INDEX", message="No index found. Run 'gsift index' first.")
            typer.echo(format_error(error, json_output), err=True)
            raise typer.Exit(code=1)

        metadata_store = SQLiteMetadataStore(db_path)

        # Get files without permissions (Shared Drive files)
        from sqlalchemy import text
        with metadata_store.engine.connect() as conn:
            if file_id:
                # Specific file
                result = conn.execute(
                    text("SELECT file_id, name, drive_id FROM files WHERE file_id = :fid"),
                    {"fid": file_id}
                )
            else:
                # All Shared Drive files without permissions
                result = conn.execute(text("""
                    SELECT f.file_id, f.name, f.drive_id
                    FROM files f
                    LEFT JOIN permissions p ON f.file_id = p.file_id
                    WHERE f.drive_id IS NOT NULL
                    GROUP BY f.file_id
                    HAVING COUNT(p.id) = 0
                """))
            files_without_perms = list(result.fetchall())

        total_files = len(files_without_perms)

        if total_files == 0:
            if json_output:
                typer.echo(json.dumps({"status": "success", "message": "All files have permissions", "updated": 0}))
            else:
                typer.echo("All files already have permissions.")
            raise typer.Exit(code=0)

        if dry_run:
            if json_output:
                typer.echo(json.dumps({"status": "dry_run", "files_to_update": total_files}))
            else:
                typer.echo(f"Would fetch permissions for {total_files} files.")
            raise typer.Exit(code=0)

        # Set up Drive service with OAuth (need drive scope, not just identity)
        oauth_manager = OAuthManager(
            profile=profile_name,
            client_secrets_path=Path(profile_config.oauth_client_secret).expanduser(),
        )
        credentials = oauth_manager.get_drive_credentials()
        if not credentials:
            if not json_output:
                typer.echo("Drive access required - opening browser...")
            try:
                credentials = oauth_manager.login_for_drive()
            except Exception as e:
                error = GsiftError(code="AUTH_ERROR", message=f"OAuth login failed: {e}")
                typer.echo(format_error(error, json_output), err=True)
                raise typer.Exit(code=1)

        drive_service = DriveService(oauth_credentials=credentials)

        updated = 0
        errors = 0

        with Progress(
            SpinnerColumn(),
            TextColumn("[progress.description]{task.description}"),
            BarColumn(),
            TaskProgressColumn(),
            disable=json_output,
        ) as progress:
            task = progress.add_task("Fetching permissions...", total=total_files)

            for file_id, name, drive_id in files_without_perms:
                try:
                    # Fetch permissions
                    response = (
                        drive_service.service.permissions()
                        .list(
                            fileId=file_id,
                            supportsAllDrives=True,
                            fields="permissions(id,type,role,emailAddress,domain,displayName,"
                                   "expirationTime,deleted,permissionDetails)",
                        )
                        .execute()
                    )
                    permissions = response.get("permissions", [])

                    if permissions:
                        # Store permissions
                        metadata_store.upsert_file_with_permissions(
                            file_id=file_id,
                            metadata={},  # Don't update metadata, just permissions
                            permissions=permissions,
                        )
                        updated += 1

                except HttpError as e:
                    errors += 1
                    if verbose:
                        typer.echo(f"Error fetching permissions for {name}: {e}", err=True)

                progress.update(task, advance=1)

        if json_output:
            typer.echo(json.dumps({
                "status": "success",
                "total_files": total_files,
                "updated": updated,
                "errors": errors,
            }))
        else:
            typer.echo(f"Backfill complete: {updated} files updated, {errors} errors")

        raise typer.Exit(code=0)

    except typer.Exit:
        raise
    except Exception as e:
        error = GsiftError(code="BACKFILL_ERROR", message=f"Failed to backfill permissions: {e}")
        typer.echo(format_error(error, json_output), err=True)
        raise typer.Exit(code=1)


@app.command()
def info(
    ctx: typer.Context,
    file_id: str = typer.Argument(..., help="Google Drive file ID to look up"),
) -> None:
    """Show all information about a specific file.

    Dumps complete metadata, processing status, permissions, summary,
    and embedding information for a file in the index.

    Examples:
        gsift info 1JqvSuGLdLgSHbgA9KnRdvdau87XY_nZh
        gsift --json info 1JqvSuGLdLgSHbgA9KnRdvdau87XY_nZh
    """
    from gsift.core.config import ensure_data_dir
    from gsift.storage.metadata import SQLiteMetadataStore
    from gsift.storage.models import ProcessingStatus
    from sqlalchemy.orm import Session

    cli_ctx = get_ctx(ctx)
    profile_name = cli_ctx.get("profile", "default")
    json_output = cli_ctx.get("json_output", False)

    try:
        # Set up storage
        data_dir = ensure_data_dir(profile_name)
        db_path = data_dir / "metadata.db"

        if not db_path.exists():
            error = GsiftError(code="NO_INDEX", message="No index found. Run 'gsift index' first.")
            typer.echo(format_error(error, json_output), err=True)
            raise typer.Exit(code=1)

        metadata_store = SQLiteMetadataStore(db_path)

        # Get file with permissions
        file_data = metadata_store.get_file_with_permissions(file_id)
        if not file_data:
            error = GsiftError(code="FILE_NOT_FOUND", message=f"File not found in index: {file_id}")
            typer.echo(format_error(error, json_output), err=True)
            raise typer.Exit(code=1)

        # Get processing status
        with Session(metadata_store.engine) as session:
            status = session.get(ProcessingStatus, file_id)
            processing_data = None
            if status:
                processing_data = {
                    "extraction_status": status.extraction_status,
                    "extraction_error": status.extraction_error,
                    "summary_status": status.summary_status,
                    "summary_error": status.summary_error,
                    "embedding_status": status.embedding_status,
                    "embedding_error": status.embedding_error,
                    "embedding_hash": status.embedding_hash,
                    "attempts": status.attempts,
                    "last_attempt": status.last_attempt.isoformat() if status.last_attempt else None,
                }

        # Get embedding info from ChromaDB
        embedding_info = None
        chroma_path = data_dir / "chroma"
        if chroma_path.exists():
            try:
                import chromadb
                client = chromadb.PersistentClient(path=str(chroma_path))
                collection = client.get_collection("gsift_documents")
                result = collection.get(
                    ids=[file_id],
                    include=["embeddings", "metadatas"]
                )
                if result["ids"]:
                    emb = result["embeddings"]
                    embedding_info = {
                        "has_embedding": True,
                        "dimensions": len(emb[0]) if emb is not None and len(emb) > 0 else 0,
                        "chroma_metadata": result["metadatas"][0] if result["metadatas"] else None,
                    }
                else:
                    embedding_info = {"has_embedding": False}
            except Exception as e:
                embedding_info = {"has_embedding": False, "error": str(e)}

        # Build complete info
        info_data = {
            "file": file_data,
            "processing": processing_data,
            "embedding": embedding_info,
        }

        # Convert datetimes for JSON
        def serialize(obj):
            if hasattr(obj, "isoformat"):
                return obj.isoformat()
            return obj

        if json_output:
            typer.echo(json.dumps(info_data, default=serialize, indent=2))
        else:
            # Human-readable output
            typer.echo(f"File Info (profile: {profile_name})")
            typer.echo()
            typer.echo("=== METADATA ===")
            typer.echo(f"  ID:           {file_data['file_id']}")
            typer.echo(f"  Name:         {file_data['name']}")
            typer.echo(f"  Path:         {file_data['path']}")
            typer.echo(f"  MIME Type:    {file_data['mime_type']}")
            typer.echo(f"  Size:         {file_data['size_bytes']:,} bytes")
            typer.echo(f"  Created:      {file_data['created_time']}")
            typer.echo(f"  Modified:     {file_data['modified_time']}")
            typer.echo(f"  MD5:          {file_data['md5_checksum']}")
            typer.echo(f"  Drive Link:   {file_data['web_view_link']}")
            typer.echo(f"  Indexed At:   {file_data['indexed_at']}")

            typer.echo()
            typer.echo("=== PROCESSING STATUS ===")
            if processing_data:
                typer.echo(f"  Extraction:   {processing_data['extraction_status'] or 'pending'}")
                if processing_data['extraction_error']:
                    typer.echo(f"    Error:      {processing_data['extraction_error']}")
                typer.echo(f"  Summary:      {processing_data['summary_status'] or 'pending'}")
                if processing_data['summary_error']:
                    typer.echo(f"    Error:      {processing_data['summary_error']}")
                typer.echo(f"  Embedding:    {processing_data['embedding_status'] or 'pending'}")
                if processing_data['embedding_error']:
                    typer.echo(f"    Error:      {processing_data['embedding_error']}")
                typer.echo(f"  Attempts:     {processing_data['attempts']}")
                typer.echo(f"  Last Attempt: {processing_data['last_attempt']}")
            else:
                typer.echo("  No processing status (not yet processed)")

            typer.echo()
            typer.echo("=== SUMMARY ===")
            if file_data.get('summary'):
                typer.echo(file_data['summary'])
            else:
                typer.echo("  (no summary)")

            typer.echo()
            typer.echo("=== PERMISSIONS ===")
            perms = file_data.get('permissions', [])
            if perms:
                for p in perms:
                    role = p['role']
                    ptype = p['type']
                    if ptype == 'user':
                        typer.echo(f"  {role}: {p['email_address']} (user)")
                    elif ptype == 'group':
                        typer.echo(f"  {role}: {p['email_address']} (group)")
                    elif ptype == 'domain':
                        typer.echo(f"  {role}: {p['domain']} (domain)")
                    elif ptype == 'anyone':
                        typer.echo(f"  {role}: anyone")
                    else:
                        typer.echo(f"  {role}: {ptype}")
            else:
                typer.echo("  (no permissions recorded)")

            typer.echo()
            typer.echo("=== EMBEDDING ===")
            if embedding_info and embedding_info.get("has_embedding"):
                typer.echo(f"  Stored:       Yes")
                typer.echo(f"  Dimensions:   {embedding_info['dimensions']}")
            else:
                typer.echo("  Stored:       No")
                if embedding_info and embedding_info.get("error"):
                    typer.echo(f"  Error:        {embedding_info['error']}")

        raise typer.Exit(code=0)

    except typer.Exit:
        raise
    except Exception as e:
        error = GsiftError(code="INFO_ERROR", message=f"Failed to get file info: {e}")
        typer.echo(format_error(error, json_output), err=True)
        raise typer.Exit(code=1)


@app.command()
def doctor(ctx: typer.Context) -> None:
    """Check system health and configuration.

    Validates that gsift is properly configured and can connect
    to required services. Useful for troubleshooting issues.

    Checks performed:
    - Config file validity
    - Profile existence
    - Index authentication (service account OR OAuth Drive)
    - Search authentication (OAuth identity)
    - Database integrity
    - Vector store status

    Examples:
        gsift doctor
        gsift --json doctor
        gsift doctor --profile work
    """
    from gsift.core.config import get_config_file, ensure_data_dir

    cli_ctx = get_ctx(ctx)
    config = cli_ctx.get("config")
    profile_name = cli_ctx.get("profile", "default")
    json_output = cli_ctx.get("json_output", False)

    checks: list[HealthCheck] = []

    # Check 1: Config file
    config_path = get_config_file()
    if not config_path.exists():
        checks.append(HealthCheck(
            name="config_file",
            status="warn",
            message="Config file not found (using defaults)",
            details={"path": str(config_path)},
        ))
    else:
        try:
            from gsift.core import load_config
            load_config()
            checks.append(HealthCheck(
                name="config_file",
                status="pass",
                message="Config file valid",
                details={"path": str(config_path)},
            ))
        except Exception as e:
            checks.append(HealthCheck(
                name="config_file",
                status="fail",
                message=f"Config file invalid: {e}",
                details={"path": str(config_path), "error": str(e)},
            ))

    # Check 2: Profile exists
    profile_config = config.profiles.get(profile_name)
    if not profile_config:
        checks.append(HealthCheck(
            name="profile",
            status="fail",
            message=f"Profile '{profile_name}' not found",
            details={"available_profiles": list(config.profiles.keys())},
        ))
    else:
        checks.append(HealthCheck(
            name="profile",
            status="pass",
            message=f"Profile '{profile_name}' found",
        ))

    # Check 3: Index authentication (service account OR OAuth Drive)
    if profile_config:
        from gsift.auth import OAuthManager
        from gsift.core.drive import DriveService

        client_secrets_path = None
        if profile_config.oauth_client_secret:
            client_secrets_path = Path(profile_config.oauth_client_secret)

        oauth = OAuthManager(profile_name, client_secrets_path)
        index_email = None
        index_method = None

        # Try service account first if configured
        if profile_config.service_account:
            sa_path = Path(profile_config.service_account)
            if sa_path.exists():
                try:
                    from gsift.core.drive import create_drive_service
                    drive = create_drive_service(profile_config.service_account)
                    about = drive.service.about().get(fields="user").execute()
                    index_email = about["user"]["emailAddress"]
                    index_method = "service_account"
                except Exception:
                    pass  # Fall through to OAuth

        # Try OAuth Drive credentials if no service account
        if not index_email:
            drive_creds = oauth.get_drive_credentials()
            if drive_creds:
                try:
                    drive = DriveService(oauth_credentials=drive_creds)
                    about = drive.service.about().get(fields="user").execute()
                    index_email = about["user"]["emailAddress"]
                    index_method = "oauth"
                except Exception:
                    pass  # Token might be invalid

        if index_email:
            checks.append(HealthCheck(
                name="index_auth",
                status="pass",
                message=f"Index authenticated as {index_email}",
                details={"email": index_email, "method": index_method},
            ))
        else:
            checks.append(HealthCheck(
                name="index_auth",
                status="warn",
                message="Not authenticated (run 'gsift auth login-index')",
                details={"hint": "Index auth required for crawling Drive"},
            ))

    # Check 4: Search authentication (OAuth identity)
    if profile_config:
        if oauth.is_authenticated:
            identity = oauth.get_user_identity()
            email = identity.get("email") if identity else "unknown"
            checks.append(HealthCheck(
                name="search_auth",
                status="pass",
                message=f"Search authenticated as {email}",
                details={"email": email},
            ))
        else:
            checks.append(HealthCheck(
                name="search_auth",
                status="warn",
                message="Not authenticated (run 'gsift auth login')",
                details={"hint": "Search auth required for permission filtering"},
            ))

    # Check 6: Database
    try:
        data_dir = ensure_data_dir(profile_name)
        db_path = data_dir / "metadata.db"
        if not db_path.exists():
            checks.append(HealthCheck(
                name="database",
                status="warn",
                message="Database not found (run 'gsift index')",
                details={"path": str(db_path)},
            ))
        else:
            from gsift.storage.metadata import SQLiteMetadataStore
            store = SQLiteMetadataStore(db_path)
            stats = store.get_status_stats()
            checks.append(HealthCheck(
                name="database",
                status="pass",
                message=f"Database OK ({stats['files_indexed']} files)",
                details={"path": str(db_path), "files": stats['files_indexed']},
            ))
    except Exception as e:
        checks.append(HealthCheck(
            name="database",
            status="fail",
            message=f"Database error: {e}",
            details={"error": str(e)},
        ))

    # Check 7: Vector store
    try:
        data_dir = ensure_data_dir(profile_name)
        chroma_path = data_dir / "chroma"
        if not chroma_path.exists():
            checks.append(HealthCheck(
                name="vector_store",
                status="warn",
                message="Vector store not found (run 'gsift embed')",
                details={"path": str(chroma_path)},
            ))
        else:
            from gsift.storage.vectors import ChromaVectorStore
            vs = ChromaVectorStore(data_dir)
            vs.initialize()
            count = vs.collection.count()
            checks.append(HealthCheck(
                name="vector_store",
                status="pass",
                message=f"Vector store OK ({count} vectors)",
                details={"path": str(chroma_path), "vectors": count},
            ))
    except Exception as e:
        checks.append(HealthCheck(
            name="vector_store",
            status="fail",
            message=f"Vector store error: {e}",
            details={"error": str(e)},
        ))

    # Check 8: Sync state
    try:
        data_dir = ensure_data_dir(profile_name)
        db_path = data_dir / "metadata.db"
        if db_path.exists():
            from gsift.storage.metadata import SQLiteMetadataStore
            metadata_store = SQLiteMetadataStore(db_path)
            sync_state = metadata_store.get_sync_state()
            if sync_state and sync_state.get("change_token"):
                last_sync = sync_state.get("last_sync_time")
                sync_msg = "Incremental sync enabled"
                if last_sync:
                    sync_msg += f" (last: {last_sync.isoformat()[:10]})"
                checks.append(HealthCheck(
                    name="sync_state",
                    status="pass",
                    message=sync_msg,
                ))
            else:
                checks.append(HealthCheck(
                    name="sync_state",
                    status="warn",
                    message="No sync token (run 'gsift index' for incremental sync)",
                ))
        else:
            checks.append(HealthCheck(
                name="sync_state",
                status="warn",
                message="Cannot check sync state (no database)",
            ))
    except Exception as e:
        checks.append(HealthCheck(
            name="sync_state",
            status="warn",
            message=f"Sync state check failed: {e}",
        ))

    # Check 9: ffmpeg (required for Whisper and MoviePy)
    try:
        import subprocess
        result = subprocess.run(
            ["ffmpeg", "-version"],
            capture_output=True,
            text=True,
            timeout=5,
        )
        if result.returncode == 0:
            # Extract version from first line
            version_line = result.stdout.split('\n')[0] if result.stdout else "unknown"
            checks.append(HealthCheck(
                name="ffmpeg",
                status="pass",
                message="ffmpeg available",
                details={"version": version_line},
            ))
        else:
            checks.append(HealthCheck(
                name="ffmpeg",
                status="warn",
                message="ffmpeg not working properly",
                details={"hint": "Required for video transcription"},
            ))
    except FileNotFoundError:
        checks.append(HealthCheck(
            name="ffmpeg",
            status="warn",
            message="ffmpeg not installed",
            details={"hint": "Install ffmpeg for video transcription (apt install ffmpeg or brew install ffmpeg)"},
        ))
    except Exception as e:
        checks.append(HealthCheck(
            name="ffmpeg",
            status="warn",
            message=f"ffmpeg check failed: {e}",
        ))

    # Calculate summary
    pass_count = sum(1 for c in checks if c.status == "pass")
    warn_count = sum(1 for c in checks if c.status == "warn")
    fail_count = sum(1 for c in checks if c.status == "fail")
    overall = "healthy" if fail_count == 0 else "unhealthy"

    # Output
    if json_output:
        output = {
            "status": overall,
            "profile": profile_name,
            "summary": {
                "pass": pass_count,
                "warn": warn_count,
                "fail": fail_count,
            },
            "checks": [c.to_dict() for c in checks],
        }
        typer.echo(json.dumps(output, indent=2))
    else:
        typer.echo(f"Health Check (profile: {profile_name})\n")
        for check in checks:
            icon = {"pass": "[OK]", "warn": "[!]", "fail": "[X]"}[check.status]
            typer.echo(f"  {icon} {check.name}: {check.message}")
        typer.echo()
        typer.echo(f"Summary: {pass_count} passed, {warn_count} warnings, {fail_count} failed")

    # Exit code: 0 if healthy, 1 if any failures
    raise typer.Exit(code=0 if fail_count == 0 else 1)


# MIME type shortcuts for list command
_LIST_MIME_TYPE_SHORTCUTS = {
    "doc": "application/vnd.google-apps.document",
    "sheet": "application/vnd.google-apps.spreadsheet",
    "slide": "application/vnd.google-apps.presentation",
    "pdf": "application/pdf",
    "docx": "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
}


@app.command(name="list")
def list_files(
    ctx: typer.Context,
    folder: Optional[str] = typer.Option(
        None, "--folder", "-f", help="List files under folder path"
    ),
    type_filter: Optional[str] = typer.Option(
        None, "--type", "-t", help="Filter by type (doc, sheet, pdf, etc.)"
    ),
    limit: int = typer.Option(
        100, "--limit", "-n", help="Maximum files to return"
    ),
    offset: int = typer.Option(
        0, "--offset", help="Skip first N files (for pagination)"
    ),
    include_summary: bool = typer.Option(
        False, "--include-summary", "-s", help="Include summaries in output"
    ),
) -> None:
    """List indexed files with optional folder and type filters.

    Requires authentication via 'gsift auth login' first.
    Results are filtered to files you have permission to access.

    Examples:
        gsift list
        gsift list --folder "/Finance"
        gsift list --type pdf --limit 50
        gsift list -f "/Projects" -t doc
    """
    from pathlib import Path

    from gsift.auth import OAuthManager
    from gsift.core.config import ensure_data_dir
    from gsift.search.permission_filter import can_access_file, extract_user_domain
    from gsift.storage.metadata import SQLiteMetadataStore

    cli_ctx = get_ctx(ctx)
    config = cli_ctx.get("config")
    profile_name = cli_ctx.get("profile", "default")
    json_output = cli_ctx.get("json_output", False) or "--json" in sys.argv

    # Get profile config
    profile_config = config.profiles.get(profile_name)
    if not profile_config:
        error = GsiftError(
            code="CONFIG_ERROR",
            message=f"Profile '{profile_name}' not found",
        )
        typer.echo(format_error(error, json_output), err=True)
        raise typer.Exit(code=1)

    # Check authentication
    client_secrets_path = None
    if profile_config.oauth_client_secret:
        client_secrets_path = Path(profile_config.oauth_client_secret)

    oauth = OAuthManager(profile_name, client_secrets_path)

    if not oauth.is_authenticated:
        error = GsiftError(
            code="AUTH_REQUIRED",
            message="Authentication required for list",
            details={"hint": "Run 'gsift auth login' first"},
        )
        typer.echo(format_error(error, json_output), err=True)
        raise typer.Exit(code=1)

    user_email = oauth.get_user_email()
    if not user_email:
        error = GsiftError(
            code="AUTH_ERROR",
            message="Could not determine user email from credentials",
        )
        typer.echo(format_error(error, json_output), err=True)
        raise typer.Exit(code=1)

    user_domain = extract_user_domain(user_email)

    try:
        # Set up metadata store
        data_dir = ensure_data_dir(profile_name)
        db_path = data_dir / "metadata.db"
        metadata_store = SQLiteMetadataStore(db_path)

        # Expand type shortcut
        mime_type = None
        if type_filter:
            mime_type = _LIST_MIME_TYPE_SHORTCUTS.get(type_filter.lower(), type_filter)

        # Fetch files with buffer for permission filtering
        fetch_limit = (limit + offset) * 3
        files = metadata_store.list_files(
            folder=folder,
            mime_type=mime_type,
            limit=fetch_limit,
            offset=0,
        )

        # Filter by permissions
        accessible_files = []
        skipped = 0
        for f in files:
            permissions = f.get("permissions", [])
            if not can_access_file(user_email, user_domain, permissions):
                continue

            # Handle offset
            if skipped < offset:
                skipped += 1
                continue

            accessible_files.append(f)
            if len(accessible_files) >= limit:
                break

        # Output results
        if json_output:
            result_dicts = [
                {
                    "file_id": f["file_id"],
                    "name": f["name"],
                    "path": f["path"],
                    "mime_type": f["mime_type"],
                    "web_view_link": f.get("web_view_link"),
                    "created_time": f["created_time"].isoformat() if f.get("created_time") else None,
                    "modified_time": f["modified_time"].isoformat() if f.get("modified_time") else None,
                    "size_bytes": f.get("size_bytes"),
                    **({"summary": f.get("summary")} if include_summary and f.get("summary") else {}),
                }
                for f in accessible_files
            ]
            typer.echo(format_response(
                result_dicts,
                offset=offset,
                extra={"user": user_email, "folder": folder, "type": type_filter},
            ))
        else:
            if not accessible_files:
                typer.echo("No files found.")
            else:
                typer.echo(f"Found {len(accessible_files)} file(s):\n")
                for i, f in enumerate(accessible_files, 1):
                    typer.echo(f"{i}. {f['name']}")
                    typer.echo(f"   Path: {f['path']}")
                    if f.get("web_view_link"):
                        typer.echo(f"   Link: {f['web_view_link']}")
                    if include_summary and f.get("summary"):
                        summary = f["summary"][:200] + "..." if len(f["summary"]) > 200 else f["summary"]
                        typer.echo(f"   Summary: {summary}")
                    typer.echo()

        raise typer.Exit(code=0)

    except typer.Exit:
        raise
    except Exception as e:
        error = GsiftError(
            code="LIST_ERROR",
            message=str(e),
        )
        typer.echo(format_error(error, json_output), err=True)
        raise typer.Exit(code=1)


def _search_remote(
    remote_url: str,
    query: str,
    limit: int,
    offset: int,
    folder: Optional[str],
    include_summary: bool,
    type_filter: Optional[str],
    json_output: bool,
    verbose: bool,
) -> None:
    """Execute search against a remote gsift server."""
    import urllib.parse

    try:
        import httpx
    except ImportError:
        error = GsiftError(
            code="MISSING_DEPENDENCY",
            message="httpx not installed for remote search",
            details={"hint": "Install with: pip install httpx"},
        )
        typer.echo(format_error(error, json_output), err=True)
        raise typer.Exit(code=1)

    # Build query parameters
    params = {
        "q": query,
        "limit": limit,
        "offset": offset,
        "include_summary": include_summary,
    }
    if folder:
        params["folder"] = folder
    if type_filter:
        params["type"] = type_filter

    # Make request
    url = f"{remote_url.rstrip('/')}/search"

    try:
        if verbose:
            typer.echo(f"Querying remote server: {url}", err=True)

        with httpx.Client(timeout=30.0) as client:
            response = client.get(url, params=params)
            response.raise_for_status()
            data = response.json()

        results = data.get("results", [])

        if json_output:
            typer.echo(json.dumps(data, indent=2))
        else:
            if not results:
                typer.echo("No results found.")
            else:
                typer.echo(f"Found {len(results)} result(s):\n")
                for i, r in enumerate(results, 1):
                    typer.echo(f"{i}. {r['name']}")
                    typer.echo(f"   Path: {r['path']}")
                    typer.echo(f"   Score: {r['score']:.2f}")
                    if r.get("web_view_link"):
                        typer.echo(f"   Link: {r['web_view_link']}")
                    if r.get("summary"):
                        summary = r["summary"][:200] + "..." if len(r["summary"]) > 200 else r["summary"]
                        typer.echo(f"   Summary: {summary}")
                    typer.echo()

        raise typer.Exit(code=0)

    except httpx.ConnectError:
        error = GsiftError(
            code="CONNECTION_ERROR",
            message=f"Could not connect to remote server at {remote_url}",
            details={"hint": "Check that the server is running and accessible"},
        )
        typer.echo(format_error(error, json_output), err=True)
        raise typer.Exit(code=1)

    except httpx.HTTPStatusError as e:
        error = GsiftError(
            code="REMOTE_ERROR",
            message=f"Remote server error: {e.response.status_code}",
            details={"response": e.response.text[:500]},
        )
        typer.echo(format_error(error, json_output), err=True)
        raise typer.Exit(code=1)

    except Exception as e:
        error = GsiftError(
            code="REMOTE_ERROR",
            message=f"Remote search failed: {e}",
        )
        typer.echo(format_error(error, json_output), err=True)
        raise typer.Exit(code=1)


@app.command(context_settings={"allow_interspersed_args": True, "ignore_unknown_options": True})
def search(
    ctx: typer.Context,
    query: str = typer.Argument(..., help="Search query (natural language)"),
    limit: int = typer.Option(
        25, "--limit", "-n", help="Maximum results to return"
    ),
    offset: int = typer.Option(
        0, "--offset", help="Skip first N results (for pagination)"
    ),
    folder: Optional[str] = typer.Option(
        None, "--folder", "-f", help="Limit search to folder path"
    ),
    include_summary: bool = typer.Option(
        False, "--include-summary", "-s", help="Include summaries in output"
    ),
    type_filter: Optional[str] = typer.Option(
        None, "--type", "-t", help="Filter by type (doc, sheet, pdf, etc.)"
    ),
) -> None:
    """Search indexed files using semantic similarity.

    Requires authentication via 'gsift auth login' first.
    Results are filtered to files you have permission to access.

    Examples:
        gsift search "budget reports"
        gsift search "Q4 revenue" --folder "/Finance"
        gsift search "meeting notes" --type doc --limit 5
        gsift search "type:pdf contracts" --include-summary
    """
    import logging

    cli_ctx = get_ctx(ctx)
    config = cli_ctx.get("config")
    profile_name = cli_ctx.get("profile", "default")
    verbose = cli_ctx.get("verbose", False)
    json_output = cli_ctx.get("json_output", False) or "--json" in sys.argv
    remote_url = cli_ctx.get("remote")

    # Handle remote search
    if remote_url:
        _search_remote(
            remote_url=remote_url,
            query=query,
            limit=limit,
            offset=offset,
            folder=folder,
            include_summary=include_summary,
            type_filter=type_filter,
            json_output=json_output,
            verbose=verbose,
        )
        return

    # Local search - imports only needed for local mode
    from gsift.auth import OAuthManager
    from gsift.core.config import ensure_data_dir
    from gsift.embedding import EmbeddingService
    from gsift.search import Searcher
    from gsift.storage.metadata import SQLiteMetadataStore
    from gsift.storage.vectors import ChromaVectorStore

    if verbose:
        logging.basicConfig(
            level=logging.INFO,
            format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        )

    # Get profile config
    profile_config = config.profiles.get(profile_name)
    if not profile_config:
        error = GsiftError(
            code="CONFIG_ERROR",
            message=f"Profile '{profile_name}' not found",
        )
        typer.echo(format_error(error, json_output), err=True)
        raise typer.Exit(code=1)

    # Check authentication
    client_secrets_path = None
    if profile_config.oauth_client_secret:
        client_secrets_path = Path(profile_config.oauth_client_secret)

    oauth = OAuthManager(profile_name, client_secrets_path)

    if not oauth.is_authenticated:
        error = GsiftError(
            code="AUTH_REQUIRED",
            message="Authentication required for search",
            details={"hint": "Run 'gsift auth login' first"},
        )
        typer.echo(format_error(error, json_output), err=True)
        raise typer.Exit(code=1)

    user_email = oauth.get_user_email()
    if not user_email:
        error = GsiftError(
            code="AUTH_ERROR",
            message="Could not determine user email from credentials",
        )
        typer.echo(format_error(error, json_output), err=True)
        raise typer.Exit(code=1)

    try:
        # Set up services
        data_dir = ensure_data_dir(profile_name)
        db_path = data_dir / "metadata.db"

        metadata_store = SQLiteMetadataStore(db_path)
        from gsift.storage.vectors import ModelMismatchError
        vector_store = ChromaVectorStore(
            data_dir, model_slug=profile_config.embedding.model
        )
        try:
            vector_store.initialize()
        except ModelMismatchError as e:
            error = GsiftError(code="MODEL_MISMATCH", message=str(e))
            typer.echo(format_error(error, json_output), err=True)
            raise typer.Exit(code=1)

        embedding_service = EmbeddingService(profile_config.embedding)

        # Create searcher
        searcher = Searcher(
            embedding_service=embedding_service,
            vector_store=vector_store,
            metadata_store=metadata_store,
        )

        # Build filters from CLI options
        filters: dict[str, str] = {}
        if type_filter:
            filters["type"] = type_filter

        # Execute search
        results = searcher.search(
            query=query,
            user_email=user_email,
            limit=limit,
            offset=offset,
            folder=folder,
            include_summary=include_summary,
            filters=filters if filters else None,
        )

        # Get total count for pagination info
        # Note: This is approximate - actual filtered count may differ due to permissions
        try:
            total_count = vector_store.collection.count()
        except Exception:
            total_count = len(results)

        # Output results
        if json_output:
            result_dicts = [
                {
                    "file_id": r.file_id,
                    "name": r.name,
                    "path": r.path,
                    "mime_type": r.mime_type,
                    "web_view_link": r.web_view_link,
                    "created_time": r.created_time.isoformat() if r.created_time else None,
                    "modified_time": r.modified_time.isoformat() if r.modified_time else None,
                    "size_bytes": r.size_bytes,
                    "score": round(r.score, 4),
                    **({"summary": r.summary} if r.summary else {}),
                }
                for r in results
            ]
            typer.echo(format_response(
                result_dicts,
                query=query,
                total_count=total_count,
                offset=offset,
                extra={"user": user_email},
            ))
        else:
            if not results:
                typer.echo("No results found.")
            else:
                typer.echo(f"Found {len(results)} result(s):\n")
                for i, r in enumerate(results, 1):
                    typer.echo(f"{i}. {r.name}")
                    typer.echo(f"   Path: {r.path}")
                    typer.echo(f"   Score: {r.score:.2f}")
                    if r.web_view_link:
                        typer.echo(f"   Link: {r.web_view_link}")
                    if r.summary:
                        # Truncate long summaries for display
                        summary = r.summary[:200] + "..." if len(r.summary) > 200 else r.summary
                        typer.echo(f"   Summary: {summary}")
                    typer.echo()

        raise typer.Exit(code=0)

    except typer.Exit:
        raise  # Re-raise Exit exceptions (including success)

    except Exception as e:
        error = GsiftError(code="SEARCH_ERROR", message=f"Search failed: {e}")
        typer.echo(format_error(error, json_output), err=True)
        raise typer.Exit(code=1)


@auth_app.callback(invoke_without_command=True)
def auth_status(ctx: typer.Context) -> None:
    """Show current authentication status for both search and indexing.

    When called without subcommand (just 'gsift auth'), displays
    the authenticated accounts for both search (identity) and indexing (Drive).
    """
    from gsift.auth import OAuthManager
    from gsift.core.drive import DriveService

    # Skip if subcommand invoked
    if ctx.invoked_subcommand is not None:
        return

    cli_ctx = get_ctx(ctx)
    profile_name = cli_ctx.get("profile", "default")
    json_output = cli_ctx.get("json_output", False)
    config = cli_ctx.get("config")

    # Get profile config for client secrets path
    profile_config = config.profiles.get(profile_name)
    client_secrets_path = None
    if profile_config and profile_config.oauth_client_secret:
        client_secrets_path = Path(profile_config.oauth_client_secret)

    oauth = OAuthManager(profile_name, client_secrets_path)

    # Get search identity
    search_email = None
    if oauth.is_authenticated:
        identity = oauth.get_user_identity()
        search_email = identity.get("email") if identity else None

    # Get indexing identity
    index_email = None
    drive_creds = oauth.get_drive_credentials()
    if drive_creds:
        try:
            drive = DriveService(oauth_credentials=drive_creds)
            about = drive.service.about().get(fields="user").execute()
            index_email = about["user"]["emailAddress"]
        except Exception:
            pass  # Token might be invalid

    if json_output:
        typer.echo(json.dumps({
            "profile": profile_name,
            "search": {
                "authenticated": search_email is not None,
                "email": search_email,
            },
            "index": {
                "authenticated": index_email is not None,
                "email": index_email,
            },
        }))
    else:
        typer.echo(f"Authentication Status (profile: {profile_name})\n")
        if search_email:
            typer.echo(f"  Search as:  {search_email}")
        else:
            typer.echo("  Search as:  Not authenticated (run 'gsift auth login')")

        if index_email:
            typer.echo(f"  Index as:   {index_email}")
        else:
            typer.echo("  Index as:   Not authenticated (run 'gsift auth login-index')")

        if search_email and index_email and search_email != index_email:
            typer.echo(f"\n  Note: Search and index identities differ!")


@auth_app.command()
def login(
    ctx: typer.Context,
    headless: bool = typer.Option(
        False, "--headless", help="Print auth URL and ask for code (no browser)"
    ),
    copy_url: bool = typer.Option(
        False, "--copy-url", help="Print auth URL and accept full callback URL (headless-friendly)"
    ),
) -> None:
    """Authenticate via OAuth (opens browser).

    For containerised or SSH environments use --copy-url: the auth URL is
    printed, you open it in any browser, and paste the full redirect URL back.
    """
    from gsift.auth import OAuthManager

    cli_ctx = get_ctx(ctx)
    profile_name = cli_ctx.get("profile", "default")
    json_output = cli_ctx.get("json_output", False)
    config = cli_ctx.get("config")

    # Get profile config
    profile_config = config.profiles.get(profile_name)
    if not profile_config:
        error = GsiftError(
            code="CONFIG_ERROR",
            message=f"Profile '{profile_name}' not found in config",
        )
        typer.echo(format_error(error, json_output), err=True)
        raise typer.Exit(code=1)

    # Check client secrets path
    if not profile_config.oauth_client_secret:
        error = GsiftError(
            code="CONFIG_ERROR",
            message=f"No oauth_client_secret configured for profile '{profile_name}'",
            details={"hint": "Add oauth_client_secret path to your config.yaml profile"},
        )
        typer.echo(format_error(error, json_output), err=True)
        raise typer.Exit(code=1)

    client_secrets_path = Path(profile_config.oauth_client_secret).expanduser()
    oauth = OAuthManager(profile_name, client_secrets_path)

    try:
        oauth.login(headless=headless, copy_url=copy_url)
        identity = oauth.get_user_identity()
        email = identity.get("email") if identity else "unknown"

        if json_output:
            typer.echo(json.dumps({
                "status": "success",
                "email": email,
                "profile": profile_name,
            }))
        else:
            typer.echo(f"Successfully authenticated as: {email}")

        raise typer.Exit(code=0)

    except typer.Exit:
        raise  # Re-raise Exit exceptions (including success)

    except FileNotFoundError as e:
        error = GsiftError(code="FILE_NOT_FOUND", message=str(e))
        typer.echo(format_error(error, json_output), err=True)
        raise typer.Exit(code=1)

    except Exception as e:
        error = GsiftError(code="AUTH_ERROR", message=f"Authentication failed: {e}")
        typer.echo(format_error(error, json_output), err=True)
        raise typer.Exit(code=1)


@auth_app.command(name="login-index")
def login_index(
    ctx: typer.Context,
    headless: bool = typer.Option(
        False, "--headless", help="Print auth URL and ask for code (no browser)"
    ),
    copy_url: bool = typer.Option(
        False, "--copy-url", help="Print auth URL and accept full callback URL (headless-friendly)"
    ),
) -> None:
    """Authenticate for indexing (Drive access, opens browser).

    This is separate from 'gsift auth login' which authenticates for search.
    Use this to change which account is used for crawling Drive files.

    Examples:
        gsift auth login-index
        gsift auth login-index --copy-url   # headless / container-friendly
        gsift auth login-index --profile work
    """
    from gsift.auth import OAuthManager
    from gsift.core.drive import DriveService

    cli_ctx = get_ctx(ctx)
    profile_name = cli_ctx.get("profile", "default")
    json_output = cli_ctx.get("json_output", False)
    config = cli_ctx.get("config")

    # Get profile config
    profile_config = config.profiles.get(profile_name)
    if not profile_config:
        error = GsiftError(
            code="CONFIG_ERROR",
            message=f"Profile '{profile_name}' not found in config",
        )
        typer.echo(format_error(error, json_output), err=True)
        raise typer.Exit(code=1)

    # Check client secrets path
    if not profile_config.oauth_client_secret:
        error = GsiftError(
            code="CONFIG_ERROR",
            message=f"No oauth_client_secret configured for profile '{profile_name}'",
            details={"hint": "Add oauth_client_secret path to your config.yaml profile"},
        )
        typer.echo(format_error(error, json_output), err=True)
        raise typer.Exit(code=1)

    client_secrets_path = Path(profile_config.oauth_client_secret).expanduser()
    oauth = OAuthManager(profile_name, client_secrets_path)

    try:
        if not json_output and not (headless or copy_url):
            typer.echo("Opening browser for Drive access authorization...")

        creds = oauth.login_for_drive(headless=headless, copy_url=copy_url)

        # Get the email from Drive API
        drive = DriveService(oauth_credentials=creds)
        about = drive.service.about().get(fields="user").execute()
        email = about["user"]["emailAddress"]

        if json_output:
            typer.echo(json.dumps({
                "status": "success",
                "email": email,
                "profile": profile_name,
                "scope": "indexing",
            }))
        else:
            typer.echo(f"Successfully authenticated for indexing as: {email}")

        raise typer.Exit(code=0)

    except typer.Exit:
        raise

    except FileNotFoundError as e:
        error = GsiftError(code="FILE_NOT_FOUND", message=str(e))
        typer.echo(format_error(error, json_output), err=True)
        raise typer.Exit(code=1)

    except Exception as e:
        error = GsiftError(code="AUTH_ERROR", message=f"Authentication failed: {e}")
        typer.echo(format_error(error, json_output), err=True)
        raise typer.Exit(code=1)


@auth_app.command(name="generate-api-key")
def generate_api_key(ctx: typer.Context) -> None:
    """Generate a random API key and write it to config.yaml.

    Prints the generated key to stdout so it can be captured for use in
    clients, docker-compose .env files, etc.

    Examples:
        gsift auth generate-api-key
        gsift --profile work auth generate-api-key
    """
    import secrets

    from gsift.core.config import (
        ProfileConfig,
        get_config_file,
        save_config,
    )

    cli_ctx = get_ctx(ctx)
    profile_name = cli_ctx.get("profile", "default")
    json_output = cli_ctx.get("json_output", False)
    config = cli_ctx.get("config")

    # Ensure the profile exists in config
    if profile_name not in config.profiles:
        config.profiles[profile_name] = ProfileConfig()

    # Generate a URL-safe key (32 bytes → 64 hex chars)
    api_key = secrets.token_hex(32)
    config.profiles[profile_name].server.api_key = api_key

    try:
        save_config(config)
    except OSError as e:
        error = GsiftError(code="IO_ERROR", message=f"Failed to write config: {e}")
        typer.echo(format_error(error, json_output), err=True)
        raise typer.Exit(code=1)

    if json_output:
        typer.echo(json.dumps({"api_key": api_key, "profile": profile_name}))
    else:
        typer.echo(f"Generated API key (saved to {get_config_file()}):")
        typer.echo(f"  {api_key}")
        typer.echo()
        typer.echo("Set this in your client or docker-compose .env as GSIFT_API_KEY.")

    raise typer.Exit(code=0)


@auth_app.command()
def logout(ctx: typer.Context) -> None:
    """Remove stored authentication credentials (both search and index)."""
    from gsift.auth import OAuthManager

    cli_ctx = get_ctx(ctx)
    profile_name = cli_ctx.get("profile", "default")
    json_output = cli_ctx.get("json_output", False)

    oauth = OAuthManager(profile_name)
    oauth.logout()

    # Also remove Drive token
    drive_token = oauth.drive_token_path
    if drive_token.exists():
        drive_token.unlink()

    if json_output:
        typer.echo(json.dumps({
            "status": "success",
            "profile": profile_name,
        }))
    else:
        typer.echo("Logged out successfully (search and index credentials removed).")

    raise typer.Exit(code=0)


def _get_systemd_service(profile_name: str, port: int, gsift_path: str) -> str:
    """Generate systemd service file content."""
    return f"""[Unit]
Description=gsift search server (profile: {profile_name})
After=network.target tailscaled.service
Wants=tailscaled.service

[Service]
Type=simple
ExecStart={gsift_path} --profile {profile_name} serve --port {port}
Restart=on-failure
RestartSec=5
Environment=HOME={Path.home()}

[Install]
WantedBy=default.target
"""


def _get_service_name(profile_name: str) -> str:
    """Get systemd service name for a profile."""
    return f"gsift-server-{profile_name}.service"


@app.command()
def serve(
    ctx: typer.Context,
    port: int = typer.Option(8080, "--port", "-p", help="Port to listen on"),
    install: bool = typer.Option(False, "--install", help="Install as systemd user service"),
    uninstall: bool = typer.Option(False, "--uninstall", help="Remove systemd user service"),
    status: bool = typer.Option(False, "--status", help="Show service status"),
    json_logs: bool = typer.Option(False, "--json-logs", help="Structured JSON log output (one object per line)"),
    require_api_key: bool = typer.Option(False, "--require-api-key", help="Fail hard if api_key is not configured"),
    generate_key: bool = typer.Option(False, "--generate-key", help="Generate and save a new API key, then exit"),
) -> None:
    """Start HTTP server for remote search access.

    SECURITY: Binds ONLY to Tailscale interface (100.x.x.x).
    Refuses to start if Tailscale is not available.

    Examples:
        gsift serve                    # Start on port 8080
        gsift serve --port 9000        # Start on port 9000
        gsift serve --install          # Install as systemd service
        gsift serve --uninstall        # Remove systemd service
        gsift serve --status           # Check service status
        gsift --profile work serve     # Use 'work' profile
    """
    import shutil
    import subprocess

    cli_ctx = get_ctx(ctx)
    config = cli_ctx.get("config")
    profile_name = cli_ctx.get("profile", "default")
    json_output = cli_ctx.get("json_output", False)

    # Handle --generate-key: generate a new API key, save it, and exit.
    if generate_key:
        import secrets

        from gsift.core.config import ProfileConfig, get_config_file, save_config

        if profile_name not in config.profiles:
            config.profiles[profile_name] = ProfileConfig()

        api_key = secrets.token_hex(32)
        config.profiles[profile_name].server.api_key = api_key

        try:
            save_config(config)
        except OSError as e:
            error = GsiftError(code="IO_ERROR", message=f"Failed to write config: {e}")
            typer.echo(format_error(error, json_output), err=True)
            raise typer.Exit(code=1)

        if json_output:
            typer.echo(json.dumps({"api_key": api_key, "profile": profile_name}))
        else:
            typer.echo(f"Generated API key (saved to {get_config_file()}):")
            typer.echo(f"  {api_key}")
            typer.echo()
            typer.echo("Set this in your client or docker-compose .env as GSIFT_API_KEY.")
        raise typer.Exit(code=0)

    service_name = _get_service_name(profile_name)
    service_dir = Path.home() / ".config" / "systemd" / "user"
    service_path = service_dir / service_name

    # Handle --status
    if status:
        result = subprocess.run(
            ["systemctl", "--user", "status", service_name],
            capture_output=True,
            text=True,
        )
        typer.echo(result.stdout)
        if result.stderr:
            typer.echo(result.stderr, err=True)
        raise typer.Exit(code=result.returncode)

    # Handle --uninstall
    if uninstall:
        if not service_path.exists():
            typer.echo(f"Service not installed: {service_path}")
            raise typer.Exit(code=0)

        subprocess.run(["systemctl", "--user", "stop", service_name], capture_output=True)
        subprocess.run(["systemctl", "--user", "disable", service_name], capture_output=True)
        service_path.unlink()
        subprocess.run(["systemctl", "--user", "daemon-reload"], capture_output=True)

        if json_output:
            typer.echo(json.dumps({"status": "uninstalled", "service": service_name}))
        else:
            typer.echo(f"Service removed: {service_name}")
        raise typer.Exit(code=0)

    # Handle --install
    if install:
        # Find gsift executable
        gsift_path = shutil.which("gsift")
        if not gsift_path:
            error = GsiftError(
                code="INSTALL_ERROR",
                message="Could not find gsift executable in PATH",
            )
            typer.echo(format_error(error, json_output), err=True)
            raise typer.Exit(code=1)

        # Validate profile exists
        profile_config = config.profiles.get(profile_name)
        if not profile_config:
            error = GsiftError(
                code="CONFIG_ERROR",
                message=f"Profile '{profile_name}' not found",
            )
            typer.echo(format_error(error, json_output), err=True)
            raise typer.Exit(code=1)

        # Create service directory
        service_dir.mkdir(parents=True, exist_ok=True)

        # Write service file
        service_content = _get_systemd_service(profile_name, port, gsift_path)
        service_path.write_text(service_content)

        # Reload and enable
        subprocess.run(["systemctl", "--user", "daemon-reload"], check=True)
        subprocess.run(["systemctl", "--user", "enable", service_name], check=True)
        subprocess.run(["systemctl", "--user", "start", service_name], check=True)

        if json_output:
            typer.echo(json.dumps({
                "status": "installed",
                "service": service_name,
                "port": port,
                "profile": profile_name,
            }))
        else:
            typer.echo(f"Service installed and started: {service_name}")
            typer.echo()
            typer.echo("Commands:")
            typer.echo(f"  gsift serve --status              # Check status")
            typer.echo(f"  journalctl --user -u {service_name} -f  # View logs")
            typer.echo(f"  systemctl --user restart {service_name}  # Restart")
            typer.echo(f"  gsift serve --uninstall           # Remove service")

        raise typer.Exit(code=0)

    # Normal serve mode - validate and run
    from gsift.auth import OAuthManager
    from gsift.server import create_app, get_tailscale_ip

    # Get profile config
    profile_config = config.profiles.get(profile_name)
    if not profile_config:
        error = GsiftError(
            code="CONFIG_ERROR",
            message=f"Profile '{profile_name}' not found",
        )
        typer.echo(format_error(error, json_output), err=True)
        raise typer.Exit(code=1)

    server_config = profile_config.server

    # Fail hard if API key is required but not configured.
    if require_api_key and not server_config.api_key:
        error = GsiftError(
            code="CONFIG_ERROR",
            message="--require-api-key is set but api_key is not configured",
            details={"hint": "Set server.api_key in config.yaml or use GSIFT_API_KEY env var"},
        )
        typer.echo(format_error(error, json_output), err=True)
        raise typer.Exit(code=1)

    # Warn when running without authentication.
    if not server_config.api_key:
        typer.echo(
            "WARNING: api_key is not configured; server accepts unauthenticated requests.",
            err=True,
        )
    if not server_config.admin_api_key:
        typer.echo(
            "WARNING: admin_api_key is not configured; admin endpoints are inaccessible.",
            err=True,
        )

    # Determine bind host
    if server_config.require_tailscale:
        bind_host = get_tailscale_ip()
        if not bind_host:
            error = GsiftError(
                code="NETWORK_ERROR",
                message="Tailscale interface not found",
                details={"hint": "Server configured to require Tailscale. Ensure Tailscale is connected or set server.require_tailscale: false."},
            )
            typer.echo(format_error(error, json_output), err=True)
            raise typer.Exit(code=1)
    else:
        bind_host = server_config.host

    # Get authenticated user email (for permission filtering)
    client_secrets_path = None
    if profile_config.oauth_client_secret:
        client_secrets_path = Path(profile_config.oauth_client_secret)

    user_email = os.environ.get("GSIFT_USER_EMAIL")

    if user_email:
        import logging as _logging
        _logging.getLogger("gsift.cli").info(
            "GSIFT_USER_EMAIL set, skipping OAuth, running as %s", user_email
        )
    else:
        oauth = OAuthManager(profile_name, client_secrets_path)
        if oauth.is_authenticated:
            user_email = oauth.get_user_email()
            if not user_email:
                typer.echo(
                    "WARNING: OAuth token present but could not determine user email. "
                    "Set GSIFT_USER_EMAIL to enable permission filtering.",
                    err=True,
                )
        else:
            typer.echo(
                "WARNING: No OAuth token and GSIFT_USER_EMAIL not set. "
                "Server starting in degraded mode: search endpoints will return 503. "
                "Set GSIFT_USER_EMAIL=user@example.com or run gsift auth login.",
                err=True,
            )

    # Create and run the app
    try:
        import uvicorn

        if json_logs:
            from gsift.core.log_config import configure_json_logging, UVICORN_JSON_LOG_CONFIG
            configure_json_logging()

        server_app = create_app(profile_name=profile_name, user_email=user_email)

        if not json_logs:
            typer.echo(f"Starting gsift server...")
            typer.echo(f"  Profile: {profile_name}")
            typer.echo(f"  User: {user_email}")
            typer.echo(f"  Binding to: http://{bind_host}:{port}")
            if server_config.api_key:
                typer.echo(f"  Auth: API key required")
            typer.echo()
            typer.echo("API docs: http://{bind_host}:{port}/docs")
            typer.echo()

        if json_logs:
            uvicorn.run(server_app, host=bind_host, port=port, log_level="info", log_config=UVICORN_JSON_LOG_CONFIG, timeout_graceful_shutdown=8)
        else:
            uvicorn.run(server_app, host=bind_host, port=port, log_level="info", timeout_graceful_shutdown=8)

    except ImportError:
        error = GsiftError(
            code="MISSING_DEPENDENCY",
            message="Server dependencies not installed",
            details={"hint": "Install with: pip install gsift[server]"},
        )
        typer.echo(format_error(error, json_output), err=True)
        raise typer.Exit(code=1)

    except Exception as e:
        error = GsiftError(code="SERVER_ERROR", message=f"Server failed: {e}")
        typer.echo(format_error(error, json_output), err=True)
        raise typer.Exit(code=1)


@app.command()
def mcp(
    ctx: typer.Context,
    transport: str = typer.Option("stdio", "--transport", "-t", help="Transport: stdio or sse"),
    port: int = typer.Option(8081, "--port", "-p", help="Port for SSE transport"),
    host: str = typer.Option("127.0.0.1", "--host", help="Host for SSE transport"),
) -> None:
    """Start MCP server for AI agent integration.

    Exposes gsift search as MCP tools: search_documents, get_document, list_sources.

    Examples:
        gsift mcp                          # Start stdio server (for Claude Desktop)
        gsift mcp --transport sse          # Start SSE server on localhost:8081
        gsift mcp -t sse --port 9000       # SSE on custom port
        gsift --profile work mcp           # Use 'work' profile
    """
    cli_ctx = get_ctx(ctx)
    config = cli_ctx.get("config")
    profile_name = cli_ctx.get("profile", "default")
    json_output = cli_ctx.get("json_output", False)

    profile_config = config.profiles.get(profile_name)
    if not profile_config:
        error = GsiftError(
            code="CONFIG_ERROR",
            message=f"Profile '{profile_name}' not found",
        )
        typer.echo(format_error(error, json_output), err=True)
        raise typer.Exit(code=1)

    # Get user email for permission filtering (optional for MCP)
    user_email = None
    try:
        from gsift.auth import OAuthManager
        client_secrets_path = None
        if profile_config.oauth_client_secret:
            client_secrets_path = Path(profile_config.oauth_client_secret)
        oauth = OAuthManager(profile_name, client_secrets_path)
        if oauth.is_authenticated:
            user_email = oauth.get_user_email()
    except Exception:
        pass

    try:
        from gsift.mcp import create_mcp_server

        server = create_mcp_server(profile_name=profile_name, user_email=user_email)

        if transport == "stdio":
            import asyncio
            from mcp.server.stdio import stdio_server

            async def run_stdio():
                async with stdio_server() as (read_stream, write_stream):
                    await server.run(read_stream, write_stream, server.create_initialization_options())

            asyncio.run(run_stdio())

        elif transport == "sse":
            import uvicorn
            from mcp.server.sse import SseServerTransport
            from starlette.applications import Starlette
            from starlette.routing import Mount, Route

            sse = SseServerTransport("/messages/")

            async def handle_sse(request):
                async with sse.connect_sse(request.scope, request.receive, request._send) as (read_stream, write_stream):
                    await server.run(read_stream, write_stream, server.create_initialization_options())

            starlette_app = Starlette(
                routes=[
                    Route("/sse", endpoint=handle_sse),
                    Mount("/messages/", app=sse.handle_post_message),
                ],
            )

            typer.echo(f"Starting gsift MCP server (SSE)...")
            typer.echo(f"  Profile: {profile_name}")
            if user_email:
                typer.echo(f"  User: {user_email}")
            typer.echo(f"  Endpoint: http://{host}:{port}/sse")
            typer.echo()

            uvicorn.run(starlette_app, host=host, port=port, log_level="info")

        else:
            error = GsiftError(
                code="CONFIG_ERROR",
                message=f"Unknown transport: {transport}. Use 'stdio' or 'sse'.",
            )
            typer.echo(format_error(error, json_output), err=True)
            raise typer.Exit(code=1)

    except ImportError as e:
        error = GsiftError(
            code="MISSING_DEPENDENCY",
            message="MCP dependencies not installed",
            details={"hint": "Install with: pip install gsift[mcp]", "error": str(e)},
        )
        typer.echo(format_error(error, json_output), err=True)
        raise typer.Exit(code=1)

    except Exception as e:
        error = GsiftError(code="MCP_ERROR", message=f"MCP server failed: {e}")
        typer.echo(format_error(error, json_output), err=True)
        raise typer.Exit(code=1)


@app.command()
def upload(
    ctx: typer.Context,
    files: list[Path] = typer.Argument(..., help="File(s) to upload and index"),
    process_now: bool = typer.Option(
        True, "--process/--no-process", help="Process through extraction pipeline immediately"
    ),
    do_embed: bool = typer.Option(
        True, "--embed/--no-embed", help="Generate embeddings after processing"
    ),
) -> None:
    """Upload local files for indexing and search.

    Uploads files into the gsift index, processes them through the
    extraction → summarization → embedding pipeline, making them
    searchable alongside Google Drive documents.

    Examples:
        gsift upload report.pdf
        gsift upload doc1.pdf doc2.docx notes.txt
        gsift upload --no-process report.pdf    # Index only, process later
    """
    import hashlib
    import mimetypes
    import uuid
    from datetime import datetime

    from gsift.core.config import ensure_data_dir
    from gsift.extraction import SUPPORTED_MIME_TYPES, LocalExtractor
    from gsift.extraction.summarizer import create_summarizer
    from gsift.storage.metadata import SQLiteMetadataStore

    cli_ctx = get_ctx(ctx)
    config = cli_ctx.get("config")
    profile_name = cli_ctx.get("profile", "default")
    json_output = cli_ctx.get("json_output", False)
    cron_mode = cli_ctx.get("cron", False)

    profile_config = config.profiles.get(profile_name)
    if not profile_config:
        error = GsiftError(
            code="CONFIG_ERROR",
            message=f"Profile '{profile_name}' not found",
        )
        typer.echo(format_error(error, json_output), err=True)
        raise typer.Exit(code=1)

    data_dir = ensure_data_dir(profile_name)
    uploads_dir = data_dir / "uploads"
    uploads_dir.mkdir(parents=True, exist_ok=True)

    db_path = data_dir / "metadata.db"
    metadata_store = SQLiteMetadataStore(db_path)
    metadata_store.initialize()

    stats = {"uploaded": 0, "extracted": 0, "summarized": 0, "embedded": 0, "failed": 0}
    results = []

    extractor = LocalExtractor() if process_now else None
    summarizer = create_summarizer(profile_config.llm) if process_now else None

    embedder = None
    vector_store = None
    if do_embed and process_now:
        from gsift.embedding import EmbeddingService
        from gsift.storage.vectors import ChromaVectorStore, ModelMismatchError

        embedder = EmbeddingService(profile_config.embedding)
        vector_store = ChromaVectorStore(
            data_dir, model_slug=profile_config.embedding.model
        )
        try:
            vector_store.initialize()
        except ModelMismatchError as e:
            err = GsiftError(code="MODEL_MISMATCH", message=str(e))
            typer.echo(format_error(err, json_output), err=True)
            raise typer.Exit(code=1)
        vector_store.validate_dimensions(embedder.dimensions)

    for file_path in files:
        if not file_path.exists():
            if not json_output:
                typer.echo(f"File not found: {file_path}", err=True)
            stats["failed"] += 1
            continue

        content_type, _ = mimetypes.guess_type(str(file_path))
        if not content_type:
            content_type = "application/octet-stream"

        if content_type not in SUPPORTED_MIME_TYPES:
            if not json_output:
                typer.echo(f"Unsupported file type ({content_type}): {file_path}", err=True)
            stats["failed"] += 1
            continue

        file_id = str(uuid.uuid4())
        safe_name = file_path.name
        dest = uploads_dir / f"{file_id}_{safe_name}"

        content_bytes = file_path.read_bytes()
        dest.write_bytes(content_bytes)

        md5 = hashlib.md5(content_bytes).hexdigest()
        now = datetime.utcnow()

        metadata_store.upsert_file(file_id, {
            "name": safe_name,
            "mime_type": content_type,
            "path": f"/uploads/{safe_name}",
            "parent_id": None,
            "drive_id": None,
            "size_bytes": len(content_bytes),
            "created_time": now,
            "modified_time": now,
            "md5_checksum": md5,
            "web_view_link": None,
            "indexed_at": now,
            "source": "upload",
        })

        metadata_store.update_processing_status(file_id, extraction_status="pending")
        stats["uploaded"] += 1

        file_result = {"file_id": file_id, "name": safe_name, "status": "indexed"}

        if process_now and extractor and extractor.can_extract(content_type):
            extraction = extractor.extract(file_id, content_type, dest)
            if extraction.success:
                metadata_store.update_processing_status(
                    file_id, extraction_status="completed", summary_status="pending",
                )
                stats["extracted"] += 1

                if summarizer:
                    summary_result = summarizer.summarize(file_id, extraction.content)
                    if summary_result.success:
                        metadata_store.update_processing_status(
                            file_id, summary_status="completed", summary=summary_result.summary,
                        )
                        stats["summarized"] += 1
                        file_result["summary"] = "completed"

                        if embedder and vector_store:
                            embed_result = embedder.embed_one(
                                file_id=file_id,
                                path=f"/uploads/{safe_name}",
                                name=safe_name,
                                summary=summary_result.summary,
                            )
                            if embed_result.success:
                                vector_store.add(
                                    file_id=file_id,
                                    embedding=embed_result.embedding,
                                    metadata={"path": f"/uploads/{safe_name}", "name": safe_name},
                                )
                                metadata_store.update_embedding_status(
                                    file_id, embedding_status="completed", embedding_hash=embed_result.content_hash,
                                )
                                stats["embedded"] += 1
                                file_result["embedding"] = "completed"
                            else:
                                metadata_store.update_embedding_status(
                                    file_id, embedding_status="failed", embedding_error=embed_result.error,
                                )
                    else:
                        metadata_store.update_processing_status(
                            file_id, summary_status="failed", summary_error=summary_result.error,
                        )
            else:
                metadata_store.update_processing_status(
                    file_id, extraction_status="failed", extraction_error=extraction.error,
                )
                stats["failed"] += 1

        if not json_output and not cron_mode:
            typer.echo(f"Uploaded: {safe_name} ({file_id})")

        results.append(file_result)

    if json_output:
        typer.echo(json.dumps({"files": results, "stats": stats}))
    elif cron_mode:
        typer.echo(f"upload: {stats['uploaded']} files, {stats['failed']} errors")
    else:
        typer.echo(
            f"\nDone: {stats['uploaded']} uploaded, {stats['extracted']} extracted, "
            f"{stats['summarized']} summarized, {stats['embedded']} embedded, "
            f"{stats['failed']} failed"
        )


def cli() -> None:
    """Entry point for CLI.

    Wraps the Typer app with global exception handling to ensure
    proper exit codes and error formatting.
    """
    try:
        app()
    except SystemExit:
        # Let normal exits through
        raise
    except Exception as exc:
        # Determine JSON output from sys.argv (since context may not be available)
        json_output = "--json" in sys.argv
        formatted_error, exit_code = handle_exception(exc, json_output)
        typer.echo(formatted_error, err=True)
        raise typer.Exit(code=exit_code)
