"""Periodic permission refresh batch for indexed Drive files.

Runs once per sync run (``gsift index``) and refreshes permissions for files
whose ``permissions_refreshed_at`` is older than the configured interval.
This keeps ACL data fresh without requiring a full re-index.
"""

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from gsift.core.drive import DriveService
    from gsift.storage.metadata import SQLiteMetadataStore


def run_permission_refresh_batch(
    drive_service: "DriveService",
    metadata_store: "SQLiteMetadataStore",
    interval_hours: int,
    batch_size: int,
) -> tuple[int, int]:
    """Refresh permissions for files with stale ACL data.

    Queries up to ``batch_size`` files whose ``permissions_refreshed_at`` is
    NULL or older than ``interval_hours``, fetches fresh permissions from the
    Drive API, and writes them back.

    On 403/404 (file no longer accessible) the file's permissions are cleared
    so it drops out of ACL-filtered search results on the next query.

    Args:
        drive_service: Authenticated DriveService.
        metadata_store: SQLiteMetadataStore.
        interval_hours: Staleness threshold in hours.
        batch_size: Maximum files to process this run (quota guard).

    Returns:
        Tuple of (refreshed, errors).  ``refreshed`` counts files whose
        permissions were successfully written (including clears on 403/404).
        ``errors`` counts files that raised unexpected exceptions.
    """
    file_ids = metadata_store.get_files_needing_permission_refresh(
        interval_hours=interval_hours,
        batch_size=batch_size,
    )
    refreshed = 0
    errors = 0
    for file_id in file_ids:
        try:
            perms = drive_service.get_file_permissions(file_id)
            if perms is None:
                # 403/404 — file inaccessible; clear permissions so it drops
                # out of ACL-filtered search results
                metadata_store.refresh_file_permissions(file_id, [])
            else:
                metadata_store.refresh_file_permissions(file_id, perms)
            refreshed += 1
        except Exception:
            errors += 1
    return refreshed, errors
