"""Google Drive API service wrapper.

Provides authenticated access to Drive API using service account or OAuth credentials.
"""

from pathlib import Path
from typing import Any, Iterator, Optional, Union

from google.oauth2 import service_account
from google.oauth2.credentials import Credentials as OAuthCredentials
from googleapiclient.discovery import build, Resource

# Drive API read-only scope for indexing
SCOPES = ['https://www.googleapis.com/auth/drive.readonly']


class DriveService:
    """Wrapper for Google Drive API v3 service.

    Provides an authenticated Drive API client using either service account
    or OAuth credentials.
    """

    def __init__(
        self,
        service_account_path: Optional[str | Path] = None,
        oauth_credentials: Optional[OAuthCredentials] = None,
    ) -> None:
        """Initialize Drive service with credentials.

        Args:
            service_account_path: Path to service account JSON key file.
            oauth_credentials: OAuth credentials with Drive scope.

        Raises:
            FileNotFoundError: If service account file doesn't exist.
            ValueError: If credentials are invalid or neither provided.
        """
        if service_account_path:
            sa_path = Path(service_account_path)
            if not sa_path.exists():
                raise FileNotFoundError(f"Service account file not found: {sa_path}")

            try:
                self._credentials = service_account.Credentials.from_service_account_file(
                    str(sa_path),
                    scopes=SCOPES
                )
                self._is_service_account = True
            except Exception as e:
                raise ValueError(f"Invalid service account credentials: {e}") from e
        elif oauth_credentials:
            self._credentials = oauth_credentials
            self._is_service_account = False
        else:
            raise ValueError("Either service_account_path or oauth_credentials required")

        self._service: Resource = build('drive', 'v3', credentials=self._credentials)

    @property
    def service(self) -> Resource:
        """Get the underlying Drive API service object."""
        return self._service

    @property
    def service_account_email(self) -> Optional[str]:
        """Get the service account email for sharing verification."""
        if self._is_service_account:
            return self._credentials.service_account_email
        return None

    def get_start_page_token(self, drive_id: Optional[str] = None) -> str:
        """Get starting page token for tracking future changes.

        Call after a full index completes to get the token for future incremental syncs.

        Args:
            drive_id: Optional shared drive ID for scoped tokens.

        Returns:
            Page token string (doesn't expire but can be invalidated).
        """
        params = {"supportsAllDrives": True}
        if drive_id:
            params["driveId"] = drive_id

        response = self._service.changes().getStartPageToken(**params).execute()
        return response.get("startPageToken")

    def list_changes(
        self,
        page_token: str,
        page_size: int = 100,
    ) -> Iterator[tuple[list[dict], Optional[str]]]:
        """Iterate through all changes since the given token.

        Args:
            page_token: Token from previous sync or getStartPageToken.
            page_size: Number of changes per page (default 100, max 1000).

        Yields:
            Tuple of (changes list, new_start_page_token or None).
            The final yield includes the new start token for next sync.

        Raises:
            HttpError: On API errors (410 means token invalidated).
        """
        # Define fields to request (from RESEARCH.md)
        CHANGE_FIELDS = (
            "nextPageToken,newStartPageToken,"
            "changes(fileId,removed,time,changeType,"
            "file(id,name,mimeType,parents,size,createdTime,modifiedTime,"
            "webViewLink,md5Checksum,driveId,trashed,"
            "permissions(id,type,role,emailAddress,domain,displayName,"
            "expirationTime,deleted,"
            "permissionDetails(permissionType,role,inherited,inheritedFrom))))"
        )

        while page_token:
            response = self._service.changes().list(
                pageToken=page_token,
                includeRemoved=True,
                includeItemsFromAllDrives=True,
                supportsAllDrives=True,
                fields=CHANGE_FIELDS,
                pageSize=min(page_size, 1000),
            ).execute()

            changes = response.get("changes", [])
            new_start_token = response.get("newStartPageToken")

            yield changes, new_start_token

            page_token = response.get("nextPageToken")


    def get_file_permissions(self, file_id: str) -> Optional[list[dict]]:
        """Fetch current permissions for a single file from the Drive API.

        Used by the periodic permission refresh batch to get fresh ACLs without
        re-fetching full file metadata.

        Args:
            file_id: Google Drive file ID.

        Returns:
            List of permission dicts on success.
            None if the file is no longer accessible (403) or not found (404) —
            callers should clear or delete the file's permissions in that case.

        Raises:
            HttpError: For unexpected API errors (not 403/404).
        """
        from googleapiclient.errors import HttpError

        PERM_FIELDS = (
            "permissions(id,type,role,emailAddress,domain,displayName,"
            "expirationTime,deleted,"
            "permissionDetails(permissionType,role,inherited,inheritedFrom))"
        )
        try:
            result = self._service.files().get(
                fileId=file_id,
                fields=PERM_FIELDS,
                supportsAllDrives=True,
            ).execute()
            return result.get("permissions", [])
        except HttpError as e:
            if e.resp.status in (403, 404):
                return None
            raise


def create_drive_service(
    service_account_path: Optional[str | Path] = None,
    oauth_credentials: Optional[OAuthCredentials] = None,
) -> DriveService:
    """Factory function to create a Drive service.

    Args:
        service_account_path: Path to service account JSON key file.
        oauth_credentials: OAuth credentials with Drive scope.

    Returns:
        Authenticated DriveService instance.
    """
    return DriveService(
        service_account_path=service_account_path,
        oauth_credentials=oauth_credentials,
    )
