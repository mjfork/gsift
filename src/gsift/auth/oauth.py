"""OAuth authentication manager for user identity."""

from pathlib import Path
from typing import Optional

from google.auth.transport.requests import Request
from google.oauth2.credentials import Credentials
from google_auth_oauthlib.flow import InstalledAppFlow
from googleapiclient.discovery import build

from gsift.core.config import get_data_dir

# OAuth scopes - identity only for search permission filtering
OAUTH_SCOPES = [
    "openid",
    "https://www.googleapis.com/auth/userinfo.email",
]

# Drive scope for OAuth-based indexing (when no service account available)
OAUTH_DRIVE_SCOPES = [
    "https://www.googleapis.com/auth/drive.readonly",
    "https://www.googleapis.com/auth/drive.metadata.readonly",
]


class OAuthManager:
    """Manage OAuth credentials per profile.

    Handles:
    - Token storage in profile data directory
    - Browser-based login flow via InstalledAppFlow
    - Automatic token refresh when expired
    - User identity extraction via userinfo API
    """

    def __init__(self, profile: str, client_secrets_path: Optional[Path] = None):
        """Initialize OAuth manager.

        Args:
            profile: Profile name for token storage isolation
            client_secrets_path: Path to client_secret.json (optional - can be set later)
        """
        self.profile = profile
        self.client_secrets_path = client_secrets_path
        self._credentials: Optional[Credentials] = None

    @property
    def token_path(self) -> Path:
        """Get token file path for this profile."""
        return get_data_dir(self.profile) / "oauth_token.json"

    def get_credentials(self) -> Optional[Credentials]:
        """Load existing credentials, refreshing if needed.

        Returns:
            Valid credentials if available, None otherwise.
        """
        if self._credentials and self._credentials.valid:
            return self._credentials

        if self.token_path.exists():
            try:
                self._credentials = Credentials.from_authorized_user_file(
                    str(self.token_path), OAUTH_SCOPES
                )

                # Refresh if expired but has refresh token
                if self._credentials.expired and self._credentials.refresh_token:
                    self._credentials.refresh(Request())
                    self._save_credentials()

                if self._credentials.valid:
                    return self._credentials
            except Exception:
                # Invalid token file, will need to re-login
                pass

        return None

    def login(self, headless: bool = False, copy_url: bool = False) -> Credentials:
        """Initiate OAuth login flow via browser.

        Args:
            headless: If True, use console-based flow (prints URL, asks for code).
            copy_url: If True (implies headless), accept the full callback URL
                      instead of just the authorization code.

        Returns:
            Valid credentials after successful authentication.

        Raises:
            FileNotFoundError: If client_secrets_path not set or file missing.
            Exception: If OAuth flow fails.
        """
        if not self.client_secrets_path:
            raise FileNotFoundError(
                "OAuth client secrets path not configured. "
                "Set oauth_client_secret in profile config."
            )

        if not self.client_secrets_path.exists():
            raise FileNotFoundError(
                f"OAuth client secrets file not found: {self.client_secrets_path}"
            )

        flow = InstalledAppFlow.from_client_secrets_file(
            str(self.client_secrets_path),
            scopes=OAUTH_SCOPES,
        )

        if headless or copy_url:
            self._credentials = self._run_manual_flow(flow, copy_url=copy_url)
        else:
            try:
                self._credentials = flow.run_local_server(
                    host="localhost",
                    port=8080,
                    authorization_prompt_message="Opening browser for authentication...",
                    success_message="Authentication successful. You may close this window.",
                    open_browser=True,
                )
            except Exception:
                print("Browser not available. Using manual authorization flow.")
                self._credentials = self._run_manual_flow(flow)

        self._save_credentials()
        return self._credentials

    def logout(self) -> None:
        """Remove stored credentials."""
        if self.token_path.exists():
            self.token_path.unlink()
        self._credentials = None

    def _save_credentials(self) -> None:
        """Persist credentials to disk."""
        if self._credentials:
            self.token_path.parent.mkdir(parents=True, exist_ok=True)
            self.token_path.write_text(self._credentials.to_json())

    def get_user_email(self) -> Optional[str]:
        """Get authenticated user's email address.

        Returns:
            Email address if authenticated, None otherwise.
        """
        creds = self.get_credentials()
        if not creds:
            return None

        try:
            service = build("oauth2", "v2", credentials=creds)
            user_info = service.userinfo().get().execute()
            return user_info.get("email")
        except Exception:
            return None

    def get_user_identity(self) -> Optional[dict]:
        """Get full user identity information.

        Returns:
            Dict with email, name, domain (for Workspace users), or None.
        """
        creds = self.get_credentials()
        if not creds:
            return None

        try:
            service = build("oauth2", "v2", credentials=creds)
            user_info = service.userinfo().get().execute()

            email = user_info.get("email", "")
            domain = email.split("@")[1] if "@" in email else None

            return {
                "email": email,
                "name": user_info.get("name"),
                "domain": domain,
            }
        except Exception:
            return None

    @property
    def is_authenticated(self) -> bool:
        """Check if user is currently authenticated."""
        creds = self.get_credentials()
        return creds is not None and creds.valid

    @property
    def drive_token_path(self) -> Path:
        """Get Drive token file path for this profile."""
        return get_data_dir(self.profile) / "oauth_drive_token.json"

    def get_drive_credentials(self) -> Optional[Credentials]:
        """Load existing Drive credentials, refreshing if needed.

        Returns:
            Valid credentials with Drive scope if available, None otherwise.
        """
        if self.drive_token_path.exists():
            try:
                creds = Credentials.from_authorized_user_file(
                    str(self.drive_token_path), OAUTH_DRIVE_SCOPES
                )

                # Refresh if expired but has refresh token
                if creds.expired and creds.refresh_token:
                    creds.refresh(Request())
                    self.drive_token_path.write_text(creds.to_json())

                if creds.valid:
                    return creds
            except Exception:
                # Invalid token file, will need to re-login
                pass

        return None

    def _run_manual_flow(self, flow: InstalledAppFlow, copy_url: bool = False) -> Credentials:
        """Run manual OAuth flow for headless environments.

        Prints authorization URL and prompts user to enter the code or full
        callback URL (when copy_url=True).

        Args:
            flow: Configured InstalledAppFlow instance.
            copy_url: If True, accept the full callback URL and extract the
                      authorization code automatically.  Useful for
                      containerised / SSH environments where the redirect
                      address is not reachable.

        Returns:
            Credentials after successful authorization.
        """
        from urllib.parse import parse_qs, urlparse

        # Use loopback redirect for manual flow
        redirect_uri = "http://localhost"
        flow.redirect_uri = redirect_uri

        # Generate authorization URL with explicit redirect_uri
        auth_url, _ = flow.authorization_url(
            prompt="consent",
            access_type="offline",
        )

        print("\nPlease visit this URL to authorize access:")
        print(f"\n  {auth_url}\n")

        if copy_url:
            print("After authorizing, copy the FULL URL from your browser's address bar")
            print("(even if the page shows an error) and paste it below.\n")
            raw = input("Paste the full callback URL: ").strip()
            parsed = urlparse(raw)
            params = parse_qs(parsed.query)
            codes = params.get("code")
            if not codes:
                raise ValueError(
                    "No 'code' parameter found in the pasted URL. "
                    "Make sure you copied the complete URL from the address bar."
                )
            code = codes[0]
        else:
            print("After authorization, you will be redirected to a page that may show an error.")
            print("Copy the 'code' parameter from the URL and paste it below.")
            print("(The URL will look like: http://localhost/?code=XXXX&scope=...)\n")
            code = input("Enter the authorization code: ").strip()

        # Exchange code for credentials
        flow.fetch_token(code=code)
        return flow.credentials

    def login_for_drive(self, headless: bool = False, copy_url: bool = False) -> Credentials:
        """Initiate OAuth login flow with Drive scope for indexing.

        Args:
            headless: If True, use console-based flow (prints URL, asks for code).
                     If False, tries browser first, falls back to console.
            copy_url: If True (implies headless), accept the full callback URL
                      instead of just the authorization code.

        Returns:
            Valid credentials with drive.readonly scope.

        Raises:
            FileNotFoundError: If client_secrets_path not set or file missing.
            Exception: If OAuth flow fails.
        """
        if not self.client_secrets_path:
            raise FileNotFoundError(
                "OAuth client secrets path not configured. "
                "Set oauth_client_secret in profile config."
            )

        if not self.client_secrets_path.exists():
            raise FileNotFoundError(
                f"OAuth client secrets file not found: {self.client_secrets_path}"
            )

        flow = InstalledAppFlow.from_client_secrets_file(
            str(self.client_secrets_path),
            scopes=OAUTH_DRIVE_SCOPES,
        )

        if headless or copy_url:
            creds = self._run_manual_flow(flow, copy_url=copy_url)
        else:
            # Try browser-based flow, fall back to manual
            try:
                creds = flow.run_local_server(
                    host="localhost",
                    port=8080,
                    authorization_prompt_message="Opening browser for Drive access...",
                    success_message="Drive access granted. You may close this window.",
                    open_browser=True,
                )
            except Exception:
                # Browser not available, use manual flow
                print("Browser not available. Using manual authorization flow.")
                creds = self._run_manual_flow(flow)

        self.drive_token_path.parent.mkdir(parents=True, exist_ok=True)
        self.drive_token_path.write_text(creds.to_json())
        return creds

    @property
    def has_drive_access(self) -> bool:
        """Check if user has valid Drive credentials for indexing."""
        creds = self.get_drive_credentials()
        return creds is not None and creds.valid
