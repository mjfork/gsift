"""Permission filtering for search results.

Matches user identity against indexed permissions.
Per CONTEXT.md: uses indexed permissions (fast, can be stale),
no live API verification, skips group membership expansion.
"""

import hashlib
from typing import Optional


def can_access_file(
    user_email: str,
    user_domain: Optional[str],
    permissions: list[dict],
) -> bool:
    """Check if user can access file based on indexed permissions.

    Matches against:
    - User's email address (type="user")
    - User's domain (type="domain") for Workspace users
    - Anyone shares (type="anyone")

    Does NOT expand groups (deferred per CONTEXT.md).

    Args:
        user_email: Authenticated user's email (lowercase for comparison)
        user_domain: User's email domain (e.g., "company.com"), or None
        permissions: List of permission dicts from indexed data

    Returns:
        True if user has access, False otherwise

    Examples:
        >>> perms = [{"type": "user", "email_address": "alice@test.com", "role": "reader"}]
        >>> can_access_file("alice@test.com", "test.com", perms)
        True

        >>> perms = [{"type": "domain", "domain": "company.com", "role": "reader"}]
        >>> can_access_file("bob@company.com", "company.com", perms)
        True
    """
    user_email_lower = user_email.lower()

    for perm in permissions:
        perm_type = perm.get("type")

        # Anyone with link
        if perm_type == "anyone":
            return True

        # Domain permission (e.g., "Anyone at company.com")
        if perm_type == "domain" and user_domain:
            perm_domain = perm.get("domain", "")
            if perm_domain.lower() == user_domain.lower():
                return True

        # User-specific permission
        if perm_type == "user":
            perm_email = perm.get("email_address", "")
            if perm_email.lower() == user_email_lower:
                return True

    return False


def build_permission_metadata(permissions: list[dict]) -> dict:
    """Build ChromaDB-compatible permission metadata from a permission list.

    ChromaDB metadata values are scalar-only; lists are encoded as
    comma-delimited strings with leading/trailing comma sentinels so that
    substring matching (``$contains``) is unambiguous.

    Encoding rules:
    - ``allowed_everyone``: ``True`` if any permission has type "anyone".
    - ``allowed_domains``: ``",example.com,corp.com,"`` — empty string ``""``
      when no domain permissions exist (never ``None``; absent keys break
      ChromaDB where-clause matching on un-migrated docs).
    - ``allowed_users``: ``",alice@ex.com,bob@ex.com,"`` — same convention.
    - ``perm_metadata_version``: ``1`` for every freshly computed entry.

    Args:
        permissions: List of permission dicts with keys ``type``,
            ``email_address``, ``domain`` (as returned by
            ``get_file_with_permissions()``).

    Returns:
        Dict safe for storage as ChromaDB document metadata.
    """
    allowed_everyone = False
    domains: list[str] = []
    users: list[str] = []

    for perm in permissions:
        ptype = perm.get("type")
        if ptype == "anyone":
            allowed_everyone = True
        elif ptype == "domain":
            d = (perm.get("domain") or "").strip().lower()
            if d and d not in domains:
                domains.append(d)
        elif ptype == "user":
            e = (perm.get("email_address") or "").strip().lower()
            if e and e not in users:
                users.append(e)

    allowed_domains = ("," + ",".join(sorted(domains)) + ",") if domains else ""
    allowed_users = ("," + ",".join(sorted(users)) + ",") if users else ""

    return {
        "allowed_everyone": allowed_everyone,
        "allowed_domains": allowed_domains,
        "allowed_users": allowed_users,
        "perm_metadata_version": 1,
    }


def compute_perm_hash(permissions: list[dict]) -> str:
    """Compute a stable SHA256 hash of a permission set.

    Used to detect permission-only changes that require re-embedding
    (the content hash is blind to permission changes).  Sorts entries
    deterministically before hashing so order is irrelevant.

    Args:
        permissions: List of permission dicts (same format as
            ``build_permission_metadata``).

    Returns:
        64-character hex digest.
    """
    parts: list[str] = []
    for p in permissions:
        ptype = p.get("type", "")
        if ptype == "anyone":
            parts.append("anyone")
        elif ptype == "domain":
            parts.append(f"domain:{(p.get('domain') or '').lower()}")
        elif ptype == "user":
            parts.append(f"user:{(p.get('email_address') or '').lower()}")
    key = "|".join(sorted(parts))
    return hashlib.sha256(key.encode("utf-8")).hexdigest()


def extract_user_domain(email: str) -> Optional[str]:
    """Extract domain from email address.

    Args:
        email: Email address

    Returns:
        Domain part (after @), or None if invalid email
    """
    if "@" in email:
        return email.split("@")[1].lower()
    return None
