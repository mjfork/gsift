"""Tests for gsift.search.permission_filter."""

import pytest

from gsift.search.permission_filter import (
    build_permission_metadata,
    can_access_file,
    compute_perm_hash,
    extract_user_domain,
)


class TestCanAccessFile:
    def test_user_exact_match_grants_access(self):
        perms = [{"type": "user", "email_address": "alice@example.com", "role": "reader"}]
        assert can_access_file("alice@example.com", "example.com", perms) is True

    def test_user_no_match_denies_access(self):
        perms = [{"type": "user", "email_address": "bob@example.com", "role": "reader"}]
        assert can_access_file("alice@example.com", "example.com", perms) is False

    def test_user_match_is_case_insensitive(self):
        perms = [{"type": "user", "email_address": "Alice@Example.COM", "role": "reader"}]
        assert can_access_file("alice@example.com", "example.com", perms) is True

    def test_domain_match_grants_access(self):
        perms = [{"type": "domain", "domain": "company.com", "role": "reader"}]
        assert can_access_file("bob@company.com", "company.com", perms) is True

    def test_domain_mismatch_denies_access(self):
        perms = [{"type": "domain", "domain": "company.com", "role": "reader"}]
        assert can_access_file("bob@other.com", "other.com", perms) is False

    def test_domain_match_is_case_insensitive(self):
        perms = [{"type": "domain", "domain": "Company.COM", "role": "reader"}]
        assert can_access_file("bob@company.com", "company.com", perms) is True

    def test_anyone_grants_access_to_all(self):
        perms = [{"type": "anyone", "role": "reader"}]
        assert can_access_file("random@user.com", None, perms) is True

    def test_anyone_grants_access_without_domain(self):
        """'anyone' permission works even when user_domain is None."""
        perms = [{"type": "anyone", "role": "reader"}]
        assert can_access_file("someone@gmail.com", None, perms) is True

    def test_empty_permissions_denies_access(self):
        assert can_access_file("alice@example.com", "example.com", []) is False

    def test_domain_perm_without_user_domain_denies(self):
        """Domain permission should not match when user_domain is None."""
        perms = [{"type": "domain", "domain": "company.com", "role": "reader"}]
        assert can_access_file("bob@company.com", None, perms) is False

    def test_inherited_permission_grants_access(self):
        """Permissions inherited from parent folders should still grant access."""
        perms = [
            {
                "type": "user",
                "email_address": "alice@example.com",
                "role": "reader",
                "permissionDetails": [{"inherited": True, "inheritedFrom": "folder_id_abc"}],
            }
        ]
        assert can_access_file("alice@example.com", "example.com", perms) is True

    def test_expired_link_not_filtered_by_indexed_permissions(self):
        """can_access_file checks indexed data only — expiry is not enforced here.

        This is a known limitation: indexed permissions may include expired
        shares. The function returns True because expiry is not evaluated.
        """
        perms = [
            {
                "type": "user",
                "email_address": "alice@example.com",
                "role": "reader",
                "expirationTime": "2020-01-01T00:00:00Z",  # already expired
            }
        ]
        # Indexed data does not filter expiry — access is granted
        assert can_access_file("alice@example.com", "example.com", perms) is True

    def test_anyone_short_circuits_on_first_match(self):
        """Multiple perms — anyone perm first should short-circuit to True."""
        perms = [
            {"type": "anyone", "role": "reader"},
            {"type": "user", "email_address": "other@example.com", "role": "reader"},
        ]
        assert can_access_file("totally_different@user.com", None, perms) is True

    def test_multiple_perms_one_matches(self):
        """User should gain access if any perm matches."""
        perms = [
            {"type": "user", "email_address": "bob@example.com", "role": "reader"},
            {"type": "user", "email_address": "alice@example.com", "role": "reader"},
        ]
        assert can_access_file("alice@example.com", "example.com", perms) is True

    def test_unknown_permission_type_ignored(self):
        """Unrecognised permission types (e.g., 'group') are skipped."""
        perms = [{"type": "group", "email_address": "team@example.com", "role": "reader"}]
        assert can_access_file("alice@example.com", "example.com", perms) is False


class TestExtractUserDomain:
    def test_standard_email(self):
        assert extract_user_domain("alice@example.com") == "example.com"

    def test_domain_is_lowercased(self):
        assert extract_user_domain("alice@EXAMPLE.COM") == "example.com"

    def test_subdomain_preserved(self):
        assert extract_user_domain("user@mail.company.co.uk") == "mail.company.co.uk"

    def test_no_at_sign_returns_none(self):
        assert extract_user_domain("notanemail") is None

    def test_empty_string_returns_none(self):
        assert extract_user_domain("") is None

    def test_gmail_address(self):
        assert extract_user_domain("user@gmail.com") == "gmail.com"


class TestBuildPermissionMetadata:
    def test_anyone_sets_allowed_everyone(self):
        perms = [{"type": "anyone", "role": "reader"}]
        meta = build_permission_metadata(perms)
        assert meta["allowed_everyone"] is True
        assert meta["perm_metadata_version"] == 1

    def test_no_perms_returns_safe_defaults(self):
        meta = build_permission_metadata([])
        assert meta["allowed_everyone"] is False
        assert meta["allowed_domains"] == ""
        assert meta["allowed_users"] == ""
        assert meta["perm_metadata_version"] == 1

    def test_user_perm_encoded_with_sentinels(self):
        perms = [{"type": "user", "email_address": "Alice@Example.COM", "role": "reader"}]
        meta = build_permission_metadata(perms)
        assert meta["allowed_users"] == ",alice@example.com,"
        assert meta["allowed_domains"] == ""
        assert meta["allowed_everyone"] is False

    def test_domain_perm_encoded_with_sentinels(self):
        perms = [{"type": "domain", "domain": "Company.COM", "role": "reader"}]
        meta = build_permission_metadata(perms)
        assert meta["allowed_domains"] == ",company.com,"
        assert meta["allowed_users"] == ""

    def test_multiple_users_sorted_alphabetically(self):
        perms = [
            {"type": "user", "email_address": "zoe@corp.com", "role": "reader"},
            {"type": "user", "email_address": "alice@corp.com", "role": "reader"},
        ]
        meta = build_permission_metadata(perms)
        assert meta["allowed_users"] == ",alice@corp.com,zoe@corp.com,"

    def test_multiple_domains_sorted(self):
        perms = [
            {"type": "domain", "domain": "z.com", "role": "reader"},
            {"type": "domain", "domain": "a.com", "role": "reader"},
        ]
        meta = build_permission_metadata(perms)
        assert meta["allowed_domains"] == ",a.com,z.com,"

    def test_sentinel_prevents_substring_false_positive(self):
        """",malice@corp.com," should NOT match ",alice@corp.com," substring."""
        perms = [{"type": "user", "email_address": "alice@corp.com", "role": "reader"}]
        meta = build_permission_metadata(perms)
        # A naive $contains on "alice@corp.com" would match inside "malice@corp.com"
        # The sentinel prevents this: ",alice@corp.com," is distinct from ",malice@corp.com,"
        assert ",alice@corp.com," in meta["allowed_users"]
        assert ",malice@corp.com," not in meta["allowed_users"]

    def test_group_type_ignored(self):
        """Group permissions are not yet supported — they are silently skipped."""
        perms = [{"type": "group", "email_address": "team@corp.com", "role": "reader"}]
        meta = build_permission_metadata(perms)
        assert meta["allowed_users"] == ""
        assert meta["allowed_everyone"] is False

    def test_deduplicates_users(self):
        perms = [
            {"type": "user", "email_address": "alice@corp.com", "role": "owner"},
            {"type": "user", "email_address": "alice@corp.com", "role": "reader"},
        ]
        meta = build_permission_metadata(perms)
        assert meta["allowed_users"] == ",alice@corp.com,"

    def test_mixed_perms(self):
        perms = [
            {"type": "user", "email_address": "bob@corp.com", "role": "reader"},
            {"type": "domain", "domain": "corp.com", "role": "reader"},
            {"type": "anyone", "role": "reader"},
        ]
        meta = build_permission_metadata(perms)
        assert meta["allowed_everyone"] is True
        assert ",bob@corp.com," in meta["allowed_users"]
        assert ",corp.com," in meta["allowed_domains"]


class TestComputePermHash:
    def test_empty_perms_is_stable(self):
        h = compute_perm_hash([])
        assert len(h) == 64  # SHA256 hex digest
        assert h == compute_perm_hash([])

    def test_identical_perms_same_hash(self):
        perms = [{"type": "user", "email_address": "alice@corp.com", "role": "reader"}]
        assert compute_perm_hash(perms) == compute_perm_hash(perms)

    def test_order_independent(self):
        perms_a = [
            {"type": "user", "email_address": "alice@corp.com"},
            {"type": "user", "email_address": "bob@corp.com"},
        ]
        perms_b = [
            {"type": "user", "email_address": "bob@corp.com"},
            {"type": "user", "email_address": "alice@corp.com"},
        ]
        assert compute_perm_hash(perms_a) == compute_perm_hash(perms_b)

    def test_different_users_different_hash(self):
        perms_a = [{"type": "user", "email_address": "alice@corp.com"}]
        perms_b = [{"type": "user", "email_address": "bob@corp.com"}]
        assert compute_perm_hash(perms_a) != compute_perm_hash(perms_b)

    def test_adding_perm_changes_hash(self):
        base = [{"type": "user", "email_address": "alice@corp.com"}]
        extended = base + [{"type": "anyone", "role": "reader"}]
        assert compute_perm_hash(base) != compute_perm_hash(extended)

    def test_case_insensitive_email(self):
        perms_lower = [{"type": "user", "email_address": "alice@corp.com"}]
        perms_upper = [{"type": "user", "email_address": "ALICE@CORP.COM"}]
        assert compute_perm_hash(perms_lower) == compute_perm_hash(perms_upper)

    def test_anyone_vs_user_different_hash(self):
        perms_user = [{"type": "user", "email_address": "alice@corp.com"}]
        perms_anyone = [{"type": "anyone"}]
        assert compute_perm_hash(perms_user) != compute_perm_hash(perms_anyone)
