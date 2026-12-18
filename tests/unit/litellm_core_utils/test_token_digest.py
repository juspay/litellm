from typing import Final

import pytest

from litellm.litellm_core_utils.token_digest import token_digest

_PEPPER: Final = "fork-pepper-for-tests"
# What the fork's token_hash_utils.hash_token (fork head 59ff5b7ca3) returned with LITELLM_SALT_KEY=_PEPPER.
_FORK_DIGEST: Final = "25973a8d5855590da96ee39a9be5aa6e91be93072f25f999a495997fb895ab59"
_SHA256: Final = "f393cd8b654baaa3028cd002c5ea4414e557ecc5b3d499c189664e8afe82c501"


@pytest.mark.parametrize(
    ("peppered", "salt_key", "expected"),
    [
        (None, _PEPPER, _SHA256),
        ("true", None, _SHA256),
        ("true", "", _SHA256),
        ("false", _PEPPER, _SHA256),
        (" TRUE ", _PEPPER, _FORK_DIGEST),
        ("1", _PEPPER, _FORK_DIGEST),
    ],
)
def test_keys_are_digested_as_the_fork_did_only_when_peppered_digests_are_on(
    monkeypatch: pytest.MonkeyPatch, peppered: str | None, salt_key: str | None, expected: str
) -> None:
    for name, value in (("LITELLM_PEPPERED_TOKEN_DIGESTS", peppered), ("LITELLM_SALT_KEY", salt_key)):
        if value is None:
            monkeypatch.delenv(name, raising=False)
        else:
            monkeypatch.setenv(name, value)

    assert token_digest("sk-a1b2c3d4") == expected
