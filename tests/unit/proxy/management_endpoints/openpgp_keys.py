"""A real OpenPGP key pair, as a service-account requester would export one, built with pgpy."""

from dataclasses import dataclass
from typing import Final

import pgpy  # pyright: ignore[reportMissingTypeStubs]  # pgpy ships no type information
from pgpy.constants import (  # pyright: ignore[reportMissingTypeStubs]  # pgpy ships no type information
    CompressionAlgorithm,
    HashAlgorithm,
    KeyFlags,
    PubKeyAlgorithm,
    SymmetricKeyAlgorithm,
)


@dataclass(frozen=True)
class OpenPgpKeyPair:
    public: str
    private: str

    def decrypt(self, armored_message: str) -> str:
        private_key, _ = pgpy.PGPKey.from_blob(self.private)  # pyright: ignore[reportUnknownMemberType,reportUnknownVariableType,reportGeneralTypeIssues]  # pgpy is untyped and its from_blob returns (key, subkeys)
        message: Final = pgpy.PGPMessage.from_blob(armored_message)  # pyright: ignore[reportUnknownMemberType,reportUnknownVariableType]  # pgpy ships no type information
        return str(private_key.decrypt(message).message)  # pyright: ignore[reportUnknownMemberType,reportUnknownArgumentType]  # pgpy ships no type information


def new_key_pair() -> OpenPgpKeyPair:
    key: Final = pgpy.PGPKey.new(PubKeyAlgorithm.RSAEncryptOrSign, 2048)  # pyright: ignore[reportUnknownMemberType,reportUnknownVariableType]  # pgpy ships no type information
    key.add_uid(  # pyright: ignore[reportUnknownMemberType]  # pgpy ships no type information
        pgpy.PGPUID.new("Service account requester", email="requester@example.com"),  # pyright: ignore[reportUnknownMemberType]  # pgpy ships no type information
        usage={KeyFlags.EncryptCommunications, KeyFlags.EncryptStorage, KeyFlags.Sign},
        hashes=[HashAlgorithm.SHA256],
        ciphers=[SymmetricKeyAlgorithm.AES256],
        compression=[CompressionAlgorithm.Uncompressed],
    )
    return OpenPgpKeyPair(public=str(key.pubkey), private=str(key))  # pyright: ignore[reportUnknownMemberType,reportUnknownArgumentType]  # pgpy ships no type information
