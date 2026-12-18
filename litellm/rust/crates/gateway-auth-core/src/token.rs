use std::fmt;

use aws_lc_rs::{
    digest::{SHA256, digest},
    hmac,
};
use litellm_secret_value::SecretValue;
use subtle::ConstantTimeEq;

use crate::authn::jwt::is_jwt;

const VIRTUAL_KEY_PREFIX: &str = "sk-";

/// The credential a request presents.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Token(SecretValue);

impl Token {
    pub fn new(value: impl Into<SecretValue>) -> Self {
        Self(value.into())
    }

    /// The token main reports for a key a JWT mapped to, which is the hash the key stores.
    pub(crate) fn from_stored(hash: &KeyHash) -> Self {
        Self::new(hash.as_str())
    }

    pub fn expose(&self) -> &str {
        self.0.expose()
    }

    pub fn is_empty(&self) -> bool {
        self.expose().is_empty()
    }

    pub fn is_virtual_key(&self) -> bool {
        self.expose().starts_with(VIRTUAL_KEY_PREFIX)
    }

    pub fn is_jwt(&self) -> bool {
        is_jwt(self.expose())
    }

    pub fn hash(&self) -> KeyHash {
        KeyHash(hex::encode(digest(&SHA256, self.expose().as_bytes())))
    }

    /// The hash the key is stored under in a proxy that uses `digest`.
    pub fn hash_with(&self, digest: &TokenDigest) -> KeyHash {
        match digest {
            TokenDigest::Sha256 => self.hash(),
            TokenDigest::Peppered { pepper, .. } => {
                let key = hmac::Key::new(hmac::HMAC_SHA256, pepper.expose().as_bytes());
                KeyHash(hex::encode(hmac::sign(&key, self.expose().as_bytes())))
            }
        }
    }

    pub(crate) fn masked(&self) -> String {
        let chars: Vec<char> = self.expose().chars().collect();
        if chars.len() <= 8 {
            return "****".to_owned();
        }
        let first: String = chars[..4].iter().collect();
        let last: String = chars[chars.len() - 4..].iter().collect();
        format!("{first}****{last}")
    }
}

#[derive(Clone, Debug)]
pub struct MasterKey(SecretValue);

impl MasterKey {
    pub fn new(value: impl Into<SecretValue>) -> Self {
        Self(value.into())
    }

    /// `secrets.compare_digest`, which raises on non-ASCII text, and the proxy reads that as no match.
    pub fn matches(&self, token: &Token) -> bool {
        let (token, master_key) = (token.expose(), self.0.expose());
        token.is_ascii()
            && master_key.is_ascii()
            && bool::from(token.as_bytes().ct_eq(master_key.as_bytes()))
    }
}

const PEPPERED_DIGESTS_ENV: &str = "LITELLM_PEPPERED_TOKEN_DIGESTS";
const LEGACY_DIGESTS_ENV: &str = "LITELLM_ALLOW_LEGACY_TOKEN_DIGESTS";
const SALT_KEY_ENV: &str = "LITELLM_SALT_KEY";

/// How a virtual key is digested before it is stored or looked up. The fork this proxy replaces
/// stored HMAC-SHA256 digests keyed with `LITELLM_SALT_KEY`; `LITELLM_PEPPERED_TOKEN_DIGESTS`
/// keeps reading and writing those, and `LITELLM_ALLOW_LEGACY_TOKEN_DIGESTS` also accepts keys
/// stored before the fork turned the pepper on.
#[derive(Clone, Debug, Default, PartialEq)]
pub enum TokenDigest {
    #[default]
    Sha256,
    Peppered {
        pepper: SecretValue,
        accept_sha256: bool,
    },
}

impl TokenDigest {
    pub fn from_env(env: &dyn Fn(&str) -> Option<String>) -> Self {
        let enabled = |name: &str| {
            env(name).is_some_and(|value| {
                matches!(value.trim().to_ascii_lowercase().as_str(), "1" | "true")
            })
        };
        match env(SALT_KEY_ENV).filter(|pepper| !pepper.is_empty()) {
            Some(pepper) if enabled(PEPPERED_DIGESTS_ENV) => Self::Peppered {
                pepper: SecretValue::from(pepper),
                accept_sha256: enabled(LEGACY_DIGESTS_ENV),
            },
            _ => Self::Sha256,
        }
    }

    /// The other hash a key may be stored under, tried when the first finds nothing.
    pub fn fallback(&self, token: &Token) -> Option<KeyHash> {
        match self {
            Self::Peppered {
                accept_sha256: true,
                ..
            } => Some(token.hash()),
            _ => None,
        }
    }
}

/// The SHA-256 a key is stored and cached under.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct KeyHash(String);

impl KeyHash {
    pub fn new(value: impl Into<String>) -> Self {
        Self(value.into())
    }

    pub fn as_str(&self) -> &str {
        &self.0
    }
}

impl fmt::Display for KeyHash {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(&self.0)
    }
}

/// The token the proxy names in an error: the presented one, or its hash once the key was read
/// from the database.
#[derive(Clone, Copy)]
pub(crate) enum Shown<'a> {
    Presented(&'a Token),
    Stored(&'a KeyHash),
}

impl Shown<'_> {
    /// `abbreviate_api_key`
    pub(crate) fn abbreviated(self, min_custom_key_length: usize) -> String {
        let text = match self {
            Self::Presented(token) => token.expose(),
            Self::Stored(hash) => hash.as_str(),
        };
        let chars: Vec<char> = text.chars().collect();
        if chars.len() < min_custom_key_length {
            return "sk-...".to_owned();
        }
        let last: String = chars[chars.len().saturating_sub(4)..].iter().collect();
        format!("sk-...{last}")
    }
}

#[cfg(test)]
mod tests {
    use rstest::rstest;

    use super::*;

    const MASTER: &str = "sk-master";

    #[rstest]
    #[case::fips_180_2_abc(
        "abc",
        "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
    )]
    #[case::virtual_key(
        "sk-a1b2c3d4",
        "f393cd8b654baaa3028cd002c5ea4414e557ecc5b3d499c189664e8afe82c501"
    )]
    #[case::utf8(
        "sk-ü-ключ",
        "8e1d3098ad382cd3a697ee19302f4d163fbadf6232b198b9625e4401b265efc1"
    )]
    #[case::empty("", "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855")]
    #[case::several_blocks_and_a_leading_zero_byte(
        &format!("sk-{}", "a".repeat(200)),
        "00fed7a1efaa37d6fdfb785d1a80ccf4b8111a872d213216a1dd1eff73e0bbb6"
    )]
    fn hashes_as_python_hash_token(#[case] token: &str, #[case] expected: &str) {
        assert_eq!(Token::new(token).hash().as_str(), expected);
    }

    #[rstest]
    #[case::equal(MASTER, MASTER, true)]
    #[case::different("sk-other", MASTER, false)]
    #[case::prefix("sk-mast", MASTER, false)]
    #[case::non_ascii_never_matches("sk-ü", "sk-ü", false)]
    fn master_key_comparison(#[case] token: &str, #[case] master: &str, #[case] expected: bool) {
        assert_eq!(MasterKey::new(master).matches(&Token::new(token)), expected);
    }

    #[rstest]
    #[case::token(format!("{:?}", Token::new("credential-value")))]
    #[case::master_key(format!("{:?}", MasterKey::new("credential-value")))]
    fn debug_redacts_plaintext(#[case] debug: String) {
        assert!(!debug.contains("credential-value"), "{debug}");
        assert!(debug.contains("[REDACTED]"), "{debug}");
    }

    #[rstest]
    #[case::short_key_is_hidden("sk-1", 16, "sk-...")]
    #[case::long_key_shows_its_last_four("sk-0987654321abcdef", 16, "sk-...cdef")]
    fn expired_key_names_only_the_tail(
        #[case] token: &str,
        #[case] min_custom_key_length: usize,
        #[case] expected: &str,
    ) {
        assert_eq!(
            Shown::Presented(&Token::new(token)).abbreviated(min_custom_key_length),
            expected
        );
    }

    const PEPPER: &str = "fork-pepper-for-tests";

    fn env_of(vars: &'static [(&'static str, &'static str)]) -> impl Fn(&str) -> Option<String> {
        move |name| {
            vars.iter()
                .find(|(key, _)| *key == name)
                .map(|(_, value)| (*value).to_owned())
        }
    }

    fn peppered(accept_sha256: bool) -> TokenDigest {
        TokenDigest::Peppered {
            pepper: SecretValue::from(PEPPER.to_owned()),
            accept_sha256,
        }
    }

    /// Digests the fork's `token_hash_utils.hash_token` returned with `LITELLM_SALT_KEY=PEPPER`.
    #[rstest]
    #[case::virtual_key(
        "sk-a1b2c3d4",
        "25973a8d5855590da96ee39a9be5aa6e91be93072f25f999a495997fb895ab59"
    )]
    #[case::master_key(
        "sk-master",
        "9ac53740f4c122ee4b37a7ae035fbd1a08c4a773a6931301e89d33d62eaae33d"
    )]
    fn peppered_hash_matches_the_fork(#[case] token: &str, #[case] expected: &str) {
        assert_eq!(
            Token::new(token).hash_with(&peppered(false)).as_str(),
            expected
        );
    }

    #[test]
    fn sha256_digest_is_the_plain_hash() {
        let token = Token::new("sk-a1b2c3d4");
        assert_eq!(token.hash_with(&TokenDigest::Sha256), token.hash());
    }

    #[rstest]
    #[case::off_by_default(&[("LITELLM_SALT_KEY", PEPPER)], TokenDigest::Sha256)]
    #[case::needs_the_salt_key(&[("LITELLM_PEPPERED_TOKEN_DIGESTS", "true")], TokenDigest::Sha256)]
    #[case::empty_salt_key(
        &[("LITELLM_PEPPERED_TOKEN_DIGESTS", "1"), ("LITELLM_SALT_KEY", "")],
        TokenDigest::Sha256
    )]
    #[case::on(
        &[("LITELLM_PEPPERED_TOKEN_DIGESTS", " TRUE "), ("LITELLM_SALT_KEY", PEPPER)],
        peppered(false)
    )]
    #[case::with_legacy(
        &[
            ("LITELLM_PEPPERED_TOKEN_DIGESTS", "1"),
            ("LITELLM_SALT_KEY", PEPPER),
            ("LITELLM_ALLOW_LEGACY_TOKEN_DIGESTS", "true"),
        ],
        peppered(true)
    )]
    #[case::legacy_flag_other_value(
        &[
            ("LITELLM_PEPPERED_TOKEN_DIGESTS", "1"),
            ("LITELLM_SALT_KEY", PEPPER),
            ("LITELLM_ALLOW_LEGACY_TOKEN_DIGESTS", "no"),
        ],
        peppered(false)
    )]
    fn digest_from_env(
        #[case] vars: &'static [(&'static str, &'static str)],
        #[case] expected: TokenDigest,
    ) {
        assert_eq!(TokenDigest::from_env(&env_of(vars)), expected);
    }

    #[rstest]
    #[case::plain(TokenDigest::Sha256, false)]
    #[case::peppered_only(peppered(false), false)]
    #[case::peppered_with_legacy(peppered(true), true)]
    fn only_a_legacy_accepting_digest_falls_back_to_sha256(
        #[case] digest: TokenDigest,
        #[case] falls_back: bool,
    ) {
        let token = Token::new("sk-a1b2c3d4");
        assert_eq!(digest.fallback(&token), falls_back.then(|| token.hash()));
    }
}
