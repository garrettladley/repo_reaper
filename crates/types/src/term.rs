#[derive(
    Hash, Eq, PartialEq, Ord, PartialOrd, Debug, Clone, serde::Serialize, serde::Deserialize,
)]
pub struct Term(pub String);

impl std::borrow::Borrow<str> for Term {
    fn borrow(&self) -> &str {
        &self.0
    }
}
