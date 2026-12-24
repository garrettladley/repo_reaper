use crate::{DocumentField, FileType};

#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct ByteSpan {
    pub start: usize,
    pub end: usize,
}

#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct DocumentFeature {
    pub field: DocumentField,
    pub text: String,
    pub span: Option<ByteSpan>,
}

#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct DocumentFeatures {
    pub file_type: FileType,
    features: Vec<DocumentFeature>,
}

impl DocumentFeatures {
    pub fn new(file_type: FileType, features: Vec<DocumentFeature>) -> Self {
        Self {
            file_type,
            features,
        }
    }

    pub fn features(&self) -> &[DocumentFeature] {
        &self.features
    }

    pub fn into_features(self) -> Vec<DocumentFeature> {
        self.features
    }
}

#[cfg(test)]
mod tests {
    use super::{ByteSpan, DocumentFeature, DocumentFeatures};
    use crate::{DocumentField, FileType};

    #[test]
    fn document_features_round_trip_through_json() {
        let features = DocumentFeatures::new(
            FileType::Rust,
            vec![DocumentFeature {
                field: DocumentField::Symbol,
                text: "score_bm25".to_string(),
                span: Some(ByteSpan { start: 3, end: 13 }),
            }],
        );

        let encoded = serde_json::to_string(&features).unwrap();
        let decoded: DocumentFeatures = serde_json::from_str(&encoded).unwrap();

        assert_eq!(decoded, features);
    }
}
