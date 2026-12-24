//! The public wire format always contains both the rows and the path map.
//! Derive the map from the rows so ordered registries need no extra allocation.

use std::{collections::HashMap, path::PathBuf};

use repo_reaper_types::DocId;
use serde::{Deserialize, Deserializer, Serialize, Serializer, de::Error};

use super::{DocumentRegistry, Rows};

#[derive(Serialize, Deserialize)]
#[serde(rename = "DocumentRegistry")]
struct Record<D, P> {
    documents: D,
    path_to_id: P,
    next_id: u32,
    total_token_length: u64,
}

struct Paths<'a>(&'a Rows);

impl Serialize for Paths<'_> {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        serializer.collect_map(self.0.values().map(|row| (&row.path, row.id)))
    }
}

impl Serialize for DocumentRegistry {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        Record {
            documents: &self.documents,
            path_to_id: Paths(&self.documents),
            next_id: self.next_id,
            total_token_length: self.total_token_length,
        }
        .serialize(serializer)
    }
}

impl<'de> Deserialize<'de> for DocumentRegistry {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let record = Record::<Rows, HashMap<PathBuf, DocId>>::deserialize(deserializer)?;
        let mut total = 0u64;
        let mut previous = None;
        let mut sorted = true;
        for row in record.documents.values() {
            if row.id.as_u32() >= record.next_id
                || record.path_to_id.get(&row.path) != Some(&row.id)
            {
                return Err(D::Error::custom("inconsistent document path or ID"));
            }
            total = total
                .checked_add(row.token_length as u64)
                .ok_or_else(|| D::Error::custom("token total overflow"))?;
            sorted &= previous.is_none_or(|path| path < &row.path);
            previous = Some(&row.path);
        }
        if record.path_to_id.len() != record.documents.len() || total != record.total_token_length {
            return Err(D::Error::custom("inconsistent document counts"));
        }
        Ok(Self {
            documents: record.documents,
            path_to_id: if sorted {
                HashMap::new()
            } else {
                record.path_to_id
            },
            next_id: record.next_id,
            total_token_length: total,
            field_averages: Default::default(),
        })
    }
}
