use serde::{Deserialize, Deserializer, de::Error};

use crate::PositionList;

impl<'de> Deserialize<'de> for PositionList {
    fn deserialize<D: Deserializer<'de>>(reader: D) -> Result<Self, D::Error> {
        #[derive(Deserialize)]
        struct Encoded {
            first: u32,
            gaps: Vec<u32>,
        }
        let Encoded { first, gaps } = Encoded::deserialize(reader)?;
        let last = gaps
            .iter()
            .try_fold(first, |pos, &gap| pos.checked_add(gap))
            .ok_or_else(|| D::Error::custom("position exceeds u32"))?;
        Ok(Self { first, last, gaps })
    }
}
