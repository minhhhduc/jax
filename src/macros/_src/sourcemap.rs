//! Function-like macro forwards for the bounded SourceMap APIs.

#[allow(non_snake_case)]
pub mod SourceMap {
    pub use crate::{source_map_from_json as from_json, source_map_to_json as to_json};
}

pub use crate::{
    SourceMap, decode_segment, decode_vlq, deserialize_mappings, encode_segment, encode_vlq,
    serialize_mappings, source_map_from_json, source_map_to_json,
};
