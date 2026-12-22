//! Contract descriptors for the Mosaic GPU MLIR extension.

use crate::mlir::{
    ArrayAttr, Attribute, Context, DenseI32ArrayAttr, DenseI64ArrayAttr, Module, Type, TypeId,
};

pub fn register_dialect(_context: &Context, _load: bool) {}

pub fn register_inliner_extensions(_context: &Context) {}

#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct DumpOptions {
    pub constraint_system: bool,
    pub mlir_passes: bool,
    pub ptx: bool,
    pub ptxas: bool,
    pub resources: bool,
    pub sass: bool,
    pub sass_ctrl: bool,
    pub dump_path: String,
    pub module_basename: String,
}

pub fn get_or_set_dump_options(_module: &Module) -> DumpOptions {
    DumpOptions::default()
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct BarrierType {
    pub orders_tensor_core: bool,
    pub type_: Type,
}

impl BarrierType {
    pub const STATIC_TYPEID: TypeId = 1;

    pub fn new(cast_from_type: Type) -> Self {
        Self {
            orders_tensor_core: false,
            type_: cast_from_type,
        }
    }

    pub fn get(orders_tensor_core: bool, _ctx: Option<Context>) -> Self {
        Self {
            orders_tensor_core,
            type_: Type::new("!mosaic_gpu.barrier"),
        }
    }

    pub const fn typeid(&self) -> TypeId {
        Self::STATIC_TYPEID
    }
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct B6x16P32Type {
    pub element_type: Type,
    pub type_: Type,
}

impl B6x16P32Type {
    pub const STATIC_TYPEID: TypeId = 2;

    pub fn new(cast_from_type: Type) -> Self {
        Self {
            element_type: Type::default(),
            type_: cast_from_type,
        }
    }

    pub fn get(element_type: Type, _ctx: Option<Context>) -> Self {
        Self {
            type_: Type::new("!mosaic_gpu.b6x16_p32"),
            element_type,
        }
    }

    pub const fn typeid(&self) -> TypeId {
        Self::STATIC_TYPEID
    }
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct P2B6Type {
    pub element_type: Type,
    pub type_: Type,
}

impl P2B6Type {
    pub const STATIC_TYPEID: TypeId = 3;

    pub fn new(cast_from_type: Type) -> Self {
        Self {
            element_type: Type::default(),
            type_: cast_from_type,
        }
    }

    pub fn get(element_type: Type, _ctx: Option<Context>) -> Self {
        Self {
            type_: Type::new("!mosaic_gpu.p2b6"),
            element_type,
        }
    }

    pub const fn typeid(&self) -> TypeId {
        Self::STATIC_TYPEID
    }
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct TileTransformAttr {
    pub tiling: DenseI32ArrayAttr,
    pub type_: Type,
}

impl TileTransformAttr {
    pub const STATIC_TYPEID: TypeId = 4;

    pub fn get(tiling: DenseI32ArrayAttr, _ctx: Option<Context>) -> Self {
        Self {
            tiling,
            type_: Type::new("!mosaic_gpu.tile_transform"),
        }
    }

    pub const fn typeid(&self) -> TypeId {
        Self::STATIC_TYPEID
    }
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct SwizzleTransformAttr {
    pub swizzle: i32,
    pub type_: Type,
}

impl SwizzleTransformAttr {
    pub const STATIC_TYPEID: TypeId = 5;

    pub fn get(swizzle: i32, _ctx: Option<Context>) -> Self {
        Self {
            swizzle,
            type_: Type::new("!mosaic_gpu.swizzle_transform"),
        }
    }

    pub const fn typeid(&self) -> TypeId {
        Self::STATIC_TYPEID
    }
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct WGSplatFragLayoutAttr {
    pub shape: DenseI64ArrayAttr,
    pub type_: Type,
}

impl WGSplatFragLayoutAttr {
    pub const STATIC_TYPEID: TypeId = 6;

    pub fn get(shape: DenseI64ArrayAttr, _ctx: Option<Context>) -> Self {
        Self {
            shape,
            type_: Type::new("!mosaic_gpu.wg_splat_frag_layout"),
        }
    }

    pub const fn typeid(&self) -> TypeId {
        Self::STATIC_TYPEID
    }
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct WGStridedFragLayoutAttr {
    pub shape: DenseI64ArrayAttr,
    pub vector_size: i32,
    pub type_: Type,
}

impl WGStridedFragLayoutAttr {
    pub const STATIC_TYPEID: TypeId = 7;

    pub fn get(shape: DenseI64ArrayAttr, vector_size: i32, _ctx: Option<Context>) -> Self {
        Self {
            shape,
            vector_size,
            type_: Type::new("!mosaic_gpu.wg_strided_frag_layout"),
        }
    }

    pub const fn typeid(&self) -> TypeId {
        Self::STATIC_TYPEID
    }
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ReplicatedAttr {
    pub times: i32,
    pub type_: Type,
}

impl ReplicatedAttr {
    pub const STATIC_TYPEID: TypeId = 8;

    pub fn get(times: i32, _ctx: Option<Context>) -> Self {
        Self {
            times,
            type_: Type::new("!mosaic_gpu.replicated"),
        }
    }

    pub const fn typeid(&self) -> TypeId {
        Self::STATIC_TYPEID
    }
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct TiledLayoutAttr {
    pub tiling: ArrayAttr,
    pub warp_dims: ArrayAttr,
    pub lane_dims: ArrayAttr,
    pub vector_dim: i32,
    pub type_: Type,
}

impl TiledLayoutAttr {
    pub const STATIC_TYPEID: TypeId = 9;

    pub fn get(
        tiling: ArrayAttr,
        warp_dims: ArrayAttr,
        lane_dims: ArrayAttr,
        vector_dim: i32,
        _ctx: Option<Context>,
    ) -> Self {
        Self {
            tiling,
            warp_dims,
            lane_dims,
            vector_dim,
            type_: Type::new("!mosaic_gpu.tiled_layout"),
        }
    }

    pub const fn typeid(&self) -> TypeId {
        Self::STATIC_TYPEID
    }
}

pub trait CopyPartitionAttrInterface {
    fn type_(&self) -> &Type;
    fn typeid(&self) -> TypeId;
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct CopyReplicatedAttr {
    pub type_: Type,
}

impl CopyPartitionAttrInterface for CopyReplicatedAttr {
    fn type_(&self) -> &Type {
        &self.type_
    }

    fn typeid(&self) -> TypeId {
        10
    }
}

impl CopyReplicatedAttr {
    pub fn get(_ctx: Option<Context>) -> Self {
        Self {
            type_: Type::new("!mosaic_gpu.copy_replicated"),
        }
    }
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct CopyPartitionedAttr {
    pub axis: i32,
    pub type_: Type,
}

impl CopyPartitionAttrInterface for CopyPartitionedAttr {
    fn type_(&self) -> &Type {
        &self.type_
    }

    fn typeid(&self) -> TypeId {
        11
    }
}

impl CopyPartitionedAttr {
    pub fn get(axis: i32, _ctx: Option<Context>) -> Self {
        Self {
            axis,
            type_: Type::new("!mosaic_gpu.copy_partitioned"),
        }
    }
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct SmemAllocAttr {
    pub alignment: Option<i32>,
    pub type_: Type,
}

impl SmemAllocAttr {
    pub const STATIC_TYPEID: TypeId = 12;

    pub fn get(alignment: Option<i32>, _ctx: Option<Context>) -> Self {
        Self {
            alignment,
            type_: Type::new("!mosaic_gpu.smem_alloc"),
        }
    }

    pub const fn typeid(&self) -> TypeId {
        Self::STATIC_TYPEID
    }
}

impl From<Attribute> for TileTransformAttr {
    fn from(attribute: Attribute) -> Self {
        Self {
            tiling: DenseI32ArrayAttr::default(),
            type_: Type::new(attribute.spelling),
        }
    }
}
