use crate::handles::ShaderModuleId;
use crate::types::TextureFormat;

/// Per-attribute scalar/vector encoding in a vertex buffer.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum VertexFormat {
    Float32,
    Float32x2,
    Float32x3,
    Float32x4,
    Uint32,
    Uint32x2,
    Uint32x4,
    Unorm8x4,
}

/// Rate at which a vertex buffer stream advances.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum VertexStepMode {
    #[default]
    Vertex,
    Instance,
}

/// Single shader input attribute sourced from a vertex buffer binding.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct VertexAttributeDesc {
    pub location: u32,
    pub format: VertexFormat,
    pub offset: u32,
}

/// Layout of one vertex buffer stream bound at `slot`.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct VertexBufferLayoutDesc {
    pub slot: u32,
    pub stride: u32,
    pub step_mode: VertexStepMode,
    pub attributes: Vec<VertexAttributeDesc>,
}

/// Primitive assembly topology.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum PrimitiveTopology {
    #[default]
    TriangleList,
    TriangleStrip,
    LineList,
    PointList,
}

/// Face culling mode during rasterization.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum CullMode {
    None,
    Front,
    #[default]
    Back,
}

/// Triangle winding order considered front-facing.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum FrontFace {
    #[default]
    CounterClockwise,
    Clockwise,
}

/// Polygon rasterization fill mode.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum PolygonMode {
    #[default]
    Fill,
    Line,
}

/// Depth/stencil comparison operator.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum CompareOp {
    Never,
    #[default]
    Less,
    Equal,
    LessOrEqual,
    Greater,
    NotEqual,
    GreaterOrEqual,
    Always,
}

/// Depth attachment format and depth-testing configuration.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct DepthStencilStateDesc {
    pub format: TextureFormat,
    pub depth_test_enable: bool,
    pub depth_write_enable: bool,
    pub depth_compare_op: CompareOp,
}

impl DepthStencilStateDesc {
    /// Standard depth test + write (`CompareOp::Less`).
    #[must_use]
    pub const fn standard_depth(format: TextureFormat) -> Self {
        Self {
            format,
            depth_test_enable: true,
            depth_write_enable: true,
            depth_compare_op: CompareOp::Less,
        }
    }

    /// Reverse-Z depth test + write (`CompareOp::Greater`).
    #[must_use]
    pub const fn reverse_z(format: TextureFormat) -> Self {
        Self {
            format,
            depth_test_enable: true,
            depth_write_enable: true,
            depth_compare_op: CompareOp::Greater,
        }
    }
}

/// Color/alpha blend multiplier.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum BlendFactor {
    Zero,
    One,
    SrcColor,
    OneMinusSrcColor,
    DstColor,
    OneMinusDstColor,
    SrcAlpha,
    OneMinusSrcAlpha,
    DstAlpha,
    OneMinusDstAlpha,
}

/// Color/alpha blend arithmetic operation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum BlendOp {
    #[default]
    Add,
    Subtract,
    ReverseSubtract,
    Min,
    Max,
}

/// Per-attachment alpha/color blending equations.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct ColorBlendState {
    pub src_color: BlendFactor,
    pub dst_color: BlendFactor,
    pub color_op: BlendOp,
    pub src_alpha: BlendFactor,
    pub dst_alpha: BlendFactor,
    pub alpha_op: BlendOp,
}

impl ColorBlendState {
    /// Standard non-premultiplied alpha blending.
    #[must_use]
    pub const fn alpha_blend() -> Self {
        Self {
            src_color: BlendFactor::SrcAlpha,
            dst_color: BlendFactor::OneMinusSrcAlpha,
            color_op: BlendOp::Add,
            src_alpha: BlendFactor::One,
            dst_alpha: BlendFactor::OneMinusSrcAlpha,
            alpha_op: BlendOp::Add,
        }
    }
}

/// Color attachment format paired with its optional blend state.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct ColorTargetState {
    pub format: TextureFormat,
    pub blend: Option<ColorBlendState>,
}

impl ColorTargetState {
    /// Opaque color target (blending disabled).
    #[must_use]
    pub const fn opaque(format: TextureFormat) -> Self {
        Self {
            format,
            blend: None,
        }
    }

    /// Alpha-blended color target.
    #[must_use]
    pub const fn alpha_blended(format: TextureFormat) -> Self {
        Self {
            format,
            blend: Some(ColorBlendState::alpha_blend()),
        }
    }
}

/// Descriptor for creating a backend-native graphics pipeline state object (PSO).
///
/// Viewport and scissor rectangles are always dynamic state supplied inside the render pass.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GraphicsPipelineDesc {
    pub label: Option<String>,
    pub vertex_shader: ShaderModuleId,
    pub fragment_shader: Option<ShaderModuleId>,
    pub vertex_buffers: Vec<VertexBufferLayoutDesc>,
    pub topology: PrimitiveTopology,
    pub cull_mode: CullMode,
    pub front_face: FrontFace,
    pub polygon_mode: PolygonMode,
    pub depth_stencil: Option<DepthStencilStateDesc>,
    pub color_targets: Vec<ColorTargetState>,
    /// Size of inline push constants in bytes (must be a multiple of 4 and `<= MAX_PUSH_CONSTANT_BYTES`).
    pub push_constant_bytes: u32,
}

impl GraphicsPipelineDesc {
    /// Creates a `GraphicsPipelineDesc` with standard opaque rasterization defaults.
    #[must_use]
    pub fn new(vertex_shader: ShaderModuleId) -> Self {
        Self {
            label: None,
            vertex_shader,
            fragment_shader: None,
            vertex_buffers: Vec::new(),
            topology: PrimitiveTopology::TriangleList,
            cull_mode: CullMode::Back,
            front_face: FrontFace::CounterClockwise,
            polygon_mode: PolygonMode::Fill,
            depth_stencil: None,
            color_targets: Vec::new(),
            push_constant_bytes: 0,
        }
    }
}

/// Descriptor for creating a backend-native compute pipeline state object (PSO).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ComputePipelineDesc {
    pub label: Option<String>,
    pub compute_shader: ShaderModuleId,
    /// Size of inline push constants in bytes (must be a multiple of 4 and `<= MAX_PUSH_CONSTANT_BYTES`).
    pub push_constant_bytes: u32,
}

impl ComputePipelineDesc {
    /// Creates a `ComputePipelineDesc` with no push constants.
    #[must_use]
    pub fn new(compute_shader: ShaderModuleId) -> Self {
        Self {
            label: None,
            compute_shader,
            push_constant_bytes: 0,
        }
    }

    #[must_use]
    pub fn with_label(mut self, label: impl Into<String>) -> Self {
        self.label = Some(label.into());
        self
    }

    #[must_use]
    pub const fn with_push_constants(mut self, push_constant_bytes: u32) -> Self {
        self.push_constant_bytes = push_constant_bytes;
        self
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pipeline_desc_defaults_and_helpers() {
        let vs = ShaderModuleId::new(0, 1);
        let desc = GraphicsPipelineDesc::new(vs);
        assert_eq!(desc.vertex_shader, vs);
        assert_eq!(desc.fragment_shader, None);
        assert_eq!(desc.topology, PrimitiveTopology::TriangleList);
        assert_eq!(desc.cull_mode, CullMode::Back);
        assert_eq!(desc.front_face, FrontFace::CounterClockwise);
        assert_eq!(desc.polygon_mode, PolygonMode::Fill);
        assert_eq!(desc.push_constant_bytes, 0);

        let depth = DepthStencilStateDesc::standard_depth(TextureFormat::Depth32Float);
        assert!(depth.depth_test_enable && depth.depth_write_enable);
        assert_eq!(depth.depth_compare_op, CompareOp::Less);

        let opaque = ColorTargetState::opaque(TextureFormat::Bgra8UnormSrgb);
        assert!(opaque.blend.is_none());

        let blended = ColorTargetState::alpha_blended(TextureFormat::Rgba8Unorm);
        assert_eq!(blended.blend, Some(ColorBlendState::alpha_blend()));
    }
}
