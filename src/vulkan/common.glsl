// All addresses are from buffers with VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT.
// Strides are in samples. The scalar layout matches the GPU plans in C++.
#extension GL_EXT_buffer_reference2 : require
#extension GL_EXT_buffer_reference_uvec2 : require
#extension GL_EXT_scalar_block_layout : require
#extension GL_EXT_shader_8bit_storage : require
#extension GL_EXT_shader_16bit_storage : require
#extension GL_EXT_shader_explicit_arithmetic_types_int8 : require
#extension GL_EXT_shader_explicit_arithmetic_types_int16 : require

struct ReduceRow { int start, taps; float weight[18]; };
struct ExpandRow { int start, mask, i; float weight[6], sum, fraction; };
struct BlurFilter { float w[31]; int first, last; };
struct BPAxis { int start, taps, offset; };
struct RawPlane { uvec2 address; int stride; };

layout(buffer_reference, scalar, buffer_reference_align=4) buffer F32 { float v[]; };
layout(buffer_reference, scalar, buffer_reference_align=4) buffer U32 { uint v[]; };
layout(buffer_reference, scalar, buffer_reference_align=2) buffer U16 { uint16_t v[]; };
layout(buffer_reference, scalar, buffer_reference_align=1) buffer U8 { uint8_t v[]; };
layout(buffer_reference, scalar, buffer_reference_align=4) readonly buffer ReduceTable { ReduceRow v[]; };
layout(buffer_reference, scalar, buffer_reference_align=4) readonly buffer ExpandTable { ExpandRow v[]; };
layout(buffer_reference, scalar, buffer_reference_align=4) readonly buffer BlurTable { BlurFilter v[]; };
layout(buffer_reference, scalar, buffer_reference_align=4) readonly buffer BPTable { BPAxis v[]; };
layout(buffer_reference, scalar, buffer_reference_align=8) readonly buffer FrameIO {
    RawPlane src[3], dst[3];
    // glslang 15 emits Aligned 4 on a 64-bit pointer load here. Pass
    // the address as two words, as for the input and output planes.
    uvec2 scratch;
};

const uint SPARSE = 1u, ADAPTIVE = 2u, FRAME_GATE = 4u, SOFT_GATE = 8u;
const uint ATTENUATE = 16u, LOCAL_GAIN = 32u, BLEED = 64u;
const uint FRINGE = 128u, FRINGE_BP = 256u;

layout(push_constant, scalar) uniform Parameters {
    F32 d;
    ReduceTable down;
    ExpandTable up;
    BlurTable bank;
    BPTable axes;
    F32 weights;
    F32 stats;
    FrameIO io;
    double eps;
    int w, h, bits;
    uint flags;
    float sx, sy, strength, stretch, ms, q, threshold, margin, bmSigma, step;
    // The upper flag bits select the transfer pass before or after BM.
} pc;

int passMode() { return int(pc.flags >> 16); }

// Specialize only the kernels crossing the native sample boundary.
layout(constant_id=0) const int sampleBits = 0;
float codePeak() {
    return pc.bits == 32 ? 1.0 : float((1u << pc.bits) - 1u);
}

void storeUV(int plane, int x, int y, float value) {
    RawPlane dst = pc.io.dst[plane + 1];
    int i = y * dst.stride + x;
    int bits = sampleBits > 0 ? sampleBits : pc.bits;
    if (bits == 32) {
        F32(dst.address).v[i] = value;
    } else {
        float peak = codePeak();
        precise float code = fma(value, peak, 0.5 * peak) + 0.5;
        uint raw = uint(clamp(code, 0.0, peak));
        if (bits == 8) U8(dst.address).v[i] = uint8_t(raw);
        else U16(dst.address).v[i] = uint16_t(raw);
    }
}
