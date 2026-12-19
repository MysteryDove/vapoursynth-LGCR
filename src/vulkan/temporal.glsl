#extension GL_EXT_buffer_reference2 : require
#extension GL_EXT_buffer_reference_uvec2 : require
#extension GL_EXT_scalar_block_layout : require
#extension GL_EXT_shader_8bit_storage : require
#extension GL_EXT_shader_16bit_storage : require
#extension GL_EXT_shader_explicit_arithmetic_types_int8 : require
#extension GL_EXT_shader_explicit_arithmetic_types_int16 : require

layout(buffer_reference, scalar, buffer_reference_align=4) buffer F32 { float v[]; };
layout(buffer_reference, scalar, buffer_reference_align=2) buffer U16 { uint16_t v[]; };
layout(buffer_reference, scalar, buffer_reference_align=1) buffer U8 { uint8_t v[]; };

// The center is entry 0, references follow in increasing distance, and
// entry 17 holds the output planes. Strides are in native samples.
struct TemporalFrame {
    uvec2 y, u, v;
    int sy, su, sv, distance;
};
layout(buffer_reference, scalar, buffer_reference_align=8) readonly buffer TemporalFrames {
    TemporalFrame f[18];
};
#ifdef LGCR_FUSION
readonly
#endif
layout(buffer_reference, scalar, buffer_reference_align=8) buffer TemporalScratch {
    uint matched[16];
    uvec2 vectors[];
};
layout(push_constant, scalar) uniform TemporalParameters {
    TemporalFrames frames;
    TemporalScratch scratch;
    int width, height, bits, count, radius, search;
    float tolerance;
} pc;

layout(constant_id=0) const int sampleBits = 0;
int storageBits() { return sampleBits > 0 ? sampleBits : pc.bits; }
float codePeak() { return pc.bits == 32 ? 1.0 : float((1u << pc.bits) - 1u); }

float readCode(uvec2 address, int pitch, ivec2 p) {
    int i = p.y * pitch + p.x;
    if (storageBits() == 32) return F32(address).v[i];
    if (storageBits() == 8) return float(U8(address).v[i]);
    return float(U16(address).v[i]);
}

vec3 readPixel(TemporalFrame f, ivec2 p) {
    return vec3(readCode(f.y, f.sy, p), readCode(f.u, f.su, p), readCode(f.v, f.sv, p));
}

// A projection uses one packed vector per reference and 16x16 block.
uint vectorIndex(int ref) {
    return (uint(ref) * gl_NumWorkGroups.y + gl_WorkGroupID.y) * gl_NumWorkGroups.x + gl_WorkGroupID.x;
}
