"""Bundle validated compute modules so installed plugins need no shader files."""
import struct
import sys
from pathlib import Path

with Path(sys.argv[1]).open("w", encoding="ascii") as out:
    out.write("namespace lgcr::vk {\n")
    out.write("struct Shader { const char *name; const uint32_t *words; size_t bytes; };\n")
    names = []
    for path in map(Path, sys.argv[2:]):
        name = "spv_" + path.stem
        names.append((path.stem, name))
        module = path.read_bytes()
        words = struct.unpack(f"<{len(module) // 4}I", module)
        if words[0] != 0x07230203:
            raise ValueError(f"Invalid SPIR-V header in {path}")
        out.write(f"static constexpr uint32_t {name}[] = {{\n")
        for i in range(0, len(words), 12):
            out.write(",".join(map(str, words[i:i+12])) + ",\n")
        out.write("};\n")
    out.write("static constexpr Shader shaders[] = {\n")
    for key, name in names:
        out.write(f'    {{"{key}", {name}, sizeof({name})}},\n')
    out.write("};\n}\n")
