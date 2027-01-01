# Third-Party Notices

This project (`sokuyaku`) is licensed under the MIT License (see [LICENSE](LICENSE)).
It incorporates ABI definitions, lookup layouts, and format/protocol-compatible implementations derived from or conforming to the following third-party projects and open specifications.

---

## Khronos Group (Vulkan 1.4 / SPIR-V 1.6)

- **Repositories & Specifications**:
  - https://github.com/KhronosGroup/Vulkan-Headers (dual-licensed `Apache-2.0 OR MIT`; elected under the MIT License)
  - https://github.com/KhronosGroup/SPIRV-Headers (`MIT`)
  - Khronos Vulkan 1.4 API Specification & SPIR-V 1.6 / GLSL.std.450 Specifications (https://registry.khronos.org/, `CC-BY-4.0`)
- **Copyright**:
  - `Vulkan-Headers`: `Copyright 2015-2026 The Khronos Group Inc.`
  - `SPIRV-Headers`: `Copyright (c) 2014-2026 The Khronos Group Inc.`

### ABI Structures, Constants & Opcodes
- `internal/vk/vk_abi.h`: minimal Vulkan 1.4 compute/transfer/extension ABI definitions (`VK_KHR_cooperative_matrix`, `VK_KHR_workgroup_memory_explicit_layout`, `VK_KHR_pipeline_executable_properties`, `VK_EXT_debug_utils`, etc.), carried over from `github.com/sasasin/shahon` (originally `github.com/sasasin/sinference`).
- `internal/spirv/builder.go`, `internal/spirv/ir.go`: SPIR-V 1.6 and `GLSL.std.450` opcodes, capabilities, decorations, and binary encoding constants.

### MIT License Text (The Khronos Group Inc.)

```text
Copyright (c) 2014-2026 The Khronos Group Inc.

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and/or associated documentation files (the "Materials"),
to deal in the Materials without restriction, including without limitation
the rights to use, copy, modify, merge, publish, distribute, sublicense,
and/or sell copies of the Materials, and to permit persons to whom the
Materials are furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in
all copies or substantial portions of the Materials.

THE MATERIALS ARE PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS
OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL
THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING
FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER
DEALINGS IN THE MATERIALS.
```

---

## ggml / llama.cpp

- **Repositories**:
  - https://github.com/ggml-org/ggml
  - https://github.com/ggml-org/llama.cpp
- **License**: MIT License
- **Copyright**: `Copyright (c) 2023-2026 The ggml authors`

### Format & Layout Compatibility
- `internal/gguf/`: GGUF v3 binary format parser and metadata reader conforming to `ggml`/`llama.cpp` specifications (carried over from `github.com/sasasin/sinference` tag `v1-vulkan`).
- `internal/quant/`, `internal/spirv/` (Phase 1+): independent Go and SPIR-V implementations conforming to GGML block layouts (`Q4_K`, `Q6_K`, `F32`) and `plamo3` graph/tokenizer metadata conventions (`src/models/plamo3.cpp`, `src/llama-vocab.cpp`).

### MIT License Text (ggml / llama.cpp)

```text
MIT License

Copyright (c) 2023-2026 The ggml authors

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in
all copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL
THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING
FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER
DEALINGS IN THE MATERIALS.
```

---

## Preferred Networks, Inc. (PLaMo 3 Translate)

- **Repositories**:
  - https://huggingface.co/pfnet/plamo-3-translate-0.8b-GGUF
  - https://huggingface.co/pfnet/plamo-3-translate-2b-GGUF
  - https://huggingface.co/pfnet/plamo-3-translate-8b-GGUF
  - https://huggingface.co/pfnet/plamo-3-translate-0.8b
- **Licenses**:
  - Model weights: **PLaMo Community License** (https://plamo.preferredai.jp/info/plamo-community-license-en) — model weights are NOT distributed with this repository; users download them separately.
  - Reference architecture/tokenizer specifications (`modeling_plamo.py`, `tokenization_plamo.py`, PFML3 prompt format): **Apache License 2.0** (`Copyright Preferred Networks, Inc.`).

---

## jammaru/sakutto

- **Repository**: https://github.com/jammaru/sakutto
- **License**: MIT License
- **Copyright**: `Copyright (c) jammaru`

`sokuyaku serve` implements HTTP protocol compatibility with sakutto's Local server backend (`GET /v1/models`, raw `POST /v1/completions` SSE streaming with PFML3 prompts, `stop: ["<|plamo:tag|>", "<|plamo:bos|>"]`, `finish_reason: "stop"`, and CORS). No source code from `jammaru/sakutto` is copied into this repository.

---

## yuin/goldmark

- **Repository**: https://github.com/yuin/goldmark
- **License**: MIT License
- **Copyright**: `Copyright (c) 2019 Yusuke Inuzuka`
- **Usage**: Pure-Go Markdown AST parser and renderer used exclusively inside `internal/docconv/`.

---

## JohannesKaufmann/html-to-markdown/v2

- **Repository**: https://github.com/JohannesKaufmann/html-to-markdown
- **License**: MIT License
- **Copyright**: `Copyright (c) 2018 Johannes Kaufmann`
- **Usage**: Pure-Go HTML-to-Markdown converter used exclusively inside `internal/docconv/` (along with its pure-Go transitive dependencies `github.com/JohannesKaufmann/dom`, `golang.org/x/net`, and `github.com/rivo/uniseg`).

---

## dslipak/pdf

- **Repository**: https://github.com/dslipak/pdf
- **License**: BSD-3-Clause License
- **Usage**: Pure-Go PDF text extractor (no CGO) used exclusively inside `internal/docconv/`.
