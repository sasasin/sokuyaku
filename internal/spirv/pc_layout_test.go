package spirv

import (
	"fmt"
	"reflect"
	"strings"
	"testing"
)

type spvScalarType struct {
	kind  string // "int" or "float"
	width uint32 // bits
}

type spvPCField struct {
	offset uint32
	typ    spvScalarType
}

type spvPCLayout struct {
	fields []spvPCField
}

func extractPushConstantLayout(words []uint32) (spvPCLayout, error) {
	if len(words) < 5 {
		return spvPCLayout{}, fmt.Errorf("SPIR-V too short: %d words", len(words))
	}
	if words[0] != 0x07230203 {
		return spvPCLayout{}, fmt.Errorf("bad SPIR-V magic: 0x%08x", words[0])
	}

	types := make(map[uint32]spvScalarType)
	structs := make(map[uint32][]uint32)
	ptrs := make(map[uint32]struct {
		storage uint32
		pointee uint32
	})
	memberOffsets := make(map[uint32]map[uint32]uint32)
	var pcStructID uint32

	for i := 5; i < len(words); {
		hdr := words[i]
		wc := int(hdr >> 16)
		op := uint16(hdr & 0xFFFF)
		if wc <= 0 || i+wc > len(words) {
			return spvPCLayout{}, fmt.Errorf("invalid instruction word count %d at offset %d", wc, i)
		}
		ins := words[i : i+wc]
		i += wc

		switch op {
		case OpTypeInt:
			if len(ins) >= 4 {
				types[ins[1]] = spvScalarType{kind: "int", width: ins[2]}
			}
		case OpTypeFloat:
			if len(ins) >= 3 {
				types[ins[1]] = spvScalarType{kind: "float", width: ins[2]}
			}
		case OpTypeStruct:
			if len(ins) >= 2 {
				members := make([]uint32, len(ins)-2)
				copy(members, ins[2:])
				structs[ins[1]] = members
			}
		case OpTypePointer:
			if len(ins) >= 4 {
				ptrs[ins[1]] = struct {
					storage uint32
					pointee uint32
				}{storage: ins[2], pointee: ins[3]}
			}
		case OpMemberDecorate:
			if len(ins) >= 5 && ins[3] == DecOffset {
				if memberOffsets[ins[1]] == nil {
					memberOffsets[ins[1]] = make(map[uint32]uint32)
				}
				memberOffsets[ins[1]][ins[2]] = ins[4]
			}
		case OpVariable:
			if len(ins) >= 4 && ins[3] == StoragePushConstant {
				p, ok := ptrs[ins[1]]
				if !ok {
					return spvPCLayout{}, fmt.Errorf("missing pointer type %d for push constant var", ins[1])
				}
				if pcStructID != 0 && pcStructID != p.pointee {
					return spvPCLayout{}, fmt.Errorf("multiple push constant structs found: %d and %d", pcStructID, p.pointee)
				}
				pcStructID = p.pointee
			}
		}
	}

	if pcStructID == 0 {
		return spvPCLayout{}, fmt.Errorf("no StoragePushConstant variable found")
	}
	members, ok := structs[pcStructID]
	if !ok {
		return spvPCLayout{}, fmt.Errorf("push constant struct %d not defined", pcStructID)
	}
	offs := memberOffsets[pcStructID]
	out := spvPCLayout{fields: make([]spvPCField, len(members))}
	for idx, mid := range members {
		t, ok := types[mid]
		if !ok {
			return spvPCLayout{}, fmt.Errorf("unsupported/unknown push constant field %d type id %d", idx, mid)
		}
		off, ok := offs[uint32(idx)]
		if !ok {
			return spvPCLayout{}, fmt.Errorf("missing Offset decoration for push constant field %d", idx)
		}
		out.fields[idx] = spvPCField{offset: off, typ: t}
	}
	return out, nil
}

func goFieldToSPVScalar(t reflect.Type) (spvScalarType, error) {
	switch t.Kind() {
	case reflect.Uint32, reflect.Int32:
		return spvScalarType{kind: "int", width: 32}, nil
	case reflect.Uint64, reflect.Int64:
		return spvScalarType{kind: "int", width: 64}, nil
	case reflect.Float32:
		return spvScalarType{kind: "float", width: 32}, nil
	default:
		return spvScalarType{}, fmt.Errorf("unsupported Go PC field type %s", t)
	}
}

type flattenedGoField struct {
	name   string
	offset uintptr
	typ    reflect.Type
}

func flattenGoPCFields(rt reflect.Type, base uintptr, prefix string) ([]flattenedGoField, error) {
	var out []flattenedGoField
	for i := 0; i < rt.NumField(); i++ {
		f := rt.Field(i)
		if f.Name == "_" {
			continue
		}
		name := f.Name
		if prefix != "" {
			name = prefix + "." + f.Name
		}
		off := base + f.Offset
		switch f.Type.Kind() {
		case reflect.Struct:
			nested, err := flattenGoPCFields(f.Type, off, name)
			if err != nil {
				return nil, err
			}
			out = append(out, nested...)
		case reflect.Array:
			elemSize := f.Type.Elem().Size()
			for j := 0; j < f.Type.Len(); j++ {
				out = append(out, flattenedGoField{
					name:   fmt.Sprintf("%s[%d]", name, j),
					offset: off + uintptr(j)*elemSize,
					typ:    f.Type.Elem(),
				})
			}
		default:
			out = append(out, flattenedGoField{name: name, offset: off, typ: f.Type})
		}
	}
	return out, nil
}

func isPaddingFieldName(name string) bool {
	if idx := strings.LastIndexByte(name, '.'); idx >= 0 {
		name = name[idx+1:]
	}
	return name == "Pad" || strings.HasPrefix(name, "Pad")
}

func verifyPCMatchesSPIRV(t *testing.T, name string, words []uint32, sample any) {
	t.Helper()
	layout, err := extractPushConstantLayout(words)
	if err != nil {
		t.Fatalf("%s: extract push constant layout: %v", name, err)
	}
	rt := reflect.TypeOf(sample)
	if rt.Kind() != reflect.Struct {
		t.Fatalf("%s: sample must be struct, got %s", name, rt.Kind())
	}
	if size := rt.Size(); size%4 != 0 || size > 128 {
		t.Errorf("%s (%s): struct size %d must be multiple of 4 and <= 128 bytes", name, rt.Name(), size)
	}

	goFields, err := flattenGoPCFields(rt, 0, "")
	if err != nil {
		t.Fatalf("%s (%s): flatten fields: %v", name, rt.Name(), err)
	}
	byOffset := make(map[uint32]flattenedGoField, len(goFields))
	for _, gf := range goFields {
		byOffset[uint32(gf.offset)] = gf
	}
	matchedOffsets := make(map[uint32]bool, len(layout.fields))
	for i, sf := range layout.fields {
		gf, ok := byOffset[sf.offset]
		if !ok {
			t.Errorf("%s (%s): spirv field[%d] at offset %d has no matching Go field", name, rt.Name(), i, sf.offset)
			continue
		}
		matchedOffsets[sf.offset] = true
		wantType, err := goFieldToSPVScalar(gf.typ)
		if err != nil {
			t.Errorf("%s (%s.%s): %v", name, rt.Name(), gf.name, err)
			continue
		}
		if wantType != sf.typ {
			t.Errorf("%s (%s.%s): type mismatch at offset %d: spirv=%+v go=%+v", name, rt.Name(), gf.name, sf.offset, sf.typ, wantType)
		}
	}
	for _, gf := range goFields {
		if matchedOffsets[uint32(gf.offset)] {
			continue
		}
		if !isPaddingFieldName(gf.name) {
			t.Errorf("%s (%s.%s): Go field at offset %d is unused by SPIR-V push constant struct", name, rt.Name(), gf.name, gf.offset)
		}
	}
}

func TestPushConstantLayoutParity(t *testing.T) {
	for _, tc := range allProdKernelCases() {
		t.Run(tc.name, func(t *testing.T) {
			verifyPCMatchesSPIRV(t, tc.name, tc.build(), tc.sample)
		})
	}
}
