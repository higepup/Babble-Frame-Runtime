"""A dependency-free ONNX writer (ONNX files are protobuf messages).

Only what small feed-forward models need: one graph with float32 / int64 initializers (raw_data), nodes with int,
float, ints, floats and string attributes, and float32 inputs / outputs. ir_version 8, opset 13 by default.
Pure Python (struct / array); tensors are passed as bytes or Python lists. The field numbers follow onnx.proto
(see also runtime/tests/onnx_test_model.h).

    g = Graph("net")
    g.input("input", [1, 1, 128, 128])
    g.initializer("w", [8, 1, 3, 3], FLOAT, weights)        # list of floats or little-endian float32 bytes
    g.node("Conv", ["input", "w"], ["c"], pads=[1, 1, 1, 1], strides=[2, 2])
    g.node("Relu", ["c"], ["output"])
    g.output("output", [1, 8, 64, 64])
    open("net.onnx", "wb").write(g.model_bytes())
"""

import array
import struct
import sys

# TensorProto.DataType
FLOAT = 1
INT64 = 7

# AttributeProto.AttributeType
_ATTR_FLOAT, _ATTR_INT, _ATTR_STRING, _ATTR_FLOATS, _ATTR_INTS = 1, 2, 3, 6, 7


class _Pb:
    """A minimal protobuf writer: varint (wire 0), fixed32 (wire 5) and length-delimited (wire 2) fields."""

    def __init__(self):
        self.b = bytearray()

    def _varint(self, v):
        if v < 0:
            v += 1 << 64   # int64 two's complement, 10 bytes
        while v >= 0x80:
            self.b.append((v & 0x7F) | 0x80)
            v >>= 7
        self.b.append(v)

    def _key(self, field, wire):
        self._varint(field << 3 | wire)

    def num(self, field, v):
        self._key(field, 0)
        self._varint(int(v))
        return self

    def f32(self, field, v):
        self._key(field, 5)
        self.b += struct.pack("<f", float(v))
        return self

    def bytes(self, field, data):
        if isinstance(data, str):
            data = data.encode("utf-8")
        self._key(field, 2)
        self._varint(len(data))
        self.b += data
        return self

    def msg(self, field, m):
        return self.bytes(field, bytes(m.b))


def _raw(values, data_type):
    """Little-endian bytes of a list of numbers (or bytes as they are)."""
    if isinstance(values, (bytes, bytearray, memoryview)):
        return bytes(values)
    a = array.array("f" if data_type == FLOAT else "q", values)
    if sys.byteorder != "little":
        a.byteswap()
    return a.tobytes()


def _value_info(name, dims, elem_type=FLOAT):
    shape = _Pb()
    for d in dims:
        dim = _Pb()
        if isinstance(d, str):
            dim.bytes(2, d)       # dim_param
        else:
            dim.num(1, d)         # dim_value
        shape.msg(1, dim)
    tensor_type = _Pb().num(1, elem_type).msg(2, shape)
    type_proto = _Pb().msg(1, tensor_type)
    return _Pb().bytes(1, name).msg(2, type_proto)


def _attribute(name, v):
    a = _Pb().bytes(1, name)
    if isinstance(v, bool) or isinstance(v, int):
        a.num(3, int(v)).num(20, _ATTR_INT)
    elif isinstance(v, float):
        a.f32(2, v).num(20, _ATTR_FLOAT)
    elif isinstance(v, str):
        a.bytes(4, v).num(20, _ATTR_STRING)
    elif isinstance(v, (list, tuple)) and all(isinstance(x, int) for x in v):
        for x in v:
            a.num(8, x)           # ints (unpacked, valid for proto2 and proto3 readers)
        a.num(20, _ATTR_INTS)
    elif isinstance(v, (list, tuple)):
        for x in v:
            a.f32(7, x)           # floats
        a.num(20, _ATTR_FLOATS)
    else:
        raise TypeError("unsupported attribute %s=%r" % (name, v))
    return a


class Graph:
    def __init__(self, name="graph"):
        self.name = name
        self._nodes, self._inits, self._inputs, self._outputs = [], [], [], []
        self._names = set()

    def input(self, name, dims, elem_type=FLOAT):
        self._inputs.append(_value_info(name, dims, elem_type))

    def output(self, name, dims, elem_type=FLOAT):
        self._outputs.append(_value_info(name, dims, elem_type))

    def initializer(self, name, dims, data_type, values):
        raw = _raw(values, data_type)
        count = 1
        for d in dims:
            count *= d
        if len(raw) != count * (4 if data_type == FLOAT else 8):
            raise ValueError("initializer %s: %d bytes for dims %s" % (name, len(raw), dims))
        t = _Pb()
        for d in dims:
            t.num(1, d)
        t.num(2, data_type).bytes(8, name).bytes(9, raw)
        self._inits.append(t)
        return name

    def node(self, op_type, inputs, outputs, name=None, **attrs):
        n = _Pb()
        for i in inputs:
            n.bytes(1, i)
        for o in outputs:
            n.bytes(2, o)
        if name is None:
            name = "%s_%d" % (op_type, len(self._nodes))
        n.bytes(3, name).bytes(4, op_type)
        for k in sorted(attrs):
            n.msg(5, _attribute(k, attrs[k]))
        self._nodes.append(n)
        return outputs[0] if len(outputs) == 1 else outputs

    def model_bytes(self, producer="babble-train", opset=13, ir_version=8, doc=None):
        g = _Pb()
        for n in self._nodes:
            g.msg(1, n)
        g.bytes(2, self.name)
        for t in self._inits:
            g.msg(5, t)
        for v in self._inputs:
            g.msg(11, v)
        for v in self._outputs:
            g.msg(12, v)
        m = _Pb().num(1, ir_version).bytes(2, producer).bytes(3, "1")
        if doc:
            m.bytes(6, doc)
        m.msg(7, g).msg(8, _Pb().bytes(1, "").num(2, opset))
        return bytes(m.b)


# ---- A tiny protobuf reader, for tests: decodes a message into {field: [values]} (bytes for wire 2). ----------------

def decode(buf):
    out, i = {}, 0
    buf = bytes(buf)

    def varint():
        nonlocal i
        v, shift = 0, 0
        while True:
            c = buf[i]
            i += 1
            v |= (c & 0x7F) << shift
            shift += 7
            if c < 0x80:
                return v

    while i < len(buf):
        key = varint()
        field, wire = key >> 3, key & 7
        if wire == 0:
            v = varint()
        elif wire == 1:
            v = buf[i:i + 8]
            i += 8
        elif wire == 2:
            n = varint()
            v = buf[i:i + n]
            i += n
        elif wire == 5:
            v = struct.unpack("<f", buf[i:i + 4])[0]
            i += 4
        else:
            raise ValueError("wire type %d" % wire)
        out.setdefault(field, []).append(v)
    return out
