#pragma once

// Writes small ONNX models for the tests, byte by byte (ONNX files are protobuf), so no Python or model file is
// needed.

#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

namespace babble_test {


// A minimal protobuf writer.
struct Pb {
    std::string b;
    void varint(uint64_t v) {
        while (v >= 0x80) {
            b += char((v & 0x7f) | 0x80);
            v >>= 7;
        }
        b += char(v);
    }
    void key(int field, int wire) { varint(uint64_t(field) << 3 | uint64_t(wire)); }
    Pb &num(int field, uint64_t v) {
        key(field, 0);
        varint(v);
        return *this;
    }
    Pb &bytes(int field, const std::string &s) {
        key(field, 2);
        varint(s.size());
        b += s;
        return *this;
    }
    Pb &msg(int field, const Pb &m) { return bytes(field, m.b); }
};

// ValueInfoProto of a float tensor; a dimension of -1 becomes the symbolic "N".
inline Pb value_info(const std::string &name, const std::vector<int64_t> &dims) {
    Pb shape;
    for (int64_t d : dims) {
        Pb dim;
        if (d < 0)
            dim.bytes(2, "N");   // dim_param
        else
            dim.num(1, uint64_t(d));   // dim_value
        shape.msg(1, dim);
    }
    Pb tensor_type;
    tensor_type.num(1, 1).msg(2, shape);   // elem_type FLOAT, shape
    Pb type;
    type.msg(1, tensor_type);
    Pb vi;
    vi.bytes(1, name).msg(2, type);
    return vi;
}

template <class T> inline Pb initializer(const std::string &name, const std::vector<int64_t> &dims, int data_type,
                                  const std::vector<T> &values) {
    Pb t;
    for (int64_t d : dims)
        t.num(1, uint64_t(d));
    t.num(2, uint64_t(data_type));
    t.bytes(8, name);
    std::string raw(values.size() * sizeof(T), '\0');
    std::memcpy(raw.data(), values.data(), raw.size());
    t.bytes(9, raw);
    return t;
}

inline Pb node(const std::string &op, const std::vector<std::string> &in, const std::string &out) {
    Pb n;
    for (const auto &i : in)
        n.bytes(1, i);
    n.bytes(2, out);
    n.bytes(4, op);
    return n;
}

// Y[1,3] = mean(X) * [1, 2, 3] + [0.1, 0.2, 0.3], with X [batch, 1, side, side] (batch -1 = dynamic "N").
inline std::string mean_model(int64_t side, int64_t batch = -1) {
    Pb graph;
    graph.msg(1, node("GlobalAveragePool", {"X"}, "P"));
    graph.msg(1, node("Reshape", {"P", "shape"}, "R"));
    graph.msg(1, node("MatMul", {"R", "W"}, "M"));
    graph.msg(1, node("Add", {"M", "B"}, "Y"));
    graph.bytes(2, "mean");
    graph.msg(5, initializer<int64_t>("shape", {2}, 7, {1, 1}));
    graph.msg(5, initializer<float>("W", {1, 3}, 1, {1, 2, 3}));
    graph.msg(5, initializer<float>("B", {3}, 1, {0.1f, 0.2f, 0.3f}));
    graph.msg(11, value_info("X", {batch, 1, side, side}));
    graph.msg(12, value_info("Y", {1, 3}));
    Pb opset;
    opset.num(2, 13);
    Pb model;
    model.num(1, 8);   // ir_version
    model.bytes(2, "babble-test");
    model.msg(7, graph);
    model.msg(8, opset);
    return model.b;
}

}
