#include "model/onnx_runner.h"

#include "core/log.h"

#include <dlfcn.h>
#include <unistd.h>

#include <cstdlib>
#include <cstring>
#include <mutex>

#if __has_include(<onnxruntime_c_api.h>)
#include <onnxruntime_c_api.h>
#define BABBLE_HAVE_ORT_HEADERS 1
#else
#define BABBLE_HAVE_ORT_HEADERS 0
#endif

namespace {
const babble::log::Logger LOG("onnx");
}

namespace babble {

#if BABBLE_HAVE_ORT_HEADERS

namespace {

// The process-wide ONNX Runtime: the library, its API table and one environment.
struct Ort {
    void *lib = nullptr;
    const OrtApi *api = nullptr;
    OrtEnv *env = nullptr;
    std::string version, error, path;
};

std::filesystem::path exe_dir() {
    char buf[4096];
    const ssize_t n = readlink("/proc/self/exe", buf, sizeof(buf) - 1);
    if (n <= 0)
        return {};
    buf[n] = 0;
    return std::filesystem::path(buf).parent_path();
}

Ort &ort() {
    static Ort o;
    static std::once_flag once;
    std::call_once(once, [] {
        std::vector<std::string> tries;
        if (const char *env = getenv("BABBLE_ONNXRUNTIME"); env && *env)
            tries.emplace_back(env);
        const auto dir = exe_dir();
        if (!dir.empty()) {
            tries.push_back((dir / "libonnxruntime.so.1").string());
            tries.push_back((dir / "libonnxruntime.so").string());
        }
#ifdef BABBLE_ONNXRUNTIME_LIB_DIR
        tries.push_back(std::string(BABBLE_ONNXRUNTIME_LIB_DIR) + "/libonnxruntime.so");
#endif
        tries.emplace_back("libonnxruntime.so.1");
        std::string errors;
        for (const auto &t : tries) {
            if (t.find('/') != std::string::npos && !std::filesystem::exists(t))
                continue;
            // RTLD_DEEPBIND: the library resolves its own symbols (and its libstdc++) before the runtime's.
            o.lib = dlopen(t.c_str(), RTLD_NOW | RTLD_LOCAL | RTLD_DEEPBIND);
            if (o.lib) {
                o.path = t;
                break;
            }
            if (const char *e = dlerror())
                errors += std::string(errors.empty() ? "" : "; ") + e;
        }
        if (!o.lib) {
            o.error = "ONNX Runtime (libonnxruntime.so.1) was not found next to babble-runtime" +
                      (errors.empty() ? std::string() : " (" + errors + ")");
            return;
        }
        using GetApiBase = const OrtApiBase *(*)();
        const auto get = reinterpret_cast<GetApiBase>(dlsym(o.lib, "OrtGetApiBase"));
        const OrtApiBase *base = get ? get() : nullptr;
        if (!base) {
            o.error = o.path + " has no OrtGetApiBase";
            return;
        }
        o.version = base->GetVersionString ? base->GetVersionString() : "?";
        // A newer library serves the older API versions too; an older one returns null for ours, so step down.
        for (uint32_t v = ORT_API_VERSION; v >= 16 && !o.api; v--)
            o.api = base->GetApi(v);
        if (!o.api) {
            o.error = "ONNX Runtime " + o.version + " is too old (API 16 or newer is needed)";
            return;
        }
        if (OrtStatus *st = o.api->CreateEnv(ORT_LOGGING_LEVEL_WARNING, "babble", &o.env)) {
            o.error = std::string("CreateEnv: ") + o.api->GetErrorMessage(st);
            o.api->ReleaseStatus(st);
            o.api = nullptr;
            return;
        }
        LOG.info("ONNX Runtime %s loaded from %s", o.version.c_str(), o.path.c_str());
    });
    return o;
}

bool to_dtype(ONNXTensorElementDataType t, DType *out) {
    switch (t) {
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT:
        *out = DType::F32;
        return true;
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16:
        *out = DType::F16;
        return true;
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8:
        *out = DType::U8;
        return true;
    default:
        return false;
    }
}

ONNXTensorElementDataType from_dtype(DType t) {
    return t == DType::F16  ? ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16
           : t == DType::U8 ? ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8
                            : ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT;
}

}

struct OnnxRunner::Impl {
    const OrtApi *api = nullptr;
    OrtSession *session = nullptr;
    OrtSessionOptions *opts = nullptr;
    OrtMemoryInfo *mem = nullptr;
    std::vector<std::string> in_names, out_names;
    std::vector<const char *> in_ptrs, out_ptrs;

    ~Impl() {
        if (!api)
            return;
        if (session)
            api->ReleaseSession(session);
        if (opts)
            api->ReleaseSessionOptions(opts);
        if (mem)
            api->ReleaseMemoryInfo(mem);
    }
    // Takes the status; returns true if it was an error (and puts its message in *error).
    bool failed(OrtStatus *st, std::string *error, const char *what) const {
        if (!st)
            return false;
        if (error)
            *error = std::string(what) + ": " + api->GetErrorMessage(st);
        api->ReleaseStatus(st);
        return true;
    }
};

OnnxRunner::OnnxRunner() = default;
OnnxRunner::~OnnxRunner() = default;

bool OnnxRunner::available(std::string *why, std::string *version) {
    Ort &o = ort();
    if (version)
        *version = o.version;
    if (!o.api && why)
        *why = o.error;
    return o.api != nullptr;
}

bool OnnxRunner::load(const std::filesystem::path &model) {
    Ort &o = ort();
    impl_.reset();
    inputs_.clear();
    outputs_.clear();
    error_.clear();
    if (!o.api) {
        error_ = o.error;
        LOG.error("%s", error_.c_str());
        return false;
    }
    auto im = std::make_unique<Impl>();
    im->api = o.api;
    const OrtApi &a = *o.api;
    const auto fail = [&](OrtStatus *st, const char *what) { return im->failed(st, &error_, what); };
    if (fail(a.CreateSessionOptions(&im->opts), "CreateSessionOptions") ||
        // One thread, and no busy-waiting: each pipeline has its own pinned thread, as with ExecuTorch.
        fail(a.SetIntraOpNumThreads(im->opts, 1), "SetIntraOpNumThreads") ||
        fail(a.SetInterOpNumThreads(im->opts, 1), "SetInterOpNumThreads") ||
        fail(a.AddSessionConfigEntry(im->opts, "session.intra_op.allow_spinning", "0"), "allow_spinning") ||
        fail(a.AddSessionConfigEntry(im->opts, "session.inter_op.allow_spinning", "0"), "allow_spinning") ||
        fail(a.SetSessionGraphOptimizationLevel(im->opts, ORT_ENABLE_ALL), "SetSessionGraphOptimizationLevel") ||
        fail(a.CreateSession(o.env, model.c_str(), im->opts, &im->session), "CreateSession") ||
        fail(a.CreateCpuMemoryInfo(OrtArenaAllocator, OrtMemTypeDefault, &im->mem), "CreateCpuMemoryInfo")) {
        LOG.error("%s: %s", model.c_str(), error_.c_str());
        return false;
    }
    OrtAllocator *alloc = nullptr;
    if (fail(a.GetAllocatorWithDefaultOptions(&alloc), "GetAllocatorWithDefaultOptions"))
        return false;

    // Reads the name, element type and shape of each input or output.
    const auto describe = [&](bool input, std::vector<TensorSpec> &specs, std::vector<std::string> &names) {
        size_t n = 0;
        if (fail(input ? a.SessionGetInputCount(im->session, &n) : a.SessionGetOutputCount(im->session, &n), "count"))
            return false;
        for (size_t i = 0; i < n; i++) {
            char *name = nullptr;
            if (fail(input ? a.SessionGetInputName(im->session, i, alloc, &name)
                           : a.SessionGetOutputName(im->session, i, alloc, &name),
                     "name"))
                return false;
            names.emplace_back(name);
            if (OrtStatus *st = a.AllocatorFree(alloc, name))
                a.ReleaseStatus(st);
            OrtTypeInfo *ti = nullptr;
            if (fail(input ? a.SessionGetInputTypeInfo(im->session, i, &ti)
                           : a.SessionGetOutputTypeInfo(im->session, i, &ti),
                     "type info"))
                return false;
            const OrtTensorTypeAndShapeInfo *tsi = nullptr;
            ONNXTensorElementDataType et = ONNX_TENSOR_ELEMENT_DATA_TYPE_UNDEFINED;
            size_t rank = 0;
            TensorSpec spec;
            spec.name = names.back();
            bool ok = !fail(a.CastTypeInfoToTensorInfo(ti, &tsi), "tensor info") && tsi &&
                      !fail(a.GetTensorElementType(tsi, &et), "element type") &&
                      !fail(a.GetDimensionsCount(tsi, &rank), "rank");
            if (ok) {
                spec.shape.resize(rank);
                ok = !fail(a.GetDimensions(tsi, spec.shape.data(), rank), "dimensions");
            }
            a.ReleaseTypeInfo(ti);
            if (!ok) {
                if (error_.empty())
                    error_ = (input ? "input " : "output ") + spec.name + " is not a tensor";
                return false;
            }
            if (!to_dtype(et, &spec.dtype)) {
                error_ = (input ? "input " : "output ") + spec.name + " has an element type other than float32, " +
                         "float16 or uint8 (" + std::to_string(int(et)) + ")";
                return false;
            }
            for (auto &d : spec.shape)
                if (d < 0)
                    d = 0;   // Dynamic: resolve() or the caller's TensorView fills it in.
            specs.push_back(std::move(spec));
        }
        return true;
    };
    if (!describe(true, inputs_, im->in_names) || !describe(false, outputs_, im->out_names)) {
        LOG.error("%s: %s", model.c_str(), error_.c_str());
        inputs_.clear();
        outputs_.clear();
        return false;
    }
    for (const auto &n : im->in_names)
        im->in_ptrs.push_back(n.c_str());
    for (const auto &n : im->out_names)
        im->out_ptrs.push_back(n.c_str());
    impl_ = std::move(im);
    LOG.info("%s: %zu inputs, %zu outputs", model.filename().c_str(), inputs_.size(), outputs_.size());
    return true;
}

bool OnnxRunner::resolve(std::span<const std::vector<int64_t>> input_shapes) {
    if (!impl_ || input_shapes.size() != inputs_.size()) {
        error_ = "resolve: expected one shape per input";
        return false;
    }
    // Run once on zeros with these shapes to learn the output shapes.
    std::vector<TensorSpec> specs(inputs_.begin(), inputs_.end());
    std::vector<std::vector<uint8_t>> bufs(specs.size());
    std::vector<TensorView> in(specs.size());
    for (size_t i = 0; i < specs.size(); i++) {
        specs[i].shape = input_shapes[i];
        bufs[i].assign(specs[i].bytes(), 0);
        in[i] = {bufs[i].data(), &specs[i]};
    }
    const OrtApi &a = *impl_->api;
    std::vector<OrtValue *> ivals(in.size(), nullptr), ovals(outputs_.size(), nullptr);
    bool ok = true;
    for (size_t i = 0; i < in.size() && ok; i++)
        ok = !impl_->failed(a.CreateTensorWithDataAsOrtValue(impl_->mem, in[i].data, specs[i].bytes(),
                                                             specs[i].shape.data(), specs[i].shape.size(),
                                                             from_dtype(specs[i].dtype), &ivals[i]),
                            &error_, "input tensor");
    ok = ok && !impl_->failed(a.Run(impl_->session, nullptr, impl_->in_ptrs.data(), ivals.data(), ivals.size(),
                                    impl_->out_ptrs.data(), ovals.size(), ovals.data()),
                              &error_, "Run");
    for (size_t i = 0; i < ovals.size() && ok; i++) {
        OrtTensorTypeAndShapeInfo *info = nullptr;
        size_t rank = 0;
        ok = !impl_->failed(a.GetTensorTypeAndShape(ovals[i], &info), &error_, "output shape") &&
             !impl_->failed(a.GetDimensionsCount(info, &rank), &error_, "output rank");
        if (ok) {
            outputs_[i].shape.resize(rank);
            ok = !impl_->failed(a.GetDimensions(info, outputs_[i].shape.data(), rank), &error_, "output dims");
        }
        if (info)
            a.ReleaseTensorTypeAndShapeInfo(info);
    }
    for (OrtValue *v : ivals)
        if (v)
            a.ReleaseValue(v);
    for (OrtValue *v : ovals)
        if (v)
            a.ReleaseValue(v);
    if (ok)
        for (size_t i = 0; i < inputs_.size(); i++)
            inputs_[i].shape = input_shapes[i];
    return ok;
}

bool OnnxRunner::run(std::span<const TensorView> in, std::span<TensorView> out) {
    if (!impl_ || in.size() != inputs_.size() || out.size() > outputs_.size()) {
        error_ = "run: not loaded, or wrong number of tensors";
        return false;
    }
    const OrtApi &a = *impl_->api;
    std::vector<OrtValue *> ivals(in.size(), nullptr), ovals(out.size(), nullptr);
    bool ok = true;
    for (size_t i = 0; i < in.size() && ok; i++) {
        const TensorSpec &s = in[i].spec ? *in[i].spec : inputs_[i];
        ok = !impl_->failed(a.CreateTensorWithDataAsOrtValue(impl_->mem, in[i].data, s.bytes(), s.shape.data(),
                                                             s.shape.size(), from_dtype(s.dtype), &ivals[i]),
                            &error_, "input tensor");
    }
    ok = ok && !impl_->failed(a.Run(impl_->session, nullptr, impl_->in_ptrs.data(), ivals.data(), ivals.size(),
                                    impl_->out_ptrs.data(), ovals.size(), ovals.data()),
                              &error_, "Run");
    for (size_t i = 0; i < out.size() && ok; i++) {
        void *data = nullptr;
        OrtTensorTypeAndShapeInfo *info = nullptr;
        size_t count = 0;
        ok = !impl_->failed(a.GetTensorMutableData(ovals[i], &data), &error_, "output data") &&
             !impl_->failed(a.GetTensorTypeAndShape(ovals[i], &info), &error_, "output shape") &&
             !impl_->failed(a.GetTensorShapeElementCount(info, &count), &error_, "output size");
        if (info)
            a.ReleaseTensorTypeAndShapeInfo(info);
        const TensorSpec &s = out[i].spec ? *out[i].spec : outputs_[i];
        if (ok && count != s.elements()) {
            error_ = "output " + s.name + " has " + std::to_string(count) + " values, expected " +
                     std::to_string(s.elements());
            ok = false;
        }
        if (ok)
            std::memcpy(out[i].data, data, s.bytes());
    }
    for (OrtValue *v : ivals)
        if (v)
            a.ReleaseValue(v);
    for (OrtValue *v : ovals)
        if (v)
            a.ReleaseValue(v);
    return ok;
}

#else   // No ONNX Runtime headers at build time: ONNX models are not supported by this build.

struct OnnxRunner::Impl {};
OnnxRunner::OnnxRunner() = default;
OnnxRunner::~OnnxRunner() = default;

bool OnnxRunner::available(std::string *why, std::string *version) {
    if (why)
        *why = "this build has no ONNX Runtime support (its headers were missing at build time)";
    return false;
}

bool OnnxRunner::load(const std::filesystem::path &) {
    available(&error_);
    LOG.error("%s", error_.c_str());
    return false;
}

bool OnnxRunner::run(std::span<const TensorView>, std::span<TensorView>) { return false; }
bool OnnxRunner::resolve(std::span<const std::vector<int64_t>>) { return false; }

#endif

}
