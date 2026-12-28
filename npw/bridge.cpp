// CPU-only bridge to the frozen, traced convolutions and correction heads.
// All buffers belong to the Python caller. No Python PyTorch or CUDA context.
#include <torch/script.h>
#include <ATen/Parallel.h>
#include <cstdint>
#include <cstring>
#include <memory>
#include <string>

namespace {
thread_local std::string last;
struct Model {
    torch::jit::Module cnn, heads;
    Model(const char *net, const char *finish)
      :cnn(torch::jit::load(net, at::kCPU)), heads(torch::jit::load(finish, at::kCPU)) {
        cnn.eval();
        heads.eval();
    }
};
template<class Op> int guarded(Op op) {
    try {
        at::NoGradGuard no_grad;
        torch::jit::GraphOptimizerEnabledGuard guard(false);
        op();
        last.clear();
        return 0;
    } catch (const std::exception& e) {
        last=e.what();
        return -1;
    } catch (...) {
        last="unknown libtorch failure";
        return -2;
    }
}
}
extern "C" const char* message() { return last.c_str(); }
extern "C" int open_model(const char *cnn, const char *heads, int threads, Model **out) {
    return guarded([&]{
        TORCH_CHECK(out && cnn && heads && threads>0 && threads<=32,"invalid model handle");
        *out=nullptr;
        at::set_num_threads(threads);
        *out=new Model(cnn,heads);
    });
}
extern "C" void close_model(Model *p) { delete p; }

extern "C" int predict_volume(Model *p, int b, int x, int y, int z, float *input, float *out) {
    return guarded([&]{
        TORCH_CHECK(p && input && out && b>0 && b<=8 && x>0 && y>0 && z>0 &&
                   x%4==0 && y%4==0 && z%4==0,"bad 3D volume");
        auto data=at::from_blob(input,{b,9,x,y,z},at::kFloat);
        auto h=p->cnn.forward({data}).toTensor().contiguous();
        TORCH_CHECK(h.sizes()==at::IntArrayRef({b,31,x,y,z}) && h.scalar_type()==at::kFloat &&
                    h.device().is_cpu(),"unexpected network output");
        std::memcpy(out,h.data_ptr<float>(),h.numel()*sizeof(float));
    });
}
extern "C" int apply_heads(Model *p, int n, double *raw, double *desc, double *init, double *surface,
                          double *basis, float *cond, float *depth, void *output, float *weights) {
    return guarded([&]{
        TORCH_CHECK(p && raw && desc && init && surface && basis && cond && depth && output && weights &&
                    n>0,"invalid response buffer");
        auto result=p->heads.forward({
            at::from_blob(raw,{31,n},at::kDouble), at::from_blob(desc,{24},at::kDouble),
            at::from_blob(init,{12},at::kDouble), at::from_blob(surface,{12},at::kDouble),
            at::from_blob(basis,{n,3,6},at::kDouble), at::from_blob(cond,{7},at::kFloat),
            at::from_blob(depth,{n},at::kFloat)
        }).toTuple();
        TORCH_CHECK(result->elements().size()==2,"incorrect response");
        auto v=result->elements()[0].toTensor().contiguous();
        auto gate=result->elements()[1].toTensor().contiguous();
        TORCH_CHECK(v.sizes()==at::IntArrayRef({n,15}) && v.scalar_type()==at::kComplexDouble &&
                    v.device().is_cpu() && gate.sizes()==at::IntArrayRef({n}) &&
                    gate.scalar_type()==at::kFloat && gate.device().is_cpu(),"bad local tensor dimensions");
        std::memcpy(output,v.data_ptr(),v.numel()*2*sizeof(double));
        std::memcpy(weights,gate.data_ptr<float>(),size_t(n)*sizeof(float));
    });
}
