// Small diagnostic PrivateUse1 backend. Host memory is intentional; no hardware
// acceleration is claimed. Only documented dense, single-device forward cases.
#include <ATen/ATen.h>
#include <ATen/EmptyTensor.h>
#include <ATen/detail/PrivateUse1HooksInterface.h>
#include <ATen/native/CPUFallback.h>
#include <ATen/ops/as_strided_cpu_dispatch.h>
#include <ATen/ops/view_cpu_dispatch.h>
#include <ATen/ops/_reshape_alias_cpu_dispatch.h>
#include <ATen/ops/unfold_native.h>
#include <c10/core/impl/DeviceGuardImplInterface.h>
#include <torch/library.h>
#include <cstdlib>
#include <cstring>

namespace atlas {
struct Allocator final : c10::Allocator {
  c10::DataPtr allocate(size_t n) override {
    void* p = nullptr;
    if (n) TORCH_CHECK(posix_memalign(&p, 64, n) == 0, "Atlas allocation failed");
    return {p, p, &std::free, c10::Device(c10::DeviceType::PrivateUse1, 0)};
  }
  c10::DeleterFnPtr raw_deleter() const override { return &std::free; }
  void copy_data(void* dst, const void* src, std::size_t n) const override {
    if (n) std::memcpy(dst, src, n);
  }
};
static Allocator allocator;
REGISTER_ALLOCATOR(c10::DeviceType::PrivateUse1, &allocator);
using Guard = c10::impl::NoOpDeviceGuardImpl<c10::DeviceType::PrivateUse1>;
C10_REGISTER_GUARD_IMPL(PrivateUse1, Guard);
struct Hooks final : at::PrivateUse1HooksInterface {
  bool isBuilt() const override { return true; }
  bool isAvailable() const override { return true; }
  bool hasPrimaryContext(c10::DeviceIndex i) const override { return i == 0; }
  c10::DeviceIndex deviceCount() const override { return 1; }
  c10::DeviceIndex getCurrentDevice() const override { return 0; }
  void setCurrentDevice(c10::DeviceIndex i) const override { TORCH_CHECK(i == 0, "Atlas has one device"); }
  c10::DeviceIndex exchangeDevice(c10::DeviceIndex i) const override { setCurrentDevice(i); return 0; }
  c10::DeviceIndex maybeExchangeDevice(c10::DeviceIndex i) const override { if (i >= 0) setCurrentDevice(i); return 0; }
};
static const bool hooks_registered = [] { at::RegisterPrivateUse1HooksInterface(new Hooks()); return true; }();

void check_options(std::optional<at::Layout> layout, std::optional<at::Device> device,
                   std::optional<bool> pinned) {
  TORCH_CHECK(!layout || *layout == at::kStrided, "Atlas supports strided tensors only");
  TORCH_CHECK(device && device->is_privateuseone() && device->index() <= 0, "Atlas supports atlas:0 only");
  TORCH_CHECK(!pinned.value_or(false), "Atlas does not implement pinned memory");
}
at::Tensor empty(at::IntArrayRef sizes, std::optional<at::ScalarType> dtype,
    std::optional<at::Layout> layout, std::optional<at::Device> device,
    std::optional<bool> pinned, std::optional<at::MemoryFormat> format) {
  check_options(layout, device, pinned);
  return at::detail::empty_generic(sizes, &allocator, c10::DispatchKeySet(c10::DispatchKey::PrivateUse1),
      c10::dtype_or_default(dtype), format);
}
at::Tensor empty_strided(at::IntArrayRef sizes, at::IntArrayRef strides,
    std::optional<at::ScalarType> dtype, std::optional<at::Layout> layout,
    std::optional<at::Device> device, std::optional<bool> pinned) {
  check_options(layout, device, pinned);
  return at::detail::empty_strided_generic(sizes, strides, &allocator,
      c10::DispatchKeySet(c10::DispatchKey::PrivateUse1), c10::dtype_or_default(dtype));
}
at::Tensor host_alias(const at::Tensor& tensor) {
  TORCH_CHECK(tensor.is_cpu() || tensor.device().is_privateuseone(), "Atlas cannot access another accelerator");
  TORCH_CHECK(tensor.layout() == at::kStrided && !tensor.is_conj() && !tensor.is_neg(),
      "Atlas host bridge requires dense strided tensors without math bits");
  if (tensor.is_cpu()) return tensor;
  return at::from_blob(tensor.data_ptr(), tensor.sizes(), tensor.strides(), tensor.options().device(at::kCPU));
}
at::Tensor copy_from(const at::Tensor& src, const at::Tensor& dst, bool non_blocking) {
  auto host_dst = host_alias(dst);
  host_dst.copy_(host_alias(src), false);
  return dst;
}
at::Tensor copy_from_and_resize(const at::Tensor& src, const at::Tensor& dst) {
  TORCH_CHECK(src.sizes() == dst.sizes(), "Atlas diagnostic copy requires a pre-sized destination");
  return copy_from(src, dst, false);
}
at::Tensor view(const at::Tensor& self, c10::SymIntArrayRef size) {
  return at::cpu::view_symint(self, size);
}
at::Tensor as_strided(const at::Tensor& self, c10::SymIntArrayRef size,
    c10::SymIntArrayRef stride, std::optional<c10::SymInt> offset) {
  return at::cpu::as_strided_symint(self, size, stride, offset);
}
at::Tensor reshape_alias(const at::Tensor& self, c10::SymIntArrayRef size, c10::SymIntArrayRef stride) {
  return at::cpu::_reshape_alias_symint(self, size, stride);
}
at::Tensor& add_out(const at::Tensor& a, const at::Tensor& b, const at::Scalar& alpha, at::Tensor& out) {
  auto result = at::add(host_alias(a), host_alias(b), alpha);
  TORCH_CHECK(out.sizes() == result.sizes(), "Atlas add.out requires a correctly sized output");
  auto dst = host_alias(out);
  dst.copy_(result);
  return out;
}
void fallback(const c10::OperatorHandle& op, torch::jit::Stack* stack) {
  const auto name = c10::toString(op.operator_name());
  TORCH_CHECK(name == "aten::sin.out" || name == "aten::mm.out",
      "ATLAS_EXPLORATION_DENIED: ", name, "; CPU fallback allowlist is sin.out, mm.out");
  at::native::cpu_fallback(op, stack, true);
}
at::Tensor& store_result(const at::Tensor& result, at::Tensor& out) {
  TORCH_CHECK(out.sizes() == result.sizes(), "Atlas implementation requires a correctly sized output");
  auto dst = host_alias(out);
  dst.copy_(result);
  return out;
}
at::Tensor& mm_out(const at::Tensor& a, const at::Tensor& b, at::Tensor& out) {
  return store_result(at::mm(host_alias(a), host_alias(b)), out);
}
at::Tensor& mul_out(const at::Tensor& a, const at::Tensor& b, at::Tensor& out) {
  return store_result(at::mul(host_alias(a), host_alias(b)), out);
}
at::Tensor& clamp_min_out(const at::Tensor& a, const at::Scalar& min, at::Tensor& out) {
  return store_result(at::clamp_min(host_alias(a), min), out);
}
at::Tensor relu(const at::Tensor& a) {
  return at::clamp_min(a, 0);
}
at::Tensor& cat_out(const at::ITensorListRef& tensors, int64_t dim, at::Tensor& out) {
  std::vector<at::Tensor> hosts;
  for (const auto& tensor : tensors) hosts.push_back(host_alias(tensor));
  return store_result(at::cat(hosts, dim), out);
}
}
TORCH_LIBRARY_IMPL(aten, PrivateUse1, m) {
  m.impl("empty.memory_format", atlas::empty);
  m.impl("empty_strided", atlas::empty_strided);
  m.impl("_copy_from", atlas::copy_from);
  m.impl("_copy_from_and_resize", atlas::copy_from_and_resize);
  m.impl("view", atlas::view);
  m.impl("as_strided", atlas::as_strided);
  m.impl("_reshape_alias", atlas::reshape_alias);
  m.impl("unfold", at::native::unfold);
  const char* profile = std::getenv("ATLAS_REFERENCE_PROFILE");
  if (profile && std::string(profile) == "add-out") m.impl("add.out", atlas::add_out);
  const std::string selected = profile ? profile : "foundation";
  if (selected == "mm-out" || selected == "mm-relu") m.impl("mm.out", atlas::mm_out);
  if (selected == "mm-relu") {
    m.impl("relu", atlas::relu);
    m.impl("clamp_min.out", atlas::clamp_min_out);
  }
  if (selected == "mul-out") m.impl("mul.out", atlas::mul_out);
  if (selected == "cat-out") m.impl("cat.out", atlas::cat_out);
}
TORCH_LIBRARY_IMPL(_, PrivateUse1, m) {
  const char* policy = std::getenv("ATLAS_REFERENCE_POLICY");
  if (policy && std::string(policy) == "explore")
    m.fallback(torch::CppFunction::makeFromBoxedFunction<&atlas::fallback>());
}
