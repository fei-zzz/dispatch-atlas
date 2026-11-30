// Dispatch Atlas v2: diagnostic-only instrumentation, not a production build.
class OperatorHandle;
class TORCH_API AtlasTraceGuard {
 public:
  AtlasTraceGuard(const char* kind, const OperatorHandle& op, DispatchKeySet keys,
                  DispatchKey forced = DispatchKey::Undefined, bool is_forced = false);
  ~AtlasTraceGuard() noexcept;
  void selected() const noexcept;
 private:
  int64_t id_ = -1;
  int64_t parent_ = -1;
  int exceptions_ = 0;
  std::string path_;
};
