// Dispatch Atlas v2 diagnostic event sink. Tensor values are never inspected.
namespace {
std::atomic<int64_t> atlas_sequence{0};
std::mutex atlas_output_mutex;
thread_local int64_t atlas_parent = -1;
std::string atlas_quote(const std::string& value) {
  std::ostringstream out;
  out << '"';
  for (unsigned char ch : value) {
    if (ch == '"' || ch == '\\') out << '\\' << ch;
    else if (ch == '\n') out << "\\n";
    else if (ch == '\r') out << "\\r";
    else if (ch == '\t') out << "\\t";
    else if (ch < 32) out << "?";
    else out << ch;
  }
  out << '"';
  return out.str();
}
template <typename T> std::string atlas_string(const T& value) {
  std::ostringstream out; out << value; return out.str();
}
void atlas_emit(const std::string& path, const std::string& row) noexcept {
  try {
    std::lock_guard<std::mutex> lock(atlas_output_mutex);
    std::ofstream output(path, std::ios::app);
    output << row << '\n';
  } catch (...) { /* diagnostic I/O must not change operator semantics */ }
}
}
AtlasTraceGuard::AtlasTraceGuard(const char* kind, const OperatorHandle& op,
    DispatchKeySet keys, DispatchKey forced, bool is_forced) {
  const char* path = std::getenv("ATLAS_TRACE_FILE");
  if (!path || !*path) return;
  path_ = path;
  id_ = atlas_sequence.fetch_add(1);
  parent_ = atlas_parent;
  exceptions_ = std::uncaught_exceptions();
  const auto tls = c10::impl::tls_local_dispatch_key_set();
  const auto key = is_forced ? forced : keys.highestPriorityTypeId();
  std::ostringstream out;
  out << "{\"event\":\"enter\",\"id\":" << id_
      << ",\"parent\":" << parent_ << ",\"pid\":" << getpid()
      << ",\"thread\":" << atlas_quote(atlas_string(std::this_thread::get_id()))
      << ",\"kind\":" << atlas_quote(kind)
      << ",\"op\":" << atlas_quote(toString(op.operator_name()))
      << ",\"key\":" << atlas_quote(toString(key))
      << ",\"keyset\":" << atlas_quote(atlas_string(keys))
      << ",\"tls_included\":" << atlas_quote(atlas_string(tls.included_))
      << ",\"tls_excluded\":" << atlas_quote(atlas_string(tls.excluded_)) << "}";
  atlas_emit(path_, out.str());
  atlas_parent = id_;
}
void AtlasTraceGuard::selected() const noexcept {
  if (id_ < 0) return;
  atlas_emit(path_, "{\"event\":\"selected\",\"id\":" + std::to_string(id_) + "}");
}
AtlasTraceGuard::~AtlasTraceGuard() noexcept {
  if (id_ < 0) return;
  const char* status = std::uncaught_exceptions() > exceptions_ ? "error" : "ok";
  atlas_emit(path_, "{\"event\":\"exit\",\"id\":" + std::to_string(id_) +
      ",\"status\":\"" + status + "\"}");
  atlas_parent = parent_;
}
