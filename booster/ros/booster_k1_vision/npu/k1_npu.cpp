// One YOLO context binary on the K1's Hexagon NPU (QNN 2.28, HTP v73), for ctypes (booster_k1_vision/npu.py).
// The graph takes one RGB image, CHW, and gives six tensors; 8- and 16-bit graphs both work.
// Build on the robot: npu/build.sh
#include <dlfcn.h>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iterator>
#include <string>
#include <vector>
#include "HTP/QnnHtpDevice.h"
#include "QnnInterface.h"
#include "System/QnnSystemInterface.h"

namespace {
struct Buffer { std::vector<uint8_t> data; size_t count = 0; };
size_t elementSize(Qnn_DataType_t t) {
  switch (t) {
    case QNN_DATATYPE_UFIXED_POINT_8: case QNN_DATATYPE_UINT_8: return 1;
    case QNN_DATATYPE_UFIXED_POINT_16: case QNN_DATATYPE_UINT_16: return 2;
    default: return 0;
  }
}
struct Npu {
  void *backendLib = nullptr, *systemLib = nullptr;
  QNN_INTERFACE_VER_TYPE q{};
  QNN_SYSTEM_INTERFACE_VER_TYPE s{};
  QnnSystemContext_Handle_t system = nullptr;
  Qnn_LogHandle_t log = nullptr;
  Qnn_BackendHandle_t backend = nullptr;
  Qnn_DeviceHandle_t device = nullptr;
  Qnn_ContextHandle_t context = nullptr;
  Qnn_GraphHandle_t graph = nullptr;
  QnnHtpDevice_PerfInfrastructure_t perf{};
  uint32_t powerId = 0;
  bool power = false;
  std::vector<uint8_t> binary;
  std::vector<Qnn_Tensor_t> in, out;
  std::vector<Buffer> inBuf, outBuf;
  ~Npu() {
    if (power) perf.destroyPowerConfigId(powerId);
    if (context) q.contextFree(context, nullptr);
    if (device) q.deviceFree(device);
    if (backend) q.backendFree(backend);
    if (log) q.logFree(log);
    if (system) s.systemContextFree(system);
    if (systemLib) dlclose(systemLib);
    // The backend library stays loaded: unloading it with its DSP session threads is not safe.
  }
};
std::string error;
bool bad(const char* what, Qnn_ErrorHandle_t e) {
  if (e == QNN_SUCCESS) return false;
  error = std::string(what) + " failed, QNN error " + std::to_string(QNN_GET_ERROR_CODE(e));
  return true;
}
// Copies of the binary's tensors, with memory of our own.
bool bind(const Qnn_Tensor_t* src, uint32_t n, std::vector<Qnn_Tensor_t>& dst, std::vector<Buffer>& buf) {
  dst.assign(src, src + n);
  buf.resize(n);
  for (uint32_t i = 0; i < n; ++i) {
    if (dst[i].version != QNN_TENSOR_VERSION_1 && dst[i].version != QNN_TENSOR_VERSION_2) { error = "tensor version"; return false; }
    Qnn_TensorV1_t& t = dst[i].v1;  // v2 begins with the same fields
    size_t size = elementSize(t.dataType);
    if (!size || t.quantizeParams.quantizationEncoding != QNN_QUANTIZATION_ENCODING_SCALE_OFFSET) { error = "tensor type"; return false; }
    buf[i].count = 1;
    for (uint32_t d = 0; d < t.rank; ++d) buf[i].count *= t.dimensions[d];
    buf[i].data.assign(buf[i].count * size, 0);
    t.memType = QNN_TENSORMEMTYPE_RAW;
    t.clientBuf.data = buf[i].data.data();
    t.clientBuf.dataSize = static_cast<uint32_t>(buf[i].data.size());
  }
  return true;
}
// Clocks may follow the load, up to the nominal voltage. Held at TURBO the whole robot hung three times
// on 2026-12-31 with the soccer stack running; whether that was the cause is not proven.
// Failure here only costs time.
void moderateClocks(Npu& n) {
  QnnDevice_Infrastructure_t infra = nullptr;
  if (n.q.deviceGetInfrastructure(&infra) != QNN_SUCCESS || !infra) return;
  auto* h = static_cast<QnnHtpDevice_Infrastructure_t*>(infra);
  if (h->infraType != QNN_HTP_DEVICE_INFRASTRUCTURE_TYPE_PERF) return;
  n.perf = h->perfInfra;
  if (n.perf.createPowerConfigId(0, 0, &n.powerId) != QNN_SUCCESS) return;
  n.power = true;
  QnnHtpPerfInfrastructure_PowerConfig_t c;
  std::memset(&c, 0, sizeof c);
  c.option = QNN_HTP_PERF_INFRASTRUCTURE_POWER_CONFIGOPTION_DCVS_V3;
  auto& d = c.dcvsV3Config;
  d.contextId = n.powerId;
  d.setDcvsEnable = 1; d.dcvsEnable = 1;
  d.powerMode = QNN_HTP_PERF_INFRASTRUCTURE_POWERMODE_ADJUST_UP_DOWN;
  d.setSleepLatency = 1; d.sleepLatency = 1000;
  d.setBusParams = 1; d.setCoreParams = 1;
  d.busVoltageCornerMin = DCVS_VOLTAGE_VCORNER_SVS;
  d.busVoltageCornerTarget = d.busVoltageCornerMax = DCVS_VOLTAGE_VCORNER_NOM;
  d.coreVoltageCornerMin = DCVS_VOLTAGE_VCORNER_SVS;
  d.coreVoltageCornerTarget = d.coreVoltageCornerMax = DCVS_VOLTAGE_VCORNER_NOM;
  const QnnHtpPerfInfrastructure_PowerConfig_t* list[] = {&c, nullptr};
  n.perf.setPowerConfig(n.powerId, list);
}
bool open(Npu& n, const char* file, const char* libs) {
  std::ifstream f(file, std::ios::binary);
  n.binary.assign(std::istreambuf_iterator<char>(f), {});
  if (n.binary.empty()) { error = std::string("cannot read ") + file; return false; }
  const std::string dir(libs);
  n.backendLib = dlopen((dir + "/libQnnHtp.so").c_str(), RTLD_NOW | RTLD_LOCAL);
  if (n.backendLib) n.systemLib = dlopen((dir + "/libQnnSystem.so").c_str(), RTLD_NOW | RTLD_LOCAL);
  if (!n.systemLib) { error = dlerror(); return false; }
  using GetQnn = Qnn_ErrorHandle_t (*)(const QnnInterface_t***, uint32_t*);
  using GetSystem = Qnn_ErrorHandle_t (*)(const QnnSystemInterface_t***, uint32_t*);
  auto getQnn = reinterpret_cast<GetQnn>(dlsym(n.backendLib, "QnnInterface_getProviders"));
  auto getSystem = reinterpret_cast<GetSystem>(dlsym(n.systemLib, "QnnSystemInterface_getProviders"));
  const QnnInterface_t** qp = nullptr; const QnnSystemInterface_t** sp = nullptr; uint32_t qn = 0, sn = 0;
  if (!getQnn || !getSystem || getQnn(&qp, &qn) || getSystem(&sp, &sn) || !qn || !sn) { error = "no QNN interface"; return false; }
  if (qp[0]->apiVersion.coreApiVersion.major != QNN_API_VERSION_MAJOR ||
      qp[0]->apiVersion.coreApiVersion.minor < QNN_API_VERSION_MINOR) { error = "QNN library older than the headers"; return false; }
  n.q = qp[0]->QNN_INTERFACE_VER_NAME;
  n.s = sp[0]->QNN_SYSTEM_INTERFACE_VER_NAME;

  const QnnSystemContext_BinaryInfo_t* info = nullptr; Qnn_ContextBinarySize_t infoSize = 0;
  if (bad("systemContextCreate", n.s.systemContextCreate(&n.system)) ||
      bad("systemContextGetBinaryInfo", n.s.systemContextGetBinaryInfo(n.system, n.binary.data(), n.binary.size(), &info, &infoSize))) return false;
  QnnSystemContext_GraphInfo_t* g = nullptr; uint32_t graphs = 0;
  if (info->version == QNN_SYSTEM_CONTEXT_BINARY_INFO_VERSION_1) { g = info->contextBinaryInfoV1.graphs; graphs = info->contextBinaryInfoV1.numGraphs; }
  else if (info->version == QNN_SYSTEM_CONTEXT_BINARY_INFO_VERSION_2) { g = info->contextBinaryInfoV2.graphs; graphs = info->contextBinaryInfoV2.numGraphs; }
  else if (info->version == QNN_SYSTEM_CONTEXT_BINARY_INFO_VERSION_3) { g = info->contextBinaryInfoV3.graphs; graphs = info->contextBinaryInfoV3.numGraphs; }
  if (graphs != 1) { error = "expected one graph"; return false; }
  const QnnSystemContext_GraphInfoV1_t& gi = g->graphInfoV1;  // the later versions begin with the same fields
  if (gi.numGraphInputs != 1 || !bind(gi.graphInputs, 1, n.in, n.inBuf) ||
      !bind(gi.graphOutputs, gi.numGraphOutputs, n.out, n.outBuf)) { if (error.empty()) error = "expected one input"; return false; }

  if (bad("logCreate", n.q.logCreate(nullptr, QNN_LOG_LEVEL_ERROR, &n.log)) ||
      bad("backendCreate", n.q.backendCreate(n.log, nullptr, &n.backend)) ||
      bad("deviceCreate", n.q.deviceCreate(n.log, nullptr, &n.device)) ||
      bad("contextCreateFromBinary", n.q.contextCreateFromBinary(n.backend, n.device, nullptr, n.binary.data(), n.binary.size(), &n.context, nullptr)) ||
      bad("graphRetrieve", n.q.graphRetrieve(n.context, gi.graphName, &n.graph))) return false;
  moderateClocks(n);
  return true;
}
}  // namespace

extern "C" {
const char* k1_npu_error() { return error.c_str(); }
void* k1_npu_open(const char* file, const char* libs) {
  error.clear();
  auto* n = new Npu;
  if (open(*n, file, libs)) return n;
  delete n;
  return nullptr;
}
void k1_npu_close(void* p) { delete static_cast<Npu*>(p); }
int k1_npu_outputs(void* p) { return static_cast<int>(static_cast<Npu*>(p)->out.size()); }
const char* k1_npu_name(void* p, int i) { return static_cast<Npu*>(p)->out[i].v1.name; }
int k1_npu_size(void* p, int i) { auto* n = static_cast<Npu*>(p); return static_cast<int>(i < 0 ? n->inBuf[0].count : n->outBuf[i].count); }
// image: H x W x 3, RGB, 8 bit. out[i]: k1_npu_size(p, i) floats. 0 on success.
int k1_npu_run(void* p, const uint8_t* image, int pixels, float** out) {
  Npu& n = *static_cast<Npu*>(p);
  if (static_cast<size_t>(pixels) * 3 != n.inBuf[0].count) { error = "image size"; return 1; }
  if (elementSize(n.in[0].v1.dataType) == 1) {
    uint8_t* d = n.inBuf[0].data.data();
    for (int i = 0; i < pixels; ++i) for (int c = 0; c < 3; ++c) d[c * pixels + i] = image[3 * i + c];
  } else {
    auto* d = reinterpret_cast<uint16_t*>(n.inBuf[0].data.data());
    for (int i = 0; i < pixels; ++i) for (int c = 0; c < 3; ++c) d[c * pixels + i] = static_cast<uint16_t>(image[3 * i + c] * 257);
  }
  if (bad("graphExecute", n.q.graphExecute(n.graph, n.in.data(), 1, n.out.data(), static_cast<uint32_t>(n.out.size()), nullptr, nullptr))) return 1;
  for (size_t t = 0; t < n.out.size(); ++t) {
    const auto& e = n.out[t].v1.quantizeParams.scaleOffsetEncoding;
    const size_t count = n.outBuf[t].count;
    if (elementSize(n.out[t].v1.dataType) == 1) {
      const uint8_t* s = n.outBuf[t].data.data();
      for (size_t i = 0; i < count; ++i) out[t][i] = (static_cast<int32_t>(s[i]) + e.offset) * e.scale;
    } else {
      const auto* s = reinterpret_cast<const uint16_t*>(n.outBuf[t].data.data());
      for (size_t i = 0; i < count; ++i) out[t][i] = (static_cast<int32_t>(s[i]) + e.offset) * e.scale;
    }
  }
  return 0;
}
}
