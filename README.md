# Dispatch Atlas

用于理解 PyTorch 算子注册与 Dispatcher 关系的静态浏览器。固定 **PyTorch 2.13.0 CPU**，独立于 `torch_dfu`；网页不加载或调用后端扩展。

仓库包含可直接浏览的真实数据快照：**3,110 个 ATen 重载、385 条 structured delegate 声明、8 个 CPU 执行案例**。默认查看 `aten::add.Tensor`，可继续点击其 `aten::add.out` delegate，对比两者的 PrivateUse1 表项。

在线网站：<https://fei-zzz.github.io/dispatch-atlas/>  
GitHub 仓库：<https://github.com/fei-zzz/dispatch-atlas>

## V2 调用链工作台

首页：[调用链工作台](https://fei-zzz.github.io/dispatch-atlas/)。[API 签名与信息](https://fei-zzz.github.io/dispatch-atlas/operators.html) 默认展示 ATen schema 的参数、默认值、关键字限制、返回值及重载，注册和源码信息作为辅助视图。ATen schema 不等同于 Python API 签名。旧 `traces.html` 链接继续可用，旧首页 `#op=...` 链接自动转到信息页。

- 按实际运行展开 Dispatcher 调用与 redispatch，查看 keyset、TLS、注册来源和失败位置。
- 对照 CPU、PrivateUse1 严格模式、增加实现后的配置和显式 CPU fallback。
- 汇总已观察到的后端缺口，排除已识别 CPU fallback 内部依赖；比较两次运行的事件计数差异。
- 网站专注于浏览预先采集的数据，不提供本地文件导入，也不在浏览器执行脚本。
- 170 种场景、346 组真实运行、3,223 个 Dispatcher 事件；新增卷积池化、上采样、注意力、损失、排序、创建转换和原地操作。
- 三栏工作台：左侧场景目录、中间调用树、右侧事件证据；支持分类筛选、失败路径定位、关联调用链导航和事件深链接。
- 搜索分为“案例入口”和“链内算子”，默认不匹配内部依赖；名称归一化、完整词优先与无结果时的前缀匹配避免无关结果，目录和运行选择框同步切换。
- 删除运行注册表原文；发布数据移除绝对本机路径、Python 堆栈与进程标识，CI 检查包括 gzip 分片的隐私回归。

构建、采集自定义脚本和证据边界见 [trace/README.md](trace/README.md)。内置运行仅覆盖指定输入的 eager、no_grad、dense strided 场景，不输出无条件的后端必做清单。

## 本地启动

需要 Node.js 20+。无 npm 依赖，不需要 `npm install`，浏览快照也不需要 Python。

在本项目目录运行：

```powershell
npm run dev
```

打开 <http://127.0.0.1:4173>。也可直接运行 `node scripts/serve.mjs public`。使用 Ctrl+C 停止。服务器只绑定本机，设置 `PORT` 可更换端口。

不要双击 HTML：浏览器需要通过 HTTP 读取 JSON 和 gzip 分片。使用支持 `DecompressionStream` 的现代 Chrome、Edge、Firefox 或 Safari。

## 已实现

- 搜索算子名称和 schema，按完整重载浏览；支持 PrivateUse1 表项状态与 Composite 注册筛选。
- 局部关系图：目标 key、CPU、PrivateUse1、AutogradPrivateUse1、BackendSelect 的有效入口，并解释每种表项的含义。
- 直接注册与 computed table 分开显示，保留 alias、inactive、fallthrough、PyTorch 原始类别及完整 dump。
- 从 wheel 配套 `native_functions.yaml` 提取显式实现名称、structured delegate 和源码行号。
- 根据实际构建 commit 生成源码链接；构建生成文件不伪造 GitHub 链接。
- CPU Profiler 场景：add、repeat、两种 reshape、stack、flatten、linear、mm。按实际事件父子关系展示调用树。
- 深链接保留算子、视图和目标 key；支持 schema 复制、当前算子 JSON 导出、键盘搜索与标签切换。
- 快照来源、构建配置、导出时间和 YAML SHA256 可在“快照信息”查看。

## 必须保留的语义边界

1. 图中的横线是 **key 到有效入口的映射**，不是固定执行顺序或完整 dispatch-key trace。
2. **Composite 入口不等于后端已经支持**。内部依赖、输入限制、别名、原地语义和反向支持仍需验证。
3. “无表项”仅表示当前快照此 key 缺少入口。实际调用是否到达这个 key，取决于输入、TLS、模式和 redispatch 等。
4. backend fallback 不一定是 CPU fallback；fallthrough 不是计算实现。
5. structured delegate 是 **torchgen 的显式声明关系**，不直接当成已观测的 eager 子算子调用。
6. CPU Profiler 事件名通常不含重载。点击事件只搜索候选重载，不伪造精确重载关系。
7. 本版没有全量 Composite 函数体依赖分析、完整 C++ 调用栈或 CPU DispatchStub/指令集选择，也不把 `torch._decomp` 当作 eager Composite 图。
8. 数据范围是 `import torch` 后已注册的 `aten::` 算子，非所有第三方 namespace 或任意扩展加载状态。

因此本版可用于定位入口、查看证据和辅助接入决策，不输出无条件的“必须 impl 列表”。

## 重新导出

使用独立的 Python 3.12 CPU 环境。导出器无额外 Python 依赖，严格拒绝非 2.13.0、CUDA/ROCm 构建和检测到的已重命名 PrivateUse1 后端。导入 torch 前关闭设备后端自动加载。

```bash
python -m venv .venv
# Linux/WSL: source .venv/bin/activate
# Windows: .venv\Scripts\Activate.ps1
python -m pip install -r requirements-export.txt
python scripts/export_snapshot.py --with-traces
```

也可使用已有的 `2.13.0+cpu` 环境，无需重复安装。`--output <directory>` 指定输出目录；不传 `--with-traces` 会生成不含执行案例的注册快照。不要在同时有浏览器读取的生产目录中重新导出；先导出到暂存目录并验证，再整体替换网站。

随仓库提供的快照使用 WSL Ubuntu-24.04、Python 3.12 和 PyTorch 2.13.0+cpu 生成。可在其他兼容 CPU 环境中运行同一导出脚本。

导出不会执行全量算子，只查询注册信息；执行案例使用脚本中明确构造的 CPU 输入。所有时间戳保存在 UTC，具体构建信息以快照 metadata 为准。

## 数据与实现结构

```text
public/
  index.html, style.css, app.mjs, model.mjs
  data/
    index.json             # 元数据、可搜索目录、分片映射
    ops/00.json.gz ...     # 32 个按名称哈希分片的完整算子记录
    scenarios.json         # 实际 CPU Profiler 事件树
scripts/
  export_snapshot.py       # PyTorch 运行时导出与场景执行
  snapshot_model.py        # dump 解析和显式源码元数据提取
  serve.mjs, build.mjs     # 无依赖本地服务器与静态构建
  verify.mjs              # 全量数据完整性校验
tests/
  model.test.mjs
  test_snapshot_model.py
```

格式版本为 `metadata.format_version = 1`。一个算子记录含 `schema`、`registrations`、`computed`、`native`、`raw_dump`、`raw_table`。`execution_verified: false` 表示未据此验证后端支持，不否认另有 CPU 场景观测。

直接注册来自 `_dispatch_dump`，有效表项来自 `_dispatch_dump_table`，schema 来自 `_dispatch_find_schema_or_throw`。这些是 PyTorch 内部诊断 API，升级版本时必须重新检查解析规则。未知表项类型保留为 `other`，未知表格行格式直接中止导出。

源码提取器只识别 `- func:` 块及显式字段，完整 YAML 块同时保留；不尝试实现通用 YAML 解析或重写 torchgen 默认逻辑。

## 验证和部署

```bash
npm test
npm run verify
python -m unittest discover -s tests -p test_snapshot_model.py
npm run build
npm run preview
```

`verify` 检查全部分片、目录一致性、schema、分类、delegate 目标、场景树，以及 computed table 的逐行无损还原。

`npm run build` 把 `public/` 复制到 `dist/`。将 **dist 的内容**部署到任意静态 HTTP 托管即可，无运行时后端、无外部字体/CDN。路径都是相对路径，支持子目录部署。`.mjs` 应以 JavaScript MIME 提供；`.json.gz` 可作为普通二进制文件提供，浏览器会解压，也兼容主机通过 `Content-Encoding: gzip` 自动解压。

### GitHub Actions 自动发布

`.github/workflows/pages.yml` 在每次推送到 `main` 时自动运行 JavaScript 测试、Python 解析器测试、全量快照校验和静态构建，然后发布到 GitHub Pages。Pull request 只测试和构建，不发布；也可在 Actions 页面手动运行工作流。

仓库的 Settings → Pages → Source 使用 **GitHub Actions**。工作流使用 GitHub 提供的临时令牌与 OIDC，不需要额外保存个人访问令牌。

CI 使用已提交的 PyTorch 2.13.0 数据快照，不安装 PyTorch，也不会自动升级或重新生成数据。更新数据时，在固定版本的 CPU 环境运行导出器，将 `public/data/` 的更新提交并推送即可。发布时整体替换构建产物，避免旧索引与新分片混用。

## 后续扩展方向

- 加载后端前后两个注册快照的差异视图。
- 绑定具体输入条件、附源码证据的 Composite 依赖标注。
- 目标模型或工作负载的算子需求与后端覆盖差集。
- 扩展训练、更多输入组合和后端能力配置的真实 dispatch/redispatch 轨迹。

PyTorch 源码和元数据归 PyTorch 贡献者所有；参见 `THIRD_PARTY_NOTICES.md`。
