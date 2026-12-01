# Dispatch Atlas

**面向 PyTorch PrivateUse1 后端接入的算子调用链与 API 信息浏览器。**

一个 Python API 可能经过多层分发、组合实现和子算子调用。Dispatch Atlas 将真实运行中的 Dispatcher 事件组织成可交互的调用树，并提供 ATen 签名、注册表和源码声明，帮助后端开发者理解实际执行路径、定位失败位置，判断下一步需要适配什么。

项目固定使用 **PyTorch 2.13.0**，独立于其他第三方后端工程。网站是纯静态应用，浏览预先采集的快照，无需安装 PyTorch 或连接推理服务。

[打开调用链工作台](https://fei-zzz.github.io/dispatch-atlas/) · [查询 API 签名与信息](https://fei-zzz.github.io/dispatch-atlas/operators.html) · [追踪与数据采集文档](trace/README.md)

## 核心功能

### 探索真实调用链

- 按场景、分类和后端查找运行案例，分别搜索脚本入口或实际执行过的链内算子。
- 展开 `call` 与 `redispatch` 的嵌套关系，查看 dispatch key、有效 keyset、线程局部状态、注册来源和执行结果。
- 定位分发缺口与失败传播路径，搜索节点时保留祖先上下文。
- 在关联的 CPU、PrivateUse1、补充实现或回退策略案例之间切换，并返回原案例与选中节点。
- 通过悬浮提示理解术语，通过深链接分享具体案例和事件。

### 查询 API 签名与算子信息

- 按 ATen 重载浏览 schema、参数类型、默认值、关键字限制和返回值。
- 查看同名重载、存储别名与写入标记，并复制签名或导出算子记录。
- 查询直接注册、有效分发表、Composite 入口和 structured delegate 声明。
- 查看源码元数据，并跳转到调用链工作台查找该算子的实际运行事件。

这里展示的是 **ATen Dispatcher schema**，不等同于 `torch` Python API 的签名。

## 从哪里开始

1. 打开首页，搜索一个感兴趣的场景，例如 `add`、`reshape` 或 `conv2d`。
2. 选择 PrivateUse1 严格模式案例，展开执行调用树；若执行失败，点击“失败路径”定位相关节点。
3. 选择节点，在右侧检查入口来源、查找结果与执行状态，区分缺少表项和实现内部抛错。
4. 使用关联入口查看 CPU 路径、输入变体或补充实现后的运行，观察实际路径如何变化。
5. 需要查阅参数或注册依据时，进入“API 签名与信息”。

例如，`add` 的基础参考后端案例会经过组合实现并在 `aten::add.out` 处遇到缺口；切换到补充 `add.out` 的案例，可以继续查看实现加入后的完整运行路径。

## 数据来源与覆盖范围

仓库随附可直接浏览的数据，无需先执行采集：

<!-- coverage:start -->
| 数据 | 内容 |
| --- | --- |
| Dispatcher 运行快照 | 192 种场景、416 组运行、3,778 个事件 |
| 运行配置 | 192 组 CPU 基线、192 组基础严格模式、30 组补充实现、2 组受限 CPU 回退 |
| 运行结果 | 253 组通过 CPU 结果校验、161 组观察到查找缺口、2 组实现执行报错 |
| 算子信息快照 | 3,110 个 ATen 重载、385 条 structured delegate 声明 |
| 辅助 CPU Profiler 数据 | 8 个执行案例的事件树 |
<!-- coverage:end -->

场景涵盖视图与拷贝、索引与散射、逐元素运算、归约归一化、矩阵运算、激活、卷积池化、上采样、注意力、损失函数和组合脚本。

输入条件变体覆盖多种 dtype、零维与空张量、广播、非连续输入和归约维度。实现配置包括加法、矩阵乘法、矩阵乘法接 ReLU、乘法与拼接；同一脚本可沿基础注册、补充实现后的新缺口及成功运行逐步探索，详情见 [配置与采集说明](trace/README.md#运行配置)。

调用链来自固定源码构建中的 Dispatcher 插桩。PrivateUse1 参考后端使用主机内存和少量基础实现，用于展示接入机制；它不是硬件后端。算子信息页来自独立 CPU 注册快照，两种数据各自保留构建来源，不能视为同一次运行的证据。

公开数据经过脱敏，移除本机绝对路径、原始运行注册表、Python 堆栈与进程标识。CI 检查 JSON 和压缩分片，防止这些信息重新进入发布产物。

### 如何理解结果

- **缺口**：本次实际查找没有找到可用入口。失败后未执行的依赖仍未知。
- **实现报错**：已经找到入口，但执行抛错；不等同于缺少注册。
- **通过**：本次输入运行完成，不代表所有形状、dtype 或训练模式都已支持。
- **Composite**：存在组合实现，其可用性仍取决于下层算子、基础设施和输入条件。
- **CPU 回退**：可能使运行继续，但不代表后端已经提供原生计算实现。

调用树记录经过插桩边界的分发事件，不是完整 C++ 调用栈，也不展示设备内核内部或 CPU 指令集选择。静态分发表是 key 到入口的映射，structured delegate 是代码生成声明，二者都不能直接当作实际调用顺序。

内置案例覆盖指定输入下的 eager、`no_grad`、dense strided 执行，不涵盖训练、稀疏、量化、编译模式或所有输入分支。因此，项目用于提供接入分析证据，不生成无条件的“后端必须实现算子清单”。

## 本地运行

需要 **Node.js 20+** 和支持 `DecompressionStream` 的现代浏览器。项目没有 npm 依赖，浏览快照不需要 Python。

```bash
git clone https://github.com/fei-zzz/dispatch-atlas.git
cd dispatch-atlas
npm run dev
```

打开 [http://127.0.0.1:4173](http://127.0.0.1:4173)。使用 `Ctrl+C` 停止服务器，设置 `PORT` 环境变量可更换端口。请通过 HTTP 访问，不要直接双击 HTML 文件。

## 更新数据

统计表由 `node scripts/coverage.mjs` 从快照生成，CI 会检查文档与数据一致。

### 采集 Dispatcher 调用链

需要独立的 Linux / WSL、Python 3.12 和固定版本的插桩 PyTorch 构建。构建环境、参考后端配置、内置场景和自定义脚本的采集方法见 [追踪与数据采集文档](trace/README.md)。

新增场景应提供确定性的输入与 CPU 参考结果，分别采集 CPU 和 PrivateUse1 路径，并通过完整性、结果校验与脱敏检查后提交快照。网页只浏览已发布的数据，不在浏览器运行脚本或导入本地追踪包。

### 导出算子信息快照

使用独立的 Python 3.12 环境安装固定 CPU 版本：

```bash
python -m venv .venv
# Linux / WSL: source .venv/bin/activate
# Windows PowerShell: .venv\Scripts\Activate.ps1
python -m pip install -r requirements-export.txt
python scripts/export_snapshot.py --with-traces --output ./snapshot-output
```

导出器读取 schema、直接注册、有效分发表和配套 `native_functions.yaml`；`--with-traces` 同时采集辅助 CPU Profiler 案例。它不会生成 Dispatcher 插桩调用链，也不会执行全量算子。检查暂存输出后，再更新 `public/data/` 中对应文件，保留独立采集的 `traces.json`。

数据格式和解析逻辑绑定 PyTorch 2.13.0，使用内部诊断 API；升级版本需要重新检查解析规则，不能只替换版本号。

## 项目结构

```text
public/
  index.html                   # 调用链首页
  traces.html                  # 兼容的调用链入口
  trace-app.mjs, trace-model.mjs
  trace-help.mjs, trace.css     # 术语说明与工作台样式
  operators.html               # API 签名与算子信息页
  app.mjs, model.mjs, schema.mjs
  data/
    traces.json             # Dispatcher 真实运行快照
    index.json, ops/*.json.gz  # 算子目录与完整记录
    scenarios.json            # 辅助 CPU Profiler 数据
scripts/
  collect_traces.py            # 隔离子进程采集调用链
  trace_scenarios*.py          # 内置脚本场景
  trace_variants.py            # 独立输入工厂与条件变体
  coverage.mjs                # 从数据生成 README 统计
  trace_model.py, trace_privacy.py
  export_snapshot.py, snapshot_model.py
  build_trace.sh, patch_torch.py
  serve.mjs, build.mjs, verify.mjs
trace/                        # Dispatcher 插桩、参考后端及采集文档
tests/                        # 前端模型、schema、解析器与脱敏测试
.github/workflows/pages.yml    # 自动检查、构建与发布
```

## 检查与部署

```bash
npm test
npm run verify
python -m unittest discover -s tests -p 'test_*.py'
npm run build
npm run preview
```

`verify` 检查算子分片、schema、delegate 目标、注册表还原、运行事件完整性、构建来源和公开数据脱敏。Python 测试需要 Python 环境，但不需要安装 PyTorch。

构建将 `public/` 复制到 `dist/`，可将 **dist 目录中的内容**部署到静态 HTTP 托管。站点使用相对路径，支持子目录部署；服务器应为 `.mjs` 提供 JavaScript MIME 类型。`.json.gz` 支持浏览器解压，也兼容服务器通过 `Content-Encoding: gzip` 解压。

仓库通过 GitHub Actions 自动发布到 GitHub Pages：推送到 `main` 后运行测试、数据校验和构建，成功后发布；Pull request 只检查和构建。仓库的 **Settings → Pages → Source** 应设为 **GitHub Actions**。

CI 使用已提交的快照，不安装 PyTorch，也不自动重新采集数据。

## 参与贡献

欢迎补充真实运行场景、改进分发解释或修复界面问题。反馈时请附上案例或算子的深链接、输入条件、预期行为和实际结果。提交数据变更时，请同时提供可复现的采集脚本与来源，保留观察结果和推断之间的区别，并避免包含本机路径或私人信息。

## 许可证

Copyright © 2026 fei-zzz。

除另有声明的第三方内容外，Dispatch Atlas 采用 **GNU General Public License v3.0 only（SPDX: GPL-3.0-only）**。完整条款见 [LICENSE](LICENSE)，项目版权与授权声明见 [COPYRIGHT](COPYRIGHT)。

允许使用、修改和商业使用。分发受本许可证覆盖的修改版本时，须按 GPLv3 授权并依照条款向接收者提供对应源码，保留版权与许可声明，标明修改及日期。仅私下修改、不分发时，不要求公开源码。项目不提供任何担保，具体权利与义务以许可证全文为准。

PyTorch 源码、元数据及其他第三方内容保留各自原有的版权和许可；项目许可证不替代这些声明。详情见 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) 和 [PyTorch 许可证](public/data/PYTORCH_LICENSE.txt)。
