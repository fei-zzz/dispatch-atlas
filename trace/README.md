# Dispatcher 追踪与 PrivateUse1 参考后端

V2 从固定 `v2.13.0` 源码构建独立的 CPU PyTorch，在 `Dispatcher::call`、`redispatch`、`callBoxed`、`redispatchBoxed` 和 `callBoxedForDispatchKey` 记录 enter / selected / exit。安装在专用环境中，不替换业务环境的 torch。

## 构建（Linux / WSL，Python 3.12）

需要 C++ 编译器、Git、足够的内存和磁盘空间。首次构建较慢，后续复用构建目录。

```bash
export ATLAS_BUILD_ROOT="$HOME/workspaces/dispatch-atlas-build"
mkdir -p "$ATLAS_BUILD_ROOT"
python3.12 -m venv "$ATLAS_BUILD_ROOT/venv"
"$ATLAS_BUILD_ROOT/venv/bin/pip" install cmake ninja numpy pyyaml 'setuptools>=77,<82' wheel packaging typing-extensions sympy filelock networkx jinja2 fsspec requests six optree
git clone --depth 1 --branch v2.13.0 https://github.com/pytorch/pytorch.git "$ATLAS_BUILD_ROOT/pytorch"
git -C "$ATLAS_BUILD_ROOT/pytorch" submodule update --init --depth 1 -j 6
git -C "$ATLAS_BUILD_ROOT/pytorch" submodule update --init --recursive --depth 1 third_party/fbgemm
bash scripts/build_trace.sh
```

构建关闭 CUDA、ROCm、分布式及多种 CPU 加速库，不能把它的路径等同于任意官方 wheel。`atlas-build.json` 绑定上游 commit 和插桩指纹。补丁仅用于诊断，会增加运行开销，不能用追踪结果作性能比较。

## 采集内置案例

在项目根目录运行：

```bash
"$ATLAS_BUILD_ROOT/venv/bin/python" scripts/collect_traces.py --suite \
  --build-manifest "$ATLAS_BUILD_ROOT/atlas-build.json"
```

每个案例运行在独立子进程，初始化和结果校验位于采集区域外。输出 `public/data/traces-v2.json`，网站首页即调用链工作台，旧 `traces.html` 入口保留。成功案例会将结果转回 CPU 与期望值比较。采集失败不会用人工示例替代真实数据。

最新扩充 40 种场景，包括 gather、scatter、index_add、embedding、meshgrid、矩阵乘加、门控及其他激活、归约、交叉熵与残差组合。每种均有 CPU 和 PrivateUse1 严格模式的真实采集；输入转换和索引准备若写在表达式中，也会出现在调用树里，因此失败可能先发生在这些准备算子。

内置 170 种场景、346 组运行、3,223 个事件：视图与拷贝、切片与拼接、逐元素计算、比较逻辑、归约归一化、排序、创建转换、原地与输出操作、矩阵运算、卷积池化、上采样、注意力及损失函数。170 组 CPU 基线与 170 组严格模式参考后端逐场景对应，另有 4 组增加 add.out 实现后的案例和 2 组显式回退案例。记录输入 shape、stride、dtype、device 和执行模式；不涵盖训练、稀疏、量化、编译模式或所有输入分支。

205 组运行通过独立 CPU 结果校验，139 组展示实际 lookup 缺口，2 组卷积案例到达已注册的 `convolution_overrideable` 占位实现后明确抛错。后者不能标成无注册。原地操作的 CPU 期望值使用独立输入副本，避免实际结果与期望值共享存储导致误判。每个子进程独立采集；`--jobs 1` 可禁用默认的三进程并行采集。

## 参考后端

`reference_backend.cpp` 使用 PrivateUse1 标记的主机内存，实现分配、拷贝和少量 view 操作。它独立于 torch_dfu，不代表真实硬件支持。CPU fallback 所需的 `_copy_from_and_resize` 仅支持目标已具有正确尺寸的案例，尺寸改变会明确拒绝。

- `foundation / strict`：基础注册，没有全局后端 fallback；遇到未实现的实际分发入口时停止。
- `add-out / strict`：增加 `add.out` 的演示实现，其内部使用 CPU 主机别名计算；用于观察 structured delegate 路径如何改变。
- `foundation / explore`：只允许 `sin.out` 和 `mm.out` 进入 CPU fallback；其他入口明确报错。不能把 fallback 内部 CPU 工作计作 PrivateUse1 必须实现的算子。

view 操作通过直接 C++ 调用复用元数据实现；这些没有经过 Dispatcher 的内部调用不出现在调用树里。输入准备时的分配/拷贝依赖也不在内置案例的采集区域内，因此报告不等于后端启动所需全部注册。

## 采集自己的脚本

```bash
"$ATLAS_BUILD_ROOT/venv/bin/python" scripts/collect_traces.py \
  --backend external --backend-module my_backend --device privateuseone:0 \
  --script ./my_case.py --build-manifest "$ATLAS_BUILD_ROOT/atlas-build.json" \
  --output ./my-trace.json
```

脚本需要自行创建/迁移目标设备张量；`--device` 不会重写脚本。外部后端扩展需要针对这个插桩环境构建并可导入。strict/explore 只控制内置参考后端，外部后端使用自己的注册及 fallback 策略。本地脚本具有普通 Python 程序的执行权限，只运行可信代码。

导出结果保留为本地分析文件，网站不再提供文件导入。站点维护者通过审核、脱敏、校验及提交快照来更新内置目录。外部后端的 backend fallback 不会自动标成 CPU fallback。

## 如何理解证据

- **事件**证明本次运行进入了特定 Dispatcher 边界，包含 op 重载、keyset、TLS、父事件及完成状态。
- **selected**证明 kernel lookup 返回成功；不证明 kernel 最终执行成功。
- **注册来源**依据该子进程采集后的注册表关联，不是独立采集的函数指针；运行中动态更改注册不在支持范围内。
- **缺口**只表示此次运行在 PrivateUse1 lookup 失败。已选择 kernel 后抛出的错误保留在树中，但不会误报为没有注册。
- **关联调用链**只展示已采集的 CPU / PrivateUse1 对应路径、补充 add.out 前后、严格 / 允许回退策略，以及明确配置的输入变体。点击切换主调用树；“返回上一条调用链”恢复原案例、选中事件和目录筛选。跨筛选跳转会清空不兼容的目录条件。手动选案例或重新搜索会开始新的探索；刷新不保留返回记录。CPU 路径不代表 PrivateUse1 实现要求。
- 一个案例修复后应重新采集；提前失败之后的依赖未知。未出现某算子不代表它不需要实现。
- 默认只处理同一进程中的事件嵌套。多线程各自保留父子关系，不推断跨线程因果；多进程、跨进程异步任务不是完整追踪范围。

## 数据格式

包标识 `format=dispatch-atlas-trace`、`version=2`。`metadata` 保存构建指纹和范围，`cases` 保存运行条件、结果及事件。事件 ID 仅在案例内唯一，parent 为 null 表示根节点。`demands` 是可重算的摘要，网页从事件重新计算。

## 发布数据的隐私处理

导出器在写入最终 JSON 前删除原始注册表、Python 堆栈、完整编译配置及进程 ID，线程标识替换为案例内的匿名编号。注册来源仅保留 `[source]/aten/...` 等源码相对位置，机器绝对路径替换为 `[local-path]`。错误只保留简短首行。采集中的原始注册信息仅在本地临时子进程目录里用于关联分析。

`trace_privacy.py` 同时支持清理现存 JSON 和 gzip 快照；v1 导出器也会对路径脱敏。CI 会解压并检查全部公开数据，防止这些路径重新进入网站。自定义脚本的表达式、业务名称或主动写入的数据仍需在公开分享前自行检查。

网页不提供运行注册表原文或本地文件导入。调用树支持场景/后端筛选、保留祖先的节点查找、失败路径定位和事件直达链接。“案例入口”匹配名称与脚本表达式；“链内算子”只匹配真实事件。完整词匹配优先；无完整词结果时支持至少三个字符的前缀查询。搜索变化会明确选择首个相关结果，空结果禁用选择框。

内置数据校验上限为 500 个案例、100,000 个事件和 256 层深度。原始 JSONL 的有效未完成前缀可解析为 `incomplete`；损坏的嵌套、孤立退出和重复选择会拒绝，发布快照不允许未完成事件。
