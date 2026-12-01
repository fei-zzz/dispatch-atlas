# Dispatcher 追踪与参考后端

本文介绍调用链数据的构建、采集与验证。网站使用固定 PyTorch 2.13.0 的真实运行快照；当前数据规模见[项目 README](../README.md#数据来源与覆盖范围)。

## 采集原理

在独立 CPU PyTorch 构建的 `Dispatcher::call`、`redispatch`、`callBoxed`、`redispatchBoxed` 和 `callBoxedForDispatchKey` 边界记录 enter / selected / exit，按线程恢复事件嵌套。

- enter 记录算子、keyset、TLS 与父事件。
- selected 表示查找返回成功，不保证实现执行成功。
- exit 记录正常完成或异常传播。
- 采集后关联同一子进程的注册表，得到有效入口来源；原始注册表不进入公开快照。

它不会记录绕过 Dispatcher 的直接 C++ 调用或设备内核内部，也不能用于性能比较。CPU 注册信息页使用独立快照，不应与追踪构建混作同一次运行证据。

## 构建环境

使用 Linux / WSL、Python 3.12、C++ 编译器和独立构建目录，不替换业务环境中的 torch。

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

构建关闭 CUDA、ROCm、分布式及多种 CPU 加速库，因此执行路径不等同于任意官方 wheel。`atlas-build.json` 记录实际构建的上游 commit、事件格式和插桩指纹。复用已构建环境时保留真实构建指纹，不以修改后的源文件哈希冒充重新构建。

## 运行配置

`reference_backend.cpp` 使用 PrivateUse1 标记的主机内存，提供分配、拷贝及少量视图基础设施。额外计算配置定义在 [profiles.json](profiles.json)，采集器检查额外入口确已注册，并将配置名称及注册清单写入每组运行。

| 配置 | 基础注册之外的实现 | 用途 |
| --- | --- | --- |
| foundation | 无 | 定位初始缺口 |
| add-out | add.out | 观察加法及输入变体 |
| mm-out | mm.out | 穿过矩阵乘法，继续观察线性层下游 |
| mm-relu | mm.out、relu、clamp_min.out | 观察线性层接 ReLU 的完整路径 |
| mul-out | mul.out | 继续探索乘法、外积与注意力路径 |
| cat-out | cat.out | 观察 cat、stack、hstack、vstack 的下层复用 |

`strict` 不启用全局后端 fallback。`explore` 安装受限回退处理器，仅允许 `sin.out` 与 `mm.out` 进入 CPU fallback，其他入口明确拒绝。这不是任意算子的通用 CPU 执行模式。

额外计算实现主要通过 CPU 主机别名完成，不能当作硬件原生支持证据。ReLU 示例继续调用后端 `clamp_min`。输出拷贝要求目标已有正确尺寸，尚不支持任意 resize；基础 view 实现中绕过 Dispatcher 的直接 C++ 调用不会出现在树中。

## 输入条件与校验

常规案例使用确定性的 arange / ones 输入。输入变体由 `scripts/trace_variants.py` 单独定义，在采集前准备输入与设备传输，涵盖浮点及整数 dtype、零维张量、空张量、广播、转置、步长切片、零步长视图和归约参数。

每组运行记录 shape、stride、dtype、device、layout、storage offset 和连续性；变体还记录所属 API、变化轴与调用参数。实际运行与 CPU 期望值使用独立输入存储，变体通过同一输入工厂保持对应布局，避免原地修改污染校验。

采集区域仅包含指定表达式。对于常规案例，表达式中的索引、转换等准备操作也会被记录，因此缺口可能发生在目标算子之前。外部设备分配、输入传输及结果校验在区域外，调用树不是后端启动所需全部注册的清单。

## 采集内置场景

在项目根目录运行：

```bash
"$ATLAS_BUILD_ROOT/venv/bin/python" scripts/collect_traces.py --suite \
  --build-manifest "$ATLAS_BUILD_ROOT/atlas-build.json"
node scripts/coverage.mjs
npm run verify
```

每组配置在独立子进程中运行，默认三个采集进程并行，`--jobs 1` 可串行执行。输出为 `public/data/traces.json`。成功结果转回 CPU 与独立参考值比较；失败保留实际事件与简短错误，不以人工数据替代。

仅采集一个配置用于调试：

```bash
"$ATLAS_BUILD_ROOT/venv/bin/python" scripts/collect_traces.py \
  --case linear-relu --profile mm-out \
  --build-manifest "$ATLAS_BUILD_ROOT/atlas-build.json" \
  --output ./linear-relu-trace.json
```

单案例文件用于本地分析，不能替换网站要求的完整内置场景集。网站不提供追踪包导入。

## 采集外部后端脚本

```bash
"$ATLAS_BUILD_ROOT/venv/bin/python" scripts/collect_traces.py \
  --backend external --backend-module my_backend --device privateuseone:0 \
  --script ./my_case.py --build-manifest "$ATLAS_BUILD_ROOT/atlas-build.json" \
  --output ./my-trace.json
```

脚本自行创建或迁移目标张量；`--device` 不重写脚本。扩展必须针对插桩环境构建，外部后端使用自己的注册与回退策略，其 fallback 不自动标成 CPU fallback。脚本以普通 Python 权限执行，只运行可信脚本。

## 数据格式与证据边界

包标识为 `format=dispatch-atlas-trace`、`version=2`；注册信息快照使用 `metadata.format_version=1`。这些数字是序列化协议版本，不是网站产品版本，不应为清理文案而改写。PyTorch 的 `v2.13.0` 则是上游 Git 标签。

`metadata` 保存实际构建来源，`cases` 保存运行配置、输入、结果及事件，`demands` 是事件摘要。事件编号仅在案例内有效，父事件必须先出现；线程标识匿名化，不推断跨线程或跨进程因果关系。当前前端上限为 500 组运行、100,000 个事件、256 层嵌套。

- 缺口意味着实际 lookup 未成功；已选中入口后的异常不能归为缺少注册。
- Composite 或直接注册存在，不意味着所有输入可执行。
- 多个 error 节点可能是同一个子调用异常的向上传播。
- 修复一个缺口后必须重新采集，不能推断原运行提前失败后的路径。
- 内置案例仅覆盖 eager / no_grad / dense strided，不覆盖训练、稀疏、量化、编译或任意输入。
- 注册来源依据采集后快照关联，不支持运行中动态更改注册的精确追踪。

## 数据维护与发布检查

`trace_privacy.py` 移除原始运行注册表、完整构建配置、Python 堆栈和进程标识，来源位置保留源码相对路径。自定义表达式、业务名称及主动写入的数据仍需人工审核。

```bash
python -m unittest discover -s tests -p 'test_*.py'
npm test
node scripts/coverage.mjs
npm run verify
npm run build
```

检查覆盖采集计划与公开案例对应关系、配置注册清单、源码指纹、事件完整性、CPU 数值校验、脱敏、关联导航和 README 数据统计。构建会清理经路径确认的 dist 目录，避免改名后的旧文件混入发布产物。

项目原创部分遵循 [GPL-3.0-only](../LICENSE)，第三方内容遵循各自声明，详见 [THIRD_PARTY_NOTICES.md](../THIRD_PARTY_NOTICES.md)。
