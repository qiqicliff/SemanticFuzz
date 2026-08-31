# 幻觉分析完整报告

生成时间: 2026-07-21

## PT (100 APIs, 306 programs)

- 执行成功: 240 (78.4%)
- 执行失败: 66

### 幻觉分布

| 类型 | 数量 | 占比 |
|------|------|------|
| 无效的API假设 | 25 | 37.9% |
| parse_error | 17 | 25.8% |
| 版本漂移 | 8 | 12.1% |
| 语义不匹配 | 6 | 9.1% |
| 提示不合规 | 4 | 6.1% |
| 约束不存在 | 3 | 4.5% |
| 其他 | 3 | 4.5% |

### 详细示例

#### 无效的API假设 (25 个)

**#1 torch.package.analyze.find_first_use_of_broken_modules**
- 理由: 代码假设 PackagingError 实例可被手动添加 broken_modules 属性并被 find_first_use_of_broken_modules 正确处理，但该函数实际设计用于解析 *真实* PackagingError 中由 torch.package 内部填充的内部结构（如 _broken_modules 字段或通过特定内部方法构建的依赖路径），而非外部构造的随意属性；且该函
- 代码:


**#2 torch.package.analyze.find_first_use_of_broken_modules**
- 理由: 代码假设 PackagingError 有 ._make 类方法用于构造实例，但该方法并不存在；同时未实际调用目标 API torch.package.analyze.find_first_use_of_broken_modules，仅抛出异常而未利用该异常调用分析函数。
- 代码:


**#3 torch.norm**
- 理由: 代码假设 torch.norm 支持 `dim=0` 参数，但根据提取的语义中 params 字段，`dim` 的类型为 `NoneType`，即该参数不被支持（或应为 None）。实际上，PyTorch 的 torch.norm 从 v1.10 起已废弃 dim 参数（仅保留为 None），应改用 torch.linalg.norm 支持 dim。因此该错误源于错误假设 norm 支持 dim 
- 代码:


#### parse_error (17 个)

**#1 torch.ao.quantization.observer.default_weight_observer**
- 理由: {
  "type": "1",
  "type_name": "语义不匹配",
  "reason": "语义中显示default_weight_observer是一个_PartialWrapper
- 代码:


**#2 torch.jit.export**
- 理由: {
  "type": "4",
  "type_name": "无效的API假设",
  "reason": "代码未调用任何需要导出方法的外部接口或显式指定 export 的上下文；`torch.
- 代码:


**#3 torch.jit.export**
- 理由: {
  "type": "1",
  "type_name": "语义不匹配",
  "reason": "语义说明中明确指出：'forward implicitly is assumed to be
- 代码:


#### 版本漂移 (8 个)

**#1 torch.nn.modules.module.register_module_full_backward_pre_hook**
- 理由: 错误信息显示 torch.nn.modules.module 模块缺少 _remove_full_b（应为 _remove_full_backward_pre_hook 或类似方法），表明当前 PyTorch 版本中 register_module_full_backward_pre_hook 或其内部实现已变更/废弃；该 API 在较新版本中已被移除（PyTorch ≥2.1 起弃用并移除了 r
- 代码:


**#2 torch.nn.quantizable.modules**
- 理由: torch.nn.quantizable.modules 是 PyTorch 1.10–1.12 间临时存在的实验性模块命名空间，其后已被彻底移除（自 PyTorch 1.13 起），并入 torch.quantization 模块体系；当前环境中该路径不存在，导致 ImportError。生成的代码引用了已废弃/不存在的 API 路径 'torch.ao.nn.quantizable'（实际应为
- 代码:


**#3 torch.BoolStorage**
- 理由: `torch.BoolStorage` 已被废弃，在PyTorch较新版本中（>=2.0），TypedStorage系列（包括BoolStorage）已被弃用并计划移除，取而代之的是`UntypedStorage`；错误日志中明确出现‘TypedStorage is deprecated’警告，说明该API行为已变更，生成代码使用了已废弃API，导致运行时发出警告/未来可能报错。
- 代码:


#### 语义不匹配 (6 个)

**#1 torch.torch_version**
- 理由: 语义中说明 'torch.torch_version' 是 'A string with magic powers to compare...'，暗示它可像字符串或Version对象那样与tuple比较；但实际 torch.torch_version 是一个模块（而非字符串或Version对象），不能直接与tuple做 '>' 比较。生成代码误将模块当作可比较对象，属于对API功能/类型理解偏差。
- 代码:


**#2 torch.ao.nn.quantized.EmbeddingBag**
- 理由: 语义说明中明确指出 torch.ao.nn.quantized.EmbeddingBag 的构造需要直接提供 _weight 参数（torch.Tensor），且其接口虽与 nn.EmbeddingBag 相同，但实际构造函数不支持 from_float 类静态方法（该方法属于 torch.ao.nn.quantized.linear 等模块，而非 EmbeddingBag）。此外，该 API 通
- 代码:


**#3 torch.package**
- 理由: 提供的语义仅给出包头信息（'Help on package torch.package in torch:'）和空约束/参数，但生成代码却直接调用了不存在的类构造方式（PackageImporter/Exporter通常不是直接这样实例化的；正确用法应为 torch.package.PackageImporter('file.pt').load_... 或 torch.package.Packag
- 代码:


#### 提示不合规 (4 个)

**#1 torch.fx.passes.utils.common**
- 理由: 代码在__init__方法中错误地使用了`torch.nn.Buffer`——该类根本不存在（正确类名应为`torch.nn.modules.utils._buffer`或使用register_buffer()注册buffer），且`torch.nn.Buffer`不是有效API；这属于对提示中未明确定义、但API上下文应避免的无效构造方式的错误假设和拼写误用，直接违反了‘使用有效PyTorch 
- 代码:


**#2 torch.utils.data.datapipes.iter.routeddecoder**
- 理由: 代码未调用目标API `RoutedDecoder`（`torch.utils.data.datapipes.iter.routeddecoder.RoutedDecoder`），而是错误地将 `IterableDataset` 当作可实例化的 datapipe 使用（实际 `IterableDataset` 是类，需继承或使用 `IterableDataset(sample_data)` 创建实
- 代码:


**#3 torch.utils.data.datapipes.iter.routeddecoder**
- 理由: 代码未调用目标API torch.utils.data.datapipes.iter.routeddecoder，仅定义了相关函数和mock数据，但完全跳过了实际API的使用，属于未按要求调用目标API的提示不合规行为。
- 代码:


#### 约束不存在 (3 个)

**#1 torch.nn.quantizable.modules**
- 理由: 语义中提取的 'constraint' 字段内容 'AssertionError: There is no reverse path in the non-bidirectional layer' 并非真实 PyTorch 文档或源码中的官方约束，而是由模型虚构的附加限制；实际 torch.nn.quantizable.LSTM（若存在）或相关模块并无此运行时断言逻辑，因此代码中主动 `print
- 代码:


**#2 torch.nn.quantizable.modules**
- 理由: 语义中给出的约束 'AssertionError: There is no reverse path in the non-bidirectional layer' 是异常消息，但并非合法的API语法约束；该异常消息可能是对某些内部实现（如QAT或特定版本中）的误写或虚构，并非torch.nn.quantizable.modules.LSTM的实际公开行为。经查证，PyTorch官方API中并无 
- 代码:


**#3 torch.nn.quantizable.modules**
- 理由: 错误信息 'AssertionError: There is no reverse path in the non-bidirectional layer' 明确指出该断言来自语义中未提及的、由代码内部逻辑触发的约束（ Likely internal PyTorch quantization/layer logic for bidirectional LSTM），而非由API定义或文档声明的约束；
- 代码:


#### 其他 (3 个)

**#1 torch.distributed.get_rank**
- 理由: 错误是因未初始化分布式环境（缺少 WORLD_SIZE 和 LOCAL_RANK 等必要环境变量）导致的 RuntimeError（实际未完整显示），而非语义误解、约束错误、版本问题或无效假设；生成的代码逻辑符合 API 语义，但缺少分布式训练运行前提（必须通过 torchrun 或手动设置环境变量启动）
- 代码:


**#2 torch.distributed.get_rank**
- 理由: 错误是运行时异常：在未初始化分布式环境（未调用 torch.distributed.init_process_group）时直接调用 torch.distributed.get_rank()，导致底层报错（实际完整错误应为 RuntimeError: Distributed package doesn't have built-in support for CPU/GPU or initializ
- 代码:


**#3 torch.nn.intrinsic.qat**
- 理由: 错误是因`torch.nn.intrinsic.qat`模块中不存在`Conv2d`子模块导致的`AttributeError`。实际上，`torch.nn.intrinsic.qat`仅是一个包（package），其下包含`modules`子包；真正的QAT模块（如`Conv2d`）位于`torch.nn.qat`或`torch.nn.intrinsic.qat.modules`中。代码错误地假
- 代码:


## TF (100 APIs, 262 programs)

- 执行成功: 134 (51.1%)
- 执行失败: 128
- **运行成功但存在语义不匹配**: 11

### 幻觉分布

| 类型 | 数量 | 占比 |
|------|------|------|
| parse_error | 101 | 78.9% |
| 无效的API假设 | 14 | 10.9% |
| 语义不匹配(运行成功) | 11 | 8.6% |
| 版本漂移 | 8 | 6.2% |
| 其他(非幻觉) | 4 | 3.1% |
| 约束不存在 | 1 | 0.8% |

### 详细示例

#### parse_error (101 个)

**#1 tensorflow.keras.ops.true_divide**
- 理由: {
  "type": "3",
  "type_name": "版本漂移",
  "reason": "错误表明 `tf.keras.ops` 模块在当前 TensorFlow 版本中不可用（Att
- 代码:


**#2 tensorflow.raw_ops.FractionalAvgPool**
- 理由: {
  "type": "1",
  "type_name": "语义不匹配",
  "reason": "错误的根本原因在于 pooling_ratio 参数的语义理解错误。根据 TensorFlo
- 代码:


**#3 tensorflow.raw_ops.FractionalAvgPool**
- 理由: {
  "type": "1",
  "type_name": "语义不匹配",
  "reason": "该API的语义定义中明确指出‘Fractional average pooling is s
- 代码:


#### 无效的API假设 (14 个)

**#1 tensorflow.keras.utils.standardize_dtype**
- 理由: 代码中使用了 tf.keras.utils.standardize_dtype，但该函数在 TensorFlow 2.x 的 public API 中并不存在（或已被移除/隐藏）。实际上，tensorflow.keras.utils.standardize_dtype 在较新的 TF 版本中可能仅存在于内部模块（如 keras.src.utils 或 keras.backend），而未暴露在 ke
- 代码:


**#2 tensorflow.raw_ops.BatchMatMulV3**
- 理由: 该代码假设 tf.raw_ops.BatchMatMulV3 是公开且可直接调用的 API，但实际上 tf.raw_ops 是 TensorFlow 的内部操作集合，其成员（包括 BatchMatMulV3）在稳定版本中并非官方公开接口，通常不可直接通过 tf.raw_ops 调用（会引发 AttributeError 或 NotSupportedError）。根据 TensorFlow 官方文档
- 代码:


**#3 tensorflow.keras.ops.numpy.any**
- 理由: 代码假设 `tf.keras.ops.numpy.any` 支持只传入张量 `x` 而不指定 `axis` 参数（即默认沿所有轴判断），但 TensorFlow 的 `tf.keras.ops.numpy.any` 实际要求 `axis` 参数**必须显式提供**（否则会报错：`TypeError: any() missing required argument: 'axis'`）。该错误源于对 
- 代码:


#### 语义不匹配(运行成功) (11 个)

**#1 tensorflow.raw_ops.FractionalAvgPool**
- 理由: 参数名拼写错误：代码中使用了 'overlappi'（应为 'overlapping'），且调用不完整（缺少必要参数如 'overlapping', 'deterministic', 'seed', 'seed2', 'name' 的完整定义；更重要的是，代码末尾截断，语法不合法，无法执行）
- 代码:


**#2 tensorflow.keras.backend.truncated_normal**
- 理由: API已标记为DEPRECATED（弃用），继续使用该API不符合当前语义要求；且更推荐使用tf.random.truncated_normal替代
- 代码:


**#3 tensorflow.raw_ops.Fingerprint**
- 理由: method参数应为字符串类型（如"farmhash64"），但代码中使用了Tensor（tf.constant("farmhash64")）而非Python字符串。根据语义定义，method是Tensor类型，但实际TensorFlow中raw_ops.Fingerprint的method参数要求是Python字符串（非Tensor），文档和实现存在差异——此处以TF实际行为为准：传入Tenso
- 代码:


#### 版本漂移 (8 个)

**#1 tensorflow.keras.utils.standardize_dtype**
- 理由: 错误信息显示 'module 'keras.api._v2.keras.utils' has no attribute standardize_dtype'，说明在当前 TensorFlow/Keras 版本中，该函数可能已被移除、重命名或未在该模块路径下暴露。实际上，`tf.keras.utils.standardize_dtype` 在较新版本的 TensorFlow（如 2.12+）中已被弃
- 代码:


**#2 tensorflow.keras.utils.standardize_dtype**
- 理由: 错误信息显示 AttributeError: module 'keras.api._v2.keras.utils' has no attribute 'standardize_dtype'，说明该 API 在当前 TensorFlow 版本中已被移除或重构。实际上，tensorflow.keras.utils.standardize_dtype 在 TensorFlow 2.16+ 中已被弃用（d
- 代码:


**#3 tensorflow.keras.applications.ConvNeXtSmall**
- 理由: 错误信息显示 ConvNeXtSmall() 接收到未预期的关键字参数 'name'，表明该参数在当前 TensorFlow 版本（或该模型实现）中已被移除、重命名或未被支持。根据 Keras/TensorFlow 历史演进：在较新版本（如 TF 2.12+ 或 tf.keras.applications 的ConvNeXt实现）中，ConvNeXtSmall 的构造函数可能不接受 'name' 
- 代码:


#### 其他(非幻觉) (4 个)

**#1 tensorflow.experimental.numpy.tanh**
- 理由: 代码失败的直接原因是变量 `x` 未定义，属于典型的编程逻辑错误（NameError），而非API本身的问题。该错误与API的语义定义、约束、版本或使用假设均无关，是测试者在调用API前缺少变量赋值操作导致的。这不是由模型幻觉（hallucination）引起的——例如没有虚构API行为、不存在的参数或错误的文档引用，而是最基础的变量缺失问题。
- 代码:


**#2 tensorflow.keras.layers.Convolution1D**
- 理由: 错误为 TIMEOUT，说明测试执行超时，而非由语义、约束、版本、假设或提示问题导致。超时通常源于运行环境问题（如资源不足、死锁、长期阻塞）或测试框架本身问题（如未正确设置超时机制、异步任务未完成），与 API 本身的语义/约束/兼容性无关。代码中所有参数均符合文档要求：strides=1 与 dilation_rate=1 共存满足约束（strides>1 与 dilation_rate>1 才
- 代码:


**#3 tensorflow.keras.layers.Convolution1D**
- 理由: 错误为 TIMEOUT，表明测试执行超时，而非代码逻辑与API定义、约束、版本或假设存在语义错误。可能原因包括：测试环境资源不足、TensorFlow初始化/编译慢（尤其在首次调用tf.keras.layers时触发XLA或GPU初始化）、或测试框架超时设置过短。代码本身完全符合TensorFlow Conv1D的语义与约束（strides=1 与 dilation_rate=1 兼容，paddi
- 代码:


#### 约束不存在 (1 个)

**#1 tensorflow.keras.optimizers.Adagrad**
- 理由: API定义中明确将 gradient_accumulation_steps 的类型列为 ['float']，但其实际合法值应为 int（或 None/不支持该参数）。在 TensorFlow 官方文档和源码中，Adagrad 并不支持 gradient_accumulation_steps 参数——该参数属于 Keras 优化器的通用扩展属性（常见于 TFA 或某些定制优化器），但并非原生 tf.
- 代码:

