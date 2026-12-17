# 实验作者的公共接口

用户项目从 `framework.api` 导入所需函数。需要什么就用什么。仅比较已有预测时，Python 标准库就足够了。读写 PyTorch 权重需要 PyTorch，调用 `fit` 时才加载 Ignite。所有脚本都从模板根目录启动。

**更新已有项目。** 原来从 `framework.api` 导入的脚本可沿用原调用方式。若早期脚本直接从 `framework.adapters` 导入 `runtime` 或从 `framework.training` 导入 `fit`，请改为从 `framework.api` 导入这两个函数。公共入口会为训练器提供设备状态读写和可选的进度记录。

| 想做的事 | 可直接阅读的实现 |
|---|---|
| 只换模型 | [两层感知机](../examples/mlp.py)与[卷积网络](../examples/cnn.py) |
| 自定义 Dataset 和 DataLoader | [图片目录](../examples/folders.py)与[合成数据](../examples/data.py) |
| 标准训练、单独复评、同架构多权重对比 | [实验入口](../examples/experiment.py) |
| 自定义训练步骤，保留通用训练器 | [可复制的最小项目](../examples/starter/run.py) |
| 在没有训练环境的机器上对比文件 | [compare.py](../compare.py) |
| 自定义前景 F1 及汇总方式 | [分割对照](../examples/segmentation.py) |

## 运行环境

调用 `runtime(device="auto", data=None, out=None)` 一次，获得本次进程使用的 `Runtime`。把需要的值传给模型、数据和输出函数。这里会新建本次结果目录，导入模块时没有这个副作用。

| 属性 | 含义 |
|---|---|
| `device` | `auto` 优先选择可见 CUDA 设备，通常在没有可用卡时使用 CPU。平台明确分配了卡时按下文规则处理。可指定 `cpu`、`cuda`、`cuda:N`，编号以当前进程可见的设备为准 |
| `data_dir`、`has_data` | 显式路径优先，其次是 `GZU_DISE_DATA_DIR`。均未提供时前者为相对路径 `data`，后者为假。是否启用合成数据由项目决定 |
| `output_dir` | 在显式 `out`、平台结果目录 `GZU_DISE_RESULTS_DIR` 或本地 `runs` 下新建的独立子目录。每次调用获得不同目录 |
| `run_id` | 平台给出的 `GZU_DISE_RUN_ID`，本地运行时使用本次输出目录名 |
| `world_size`、`rank`、`local_rank` | 读取外部启动器的进程信息。缺省为 1、0、0 |

当 `GZU_DISE_RUN_ID` 非空，且 `CUDA_VISIBLE_DEVICES` 非空并且取值不属于 `-1`、`none`、`nodevfiles`、`void`（忽略大小写）时，`auto` 要求使用 CUDA，设备不可用会报错。用 `ctx.device` 查看实际选择，用 `device_info(ctx.device)["device_name"]` 查看设备名称。`cuda_version` 表示构建 PyTorch 时使用的 CUDA 版本，即使本次选择 CPU 也可能有值。

正式示例支持 CPU 和单进程 CUDA。运行环境只读取分配结果。多进程训练需要项目自己初始化通信、配置分片、去除评估中的重复样本并汇总指标。已由平台启动进程时无需再次调用启动器。

只解析输入文件而无需创建结果目录时，可用 `input_path("@data/models/a.pt")`。前缀指向外部数据根目录，本地缺省为 `data/`。若已获得运行环境，调用 `input_path(path, ctx.data_dir)` 可沿用显式指定的根目录。普通路径按原样返回。模板的权重、检查点和独立对比命令都使用同一套规则。

## 实验摘要和指标历史

每次运行创建一个 `reporter`，同一输出目录由一个进程写入。假设已有 `ctx = runtime()`、放在 `ctx.device` 上的模型 `model`、对应的优化器 `optimizer`、数据加载器 `loader` 和损失函数 `loss_fn`。`precision` 请按实际计算精度填写，不确定时可省略。

```python
from framework.api import fit, performance_plan, reporter

plan = performance_plan(ctx.device)
report = reporter(ctx, precision=plan.precision)
with report.task("baseline") as task:
    history = fit(model, loader, optimizer, loss_fn, epochs=3, device=ctx.device,
                  policy=plan, checkpoint=ctx.output_dir / "checkpoint.pt", task=task)
```

传入 `task` 后，`fit` 自动记录已完成轮数 `epoch_completed`、目标总轮数 `epochs_total`、累计批次数 `step` 和每轮的 `train.loss`。长轮次中，批次结束时若距上次报告已满 5 秒，则更新一次步数。每轮结束和检查点写完时都会立即更新。省略 `task` 时，训练器不创建实验记录。

续训时轮数和步数接着原进度累计，返回的 `history` 只含本次执行的各轮记录。末轮检查点写完后，摘要才记录 `checkpoint.path` 和保存时的轮数、步数。查看恢复位置时请以这组进度为准。

已有独立训练循环时，可以直接指定本次专用的输出目录 `out`，这样不会探测设备。下面假设项目的 `train_one_epoch()` 每次完成一轮，返回该轮的平均损失和批次数。

```python
from framework.api import reporter

report = reporter(out, precision="float32")
with report.task("custom") as task:
    step = 0
    for epoch in range(1, 4):
        loss, batches = train_one_epoch()
        step += batches
        task.update("training", epoch_completed=epoch, epochs_total=3,
                    step=step, metrics={"train.loss": float(loss)})
```

每个任务标识在本次运行中唯一。只在 `with` 内更新该任务，正常退出时记为 `completed`，异常离开时记为 `failed` 并继续抛出异常。已有的摘要和历史文件不会被覆盖，重复创建记录器会报错。

任务阶段只描述框架已经观察到的进度。进程突然终止时，摘要可能停留在最后一次成功写入的阶段。独立的 `compare.py` 在写出报告后才登记对比结果，`comparison.blocked` 记录无法比较的配对数。判断作业是否成功仍要查看进程退出码和平台作业状态。

| 文件 | 如何读取 |
|---|---|
| `dise.json` | 原子替换的最新摘要，含 `schema`（`dise.experiment.v1`）、`run_id`、`updated_at`、`tasks` 和可用的设备与精度信息。按任务标识查看 `phase`、进度、各指标最新值、评估范围 `split` 和 `count` 及文件位置 |
| `metrics.jsonl` | 每次提供新指标时追加一行 JSON，含 `updated_at`、`run_id`、`task_id`、`phase`、本次的 `metrics`，以及已知的 `epoch_completed` 和 `step`。只更新阶段或文件时不追加 |

向 `task.update` 传入 `weights`、`checkpoint`、`predictions` 或 `report` 时，文件须已写完且位于本次输出目录内。传入的相对路径从工作目录解析，摘要中的路径相对于 `dise.json` 所在目录。纯权重用 `weights` 记录。外部输入路径、原始样本和标签请勿写入任务名或指标名。

## 训练加速与资源策略

**默认步骤。** 传入 `device=ctx.device` 的 `fit` 默认自动选择训练精度和非阻塞传输。框架不重建用户的加载器。若希望同时自动配置 DataLoader，请在创建加载器前解析一次策略。下例假定已有 map-style 数据集、模型、批量大小和损失函数。

```python
import torch
from framework.api import accelerator, fit, performance_plan, runtime

ctx = runtime()
plan = performance_plan(ctx.device)
loader = torch.utils.data.DataLoader(dataset, batch_size=batch_size, **plan.loader_kwargs())
model = model.to(ctx.device)
optimizer = torch.optim.AdamW(model.parameters(), lr=0.001)
fit(model, loader, optimizer, loss_fn, epochs=3, device=ctx.device, policy=plan)
```

**独立循环。** 可以用以下代码替换最后一行，不需要 Ignite。每个优化器单独创建一个工具实例。自定义 `step` 可通过闭包使用同样的对象，见 [starter](../examples/starter/run.py)。自定义步骤负责完整更新，调用 `fit(step=...)` 时省略 `policy`。

```python
engine = accelerator(plan)
model.train()
for epoch in range(3):
    for x, y in loader:
        optimizer.zero_grad(set_to_none=True)
        x, y = engine.move(x), engine.move(y)
        with engine.autocast():
            loss = loss_fn(model(x), y)
        engine.backward(loss)
        # 如需裁剪梯度，先调用 engine.unscale_(optimizer)，再做裁剪。
        engine.step(optimizer)
```

可分别使用 `move`、`autocast` 等能力。FP16 训练请配套使用 `backward` 和 `step`。自写循环或自定义步骤应自行检查数值、保存 `engine.state_dict()`，续训时调用 `engine.load_state_dict(...)`。模型权重、优化器和随机状态另行保存。

**覆盖策略。** 可传 `PerformancePolicy(precision="float32", num_workers=0)` 固定选项，也可按每次启动时的资源快照作出决策。下例假定项目已经估算出每批解码后约 32 MiB，显存充足时优先采用 FP32 研究精度敏感性。该阈值仅为项目示例。

```python
from framework.api import PerformancePolicy, Resources

def choose(info: Resources) -> PerformancePolicy:
    enough = (info.free_vram or 0) >= 24 * 1024**3
    return PerformancePolicy(precision="float32" if enough else "auto",
                             batch_bytes=32 * 1024**2)

plan = performance_plan(ctx.device, choose)
```

| 选项 | 自动行为 |
|---|---|
| `precision` | 支持 `auto`、`bf16`、`fp16`、`float32`。优先原生 BF16，其次支持的 FP16，最后 FP32。显式指定不支持的精度会报错 |
| `non_blocking`、`pin_memory` | CUDA 默认请求非阻塞搬运，主存足够时建议 DataLoader 锁页。传输与计算能否重叠取决于输入和执行流水线 |
| `num_workers` | 预留一个逻辑 CPU，自动最多 4 个加载进程，按可用主存的四分之一估算预算，每进程暂估 256 MiB，另计预取批次和锁页副本 |
| `batch_bytes`、`prefetch_factor` | 默认每批估算 64 MiB，按主存选择每进程 1 或 2 批，并根据 Linux 共享内存限制自动进程数。零进程时不传预取参数 |

`plan.resources` 的内存量以字节计。Linux 从 CPU 亲和性、cgroup v2 配额、可用主存和 `/dev/shm` 取值。无法估计可用主存时默认关闭多进程与锁页。快照不等于独占配额，多个作业可能共享资源。自动策略不改变训练批量、学习率或模型结构。显存总量和空闲量可供用户策略读取，单靠显存无法推断训练峰值。对于未分片的 IterableDataset 或不能多进程访问的数据源，请指定 `num_workers=0`。

## 训练和权重

**默认更新。** 先将模型放在目标设备，再用该模型的参数构造优化器。调用 `fit(model, loader, optimizer, loss_fn, epochs=3, device=ctx.device)`。批次为两个张量组成的输入与真值，损失函数返回标量张量。返回值仅包含本次实际运行的各轮记录，`loss` 是批损失的算术平均。最后一批较短时，它和每个样本等权的平均值可能不同。

**自己控制更新。** 传入 `step=更新函数` 并省略 `loss_fn`。函数按顺序接收模型、原始批次、优化器和 `torch.device`，自行搬运数据、清梯度、计算损失、检查有限值、反向传播和更新，返回标量。框架在返回后检查并记录该值。自定义步骤内已经执行的参数更新无法自动撤销。完全自写循环时直接使用下面的独立接口即可。

| 操作 | 调用与条件 |
|---|---|
| 保存模型 | `save_weights(model, path)` 写入新的纯 `state_dict` 文件 |
| 推理或初始化 | `load_weights(model, path)` 严格核对参数名与形状。支持纯权重及 `model` 或 `state_dict` 包装。其他单层键用 `key=` 指定 |
| 多组件模型 | 分别构造并加载主干、修正器等组件，在一个预测函数内组合。自有文件格式由项目显式读取。只有推理所需的组件才需要加载 |
| 末轮归档 | 给 `fit` 指定 `checkpoint=新路径`。末轮完成后写出模型、优化器状态与类型、已完成轮数和步数以及随机状态。中途停止时没有自动保存 |
| 从末轮继续 | `resume=已有检查点`，将目标总轮数设为更大的值。若还要保存，另指定一个新的 `checkpoint` 路径。只有模型参数时可以初始化新实验 |

恢复覆盖 Python 随机数、PyTorch CPU、当前 CUDA 设备，以及 DataLoader 显式使用的生成器。保持数据、优化器参数顺序、模型、训练步骤与随机源一致。默认步骤将精度和 FP16 缩放器写入检查点的 `acceleration`。旧检查点可继续加载。恢复时使用本次策略，仅 FP16 到 FP16 恢复缩放状态。调度器、NumPy 状态、持久 worker 及自定义步骤的额外状态由项目管理。不同设备或不同软件版本的结果可能变化。

## 评估和对比

**描述实验。** 用 `Protocol(dataset, split, task, version=..., labels=..., threshold=..., metric=..., aggregation=...)` 表达影响可比性的条件。类别含义按照编号排列。阈值只记录约定，实际判定由预测器完成。协议相同只意味着作者声明的条件一致。模型、权重来源、推理轮数等研究变量放进 `metadata`，不要把候选名写进数据版本。

**按样本推理。** `evaluate(name, predictor, inputs, protocol=..., targets=...)` 逐个消费 `(样本标识, 输入)`。标识为非空字符串，在同一批中唯一。构造预测器时先切换推理模式，按模型需要禁用梯度。只向预测器传入推理所需的输入。全部预测完成后，再按标识核对真值映射。传入 `targets=None` 则只保留预测。

**评分。** 默认 `accuracy` 比较离散类别是否相等。分类任务中预测与真值统一使用整数编号、字符串类别名或布尔值。指定 `labels` 时，整数从 0 开始，类别名要与声明一致，布尔值只适合二分类。概率、原始得分或连续数值需要先转换成类别，或用自定义指标。指定其他 `metric` 时提供 `score(prediction, target)` 返回逐样本有限数值。默认 `mean` 对这些分数取平均。指定其它 `aggregation` 时提供 `aggregate(predictions, targets)`，在对应的标识集合上计算总体分数。运行 `python -S -m examples.segmentation` 可以观察不同汇总方式如何影响排名。

**结果和写入。** `Result` 含原始预测、可选真值、逐样本得分、总体分数及协议。用 `write_predictions(result, path)` 写到新 JSON 文件。读取时 `read_predictions(path)` 重新评分。自定义评分与汇总函数需要再次显式传入，框架不会从文件导入可执行代码。

**对比。** `compare([baseline, a, b])` 分别将候选与首个结果按标识配对。名称须唯一。同名模型可以在读取时用 `name=` 命名为不同的训练轮次。协议不同、标签冲突、样本集合不等会保留各自的成绩并给出原因。显式指定 `intersection=True` 时，在所有结果共有的样本上重算分数。缺少一侧真值时只计算分歧。默认用预测值是否相等判断分歧，可以传入 `disagreement(left, right)` 自定义。调用 `write_report(report, directory)` 将报告写入一个新目录。

### 使用已有文件

外部 CSV 和 JSONL 每行一个样本。默认使用 `id` 和 `prediction`，真值列需要显式指定。下面的例子使用数字类标，样本 ID 的前导零有意义。

```csv
id,prediction,target
0001,1,1
0002,1,0
```

CSV 读取时保留 ID 文本，预测和真值列尝试解析为 JSON 值，解析失败才保留原字符串。数字型字符串与数字需要在各文件之间统一。CSV 和 JSONL 需要指定数据集、版本、划分和任务。可用 `--labels 0 1` 补充标签定义，用 `--threshold 0.5` 声明已经使用的阈值。不同文件需要不同字段映射、存在自定义指标或不同后处理逻辑时，分别调用 `read_predictions`，再把结果交给 `compare`。

预测、标签和元数据须能无损表示为 JSON 值。结果对比会保留逐样本记录。高分辨率分割可使用压缩后的掩码或稳定的文件引用，并在项目评分函数中解码。若使用文件引用，请同时指定按内容比较的分歧函数，避免只比较路径字符串。
