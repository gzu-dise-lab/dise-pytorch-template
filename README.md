# GZU-DISE · PyTorch 实验模板

用同一份代码在本机 CPU、单卡 CUDA 或 GZU-DISE 上运行实验。可以只训练一个模型，只加载已有权重，或把不同项目的预测放在一起，找出哪些样本的判断变了。

保密研究建议使用[独立私有仓库](#同步官方更新)。公开研究可以 [Fork 到自己的账号](https://github.com/gzu-dise-lab/dise-pytorch-template/fork)，再克隆自己的 Fork。只想试跑时，可以直接克隆官方仓库。

```sh
git clone https://github.com/gzu-dise-lab/dise-pytorch-template.git
cd dise-pytorch-template
```

下列命令都从包含 `run.py` 的目录执行。

## 第一次运行

使用 Python 3.11 或 3.12。如果已有适合本机的 PyTorch 环境，直接在该环境中执行即可。项目依赖见 [requirements.txt](requirements.txt)。在平台上由运行环境准备依赖，只需提交第二条命令。

```sh
python -m pip install -r requirements.txt
python run.py
```

默认在 256 张合成灰度图上分别训练 MLP 和 CNN，各训练 3 轮。两种模型按相同的测试划分判断 64 张图中是否有细线。无需下载数据。这个任务演示图像二分类，无法据此估计真实路面裂缝分割精度。要了解掩码评分，运行 `python -m examples.segmentation`，对照[两种前景 F1 的计算方法](examples/segmentation.py)。

控制台打印设备、输出目录、各模型准确率和分歧数。先打开本次输出下的 `comparison/differences.csv`，按 `disagree` 筛选，再按 `outcome` 查看只有哪个模型答对。差值一律为候选减基线。

| 文件 | 用途 |
|---|---|
| `dise.json` | 各任务当前阶段、已完成的轮数与步数、最新指标、已保存文件的位置 |
| `metrics.jsonl` | 按时间追加的各任务指标，可在训练结束后还原曲线 |
| `run.json` | 设备、样本数、数据版本、模型、操作来源，以及训练时的损失记录 |
| `cnn/weights.pt` | 纯模型参数，供推理、复评或初始化 |
| `cnn/checkpoint.pt` | 末轮训练状态，包含优化器、轮数、步数和随机状态，可续训 |
| `cnn/predictions.json` | 逐样本预测、可用的标签、评估协议与得分，支持独立复算 |
| `comparison/report.json` | 各方法原始成绩、配对范围、差值、分歧和逐样本记录 |

MLP 也会生成相应文件。只运行一个模型时省略对比目录。每次运行在 `runs/` 或指定的输出根目录下新建独立子目录，保留历史结果。

### 训练加速与复现

默认命令会在作业启动时探测实际分配的设备。支持原生 BF16 的 CUDA 卡（例如运行环境支持的 RTX 5090 D）优先用 BF16 混合精度，其他支持 FP16 加速的 CUDA 卡使用 FP16 和梯度缩放，CPU 使用 FP32。权重复评和预测保持 FP32。训练精度变化可能影响实验结果。复现旧版训练时可显式指定原设置。

```sh
python run.py --precision float32 --workers 0 --no-pin-memory --no-non-blocking
```

图片示例会按可用 CPU、主存和共享内存选择加载进程数与预取深度。合成数据默认不启动额外进程。查看输出的 `run.json` 中的 `performance` 可核对设备能力、可用资源和本次配置。如何接入已有 DataLoader、独立训练循环或自定义策略，见[加速接口](docs/api.md#训练加速与资源策略)。

### 训练期间查看进度

打开控制台打印的输出目录，查看 `dise.json`。例如，`tasks.cnn.epoch_completed` 表示已经训练完的轮数，`tasks.cnn.checkpoint.epoch_completed` 表示已写入检查点的轮数。当前标准训练器只在末轮完成后保存检查点。仅看到进度，不能据此恢复训练。

官方训练示例和独立对比命令自动生成摘要和历史。已有脚本可以继续按原方式运行，也可以用 [`reporter` 接入自己的指标](docs/api.md#实验摘要和指标历史)。这些记录直接写入本次输出目录，本地运行无需连接平台。模板提供可供平台读取的文件，平台页面是否展示由平台版本决定。

## 做自己的实验

### 直接使用图片

将图片按以下方式放在一个数据目录中。数字目录对应类标，支持 PNG、JPG、JPEG。训练和测试需要各自的两类样本，复评单独读取 `test/`，无标签预测只读取 `predict/`。不需要把另外两种操作的目录一起上传。

```text
data/
├── train/
│   ├── 0/
│   └── 1/
├── test/
│   ├── 0/
│   └── 1/
├── predict/      任意待预测图片
└── models/       可选的预训练权重和检查点
```

下面几条命令分别对应独立的操作。权重须与示例的模型结构匹配。数据目录中的 `models/a.pt` 和 `models/b.pt` 由作者提供。也可以把路径换成上一次输出的 `cnn/weights.pt` 或 `cnn/checkpoint.pt`。

```sh
python run.py --model cnn --data data --epochs 5 --dataset-id pavement --data-version v1
python run.py --data data --weights cnn=@data/models/a.pt
python run.py --data data --weights cnn=@data/models/a.pt --weights cnn=@data/models/b.pt
python run.py --data data --weights cnn=@data/models/a.pt --predict
python run.py --model cnn --data data --resume @data/models/checkpoint.pt --epochs 10
```

这里 `@data/` 表示本次输入的根目录。普通相对路径从工作目录解析。续训的 `--epochs 10` 表示总共训练到第 10 轮。复评和预测不创建优化器，也不要求安装 Ignite。权重和检查点请使用可信来源。加载失败时会报告具体错误。

图片示例会将输入缩放为 16 × 16 单通道图像。处理真实科研任务时，请根据任务修改预处理和模型。跨次运行时显式填写相同的 `--dataset-id` 和 `--data-version` 来标识同一份数据。数据变化后应更新版本。默认值只记录目录与预处理约定，无法判断同名文件的内容是否变过。

### 添加自己的模型或完整实验

把 [examples/starter](examples/starter/) 复制到尚不存在的 `projects/my_trial/`，从仓库根目录运行。官方仓库为用户保留整个 `projects/` 路径，首次克隆时看不到这个目录是正常的。

```sh
mkdir -p projects
test ! -e projects/my_trial && cp -R examples/starter projects/my_trial
python -m projects.my_trial.run
```

这个最小项目用四个二维点演示一次自定义训练更新，入口是你自己的 `projects/my_trial/run.py`。只研究架构时，先看 [CNN](examples/cnn.py) 和 [MLP](examples/mlp.py) 的构造函数。要改数据读取、损失或反向传播，参考 [starter](examples/starter/) 和[公共接口说明](docs/api.md)。已有训练脚本可以保留自己的入口和训练循环。新实验无需改动官方 `run.py` 或在框架里注册。

### 只对比已有结果

如果两组权重都来自同一个 CNN，可以在不同环境里分别复评，再把两份 `predictions.json` 放在本地。以下命令用两个文件的顺序指定基线和候选。对比命令只用 Python 标准库。

```sh
python compare.py old/predictions.json new/predictions.json --names old new --out runs/review
```

平台上可以将两份文件作为独立输入材料，运行 `python compare.py @data/old.json @data/new.json --names old new --out runs/review`。这条命令按 `--out` 原样写到本次工作目录，完成后取回整个 `runs/review/`。

可传入多份文件，每一份分别与第一份比较。已有其他框架生成的 CSV 或 JSONL 也能直接导入。下例用 `row_id` 对齐样本，`prediction` 是已判定的类别。省略 `--target-column` 时只比较预测分歧。

```sh
python compare.py a.csv b.csv --dataset pavement --version v1 --split test --task classification --id-column row_id --prediction-column prediction --target-column target --out runs/review-csv
```

报告目录必须尚不存在。样本缺失时先查看 `missing_ids`。确实只想对比全部文件共有的样本时，再指定 `--intersection` 和一个新目录。数据版本、阈值或评估方式不同，报告仍保留各自成绩并说明原因。退出码 0 表示所有配对成功，1 表示有不可比较的组合，2 表示输入、参数或写入错误。

## 在 GZU-DISE 上运行

1. 上传整个模板目录，工作目录选包含 `run.py`、`framework/` 和 `examples/` 的目录。选择项目的 `requirements.txt`，首次演示无需上传数据。
2. 初次可选择 CPU 或单 GPU、单进程，启动命令为 `python -u run.py`。平台同时提供运行标识和有效的 CUDA 可见设备列表时，默认要求 CUDA 可用。若环境无法使用已分配的卡，程序会在训练前报错。也可以显式传入 `--device cuda`。
3. 使用自己的图片时，上传并绑定独立数据材料。让输入根目录直接包含 `train/` 和 `test/`，无需填写服务器路径。若有一层 `my_data/` 外目录，先调整材料结构。预测可提交 `python -u run.py --predict --weights cnn=@data/models/a.pt`。
4. 取回本次输出目录。后续作业需要使用的权重或检查点，请放进本次选定的输入。复用参数不会自动恢复训练状态。例如将首次演示的 CNN 权重放到输入的 `models/a.pt`，使用 `python -u run.py --synthetic --weights cnn=@data/models/a.pt` 即可在原合成测试集上复评，保留原来的 `--seed`。

[平台适配器](framework/adapters/)读取分配信息与目录，[硬件后端](framework/backends/)核对可用设备。显式参数优先。没有绑定数据且未传 `--data` 时，官方入口使用合成示例。平台上传会读取项目忽略规则，私有数据和权重请通过独立输入材料提供。

## 哪些文件会随 Git 同步

根目录的 [`.gitignore`](.gitignore) 由官方维护。把自定义规则写在个人项目的 `projects/<项目名>/.gitignore` 中，这样更新模板时不必反复合并同一个文件。

| 文件位置 | 默认行为 |
|---|---|
| `projects/<项目名>/` 中的模型、训练脚本、配置、依赖、对照实验 | 由自己的仓库跟踪，官方更新不占用这些路径 |
| 仓库根目录或各项目下的 `data/`、`runs/`、`outputs/`、`checkpoints/`、`logs/` | 忽略数据和生成物。实验的数据读取代码建议放在 `data.py` 或 `src/data/` |
| 本地虚拟环境、缓存、平台下载记录、日志、`.env` 和常见模型权重 | 默认忽略。可提交不含真实凭据的 `.env.example` |

若一个路径只需要在本机从 Git 排除、仍要参与平台文件夹上传，可把规则写到本机的 `.git/info/exclude`。忽略规则不影响已经提交的文件。公开 Fork 提交前仍需检查 `git status --short`，尤其是放在自定义路径中的原始数据。

## 同步官方更新

在本地仓库根目录运行一条命令即可更新当前分支。公开 Fork、直接克隆和保留模板提交历史的独立私有仓库都适用。需要 Git 2.38 或更新版本和 Python 3，无需安装训练依赖。

```sh
python update.py
```

脚本直接获取官方 `master`，无需配置 `upstream`，不会修改远端配置或推送代码。请先用 `git status` 检查未保存的工作。遇到未提交或未跟踪的文件、预合并冲突、新增路径与本地数据重名或合并结果涉及 `projects/` 时，脚本会在合并前停止。分支已经分叉时，Git 会创建本地合并提交，请先配置 Git 用户名和邮箱。

**首次建立私有仓库**时，在 GitHub 创建空的 Private 仓库，不初始化 README。将下面的地址替换成自己的私有仓库地址。请保留完整的克隆历史，下载 ZIP 或通过 Use this template 新建的仓库缺少合并所需的共同历史。

```sh
git clone https://github.com/gzu-dise-lab/dise-pytorch-template.git my-lab
cd my-lab
git remote set-url origin https://github.com/YOUR-ACCOUNT/my-lab.git
git remote -v
```

确认 `origin` 指向自己的私有仓库后，执行 `git push -u origin master`。已有独立仓库且配置好个人远端的用户可跳过这一步。

**旧版用户**若已有官方 `upstream`，可在工作区干净时执行一次 `git fetch upstream` 和 `git merge upstream/master` 获取脚本。以后只需运行 `python update.py`。更新后可运行 `python -B -m unittest discover -s tests`，再复评一组自己的固定样本。

维护约定见 [CONTRIBUTING.md](CONTRIBUTING.md) 与 [AGENTS.md](AGENTS.md)。可通过 `python run.py --help`、`python compare.py --help` 查看完整参数。
