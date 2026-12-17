"""用二维合成点演示一次自定义更新和独立评估。"""

import argparse
from pathlib import Path

import torch
from torch import Tensor, nn
from torch.optim import Optimizer

from framework.api import (
    PerformancePolicy, Protocol, accelerator, evaluate, fit, performance_plan, reporter,
    runtime, save_weights, write_predictions,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    ctx = runtime(device=args.device, out=args.out)
    if ctx.world_size > 1:
        parser.error("此示例仅支持单进程，请设置 WORLD_SIZE=1 或自行实现分布式训练")
    if ctx.has_data:
        parser.error("此示例仅使用合成点。请先将下方数据替换为读取外部数据的代码")
    print("使用离线合成点，训练 4 个，测试 2 个")
    torch.manual_seed(args.seed)

    # 点的两个坐标之和大于零时类别为 1。测试点与训练点分开。
    train_x = torch.tensor([[-2., 0.], [0., -2.], [2., 0.], [0., 2.]])
    train_y = torch.tensor([0, 0, 1, 1])
    inputs = [("a", torch.tensor([-1., -1.])), ("b", torch.tensor([1., 1.]))]
    targets = {"a": 0, "b": 1}

    plan = performance_plan(ctx.device, PerformancePolicy(num_workers=0, pin_memory=False))
    engine = accelerator(plan)

    def step(model: nn.Module, batch: tuple[Tensor, Tensor],
             optimizer: Optimizer, device: torch.device) -> Tensor:
        """自定义步骤负责完整更新。模型输出为每个点的两个类别得分。"""
        x, y = batch
        optimizer.zero_grad()
        with engine.autocast():
            logits = model(engine.move(x))
            loss = nn.functional.cross_entropy(logits, engine.move(y))
        if not torch.isfinite(loss):
            raise FloatingPointError("训练损失非有限，已停止更新")
        engine.backward(loss)
        engine.step(optimizer)
        return loss.detach()

    report = reporter(ctx, precision=plan.precision)
    with report.task("linear") as task:
        model = nn.Linear(2, 2).to(ctx.device)
        optimizer = torch.optim.SGD(model.parameters(), lr=0.5)
        history = fit(model, [(train_x, train_y)], optimizer, step=step,
                      epochs=1, device=ctx.device, task=task)
        weights = ctx.output_dir / "weights.pt"
        save_weights(model, weights)
        task.update("evaluating", weights=weights)
        model.eval()

        @torch.inference_mode()
        def predict(point: Tensor) -> int:
            logits = model(point.to(ctx.device))
            if not torch.isfinite(logits).all():
                raise FloatingPointError("预测得分非有限")
            return int(logits.argmax().item())

        result = evaluate(
            Path(__file__).parent.name, predict, inputs, targets=targets,
            protocol=Protocol("synthetic-points", "test", "classification",
                              version="1", labels=("0", "1")),
            metadata={"seed": args.seed, "device": ctx.device, "history": history,
                      "weights": "weights.pt", "model": str(model), "inference": "argmax"},
        )
        path = write_predictions(result, ctx.output_dir / "predictions.json")
        task.update("evaluating", predictions=path, split="test", count=len(inputs),
                    metrics={"test.accuracy": result.value})
        print("预测文件", path)


if __name__ == "__main__":
    main()
