"""同一批输入、相同的判决规则，分别训练或加载参与对照的模型。"""

import gc
import json
import platform
from dataclasses import asdict
from argparse import Namespace
from collections.abc import Callable
from pathlib import Path

import torch
from torch import nn

from examples import cnn, data, folders, mlp
from framework.api import (
    PerformancePolicy, performance_plan, Protocol, compare, device_info, evaluate, fit, input_path, load_weights, reporter,
    runtime, save_weights, write_predictions, write_report,
)

MODELS = {"mlp": mlp.build_model, "cnn": cnn.build_model}


def _predictor(model: nn.Module, device: str) -> Callable[[torch.Tensor], int]:
    model.eval()

    @torch.inference_mode()
    def predict(image: torch.Tensor) -> int:
        logits = model(image.unsqueeze(0).to(device))
        if logits.shape != (1, 2) or not torch.isfinite(logits).all():
            raise ValueError("模型应为每张图返回两个有限的分类得分")
        return int(logits.argmax(dim=1).item())

    return predict


def run(args: Namespace) -> Path:
    """运行命令行指定的实验，返回本次独立输出目录。"""
    env = runtime(device=args.device, data=args.data, out=args.out)
    if env.world_size > 1:
        raise RuntimeError("此示例只支持单进程，请只启动一个进程")
    if env.device == "cpu":
        torch.set_num_threads(1)

    use_images = env.has_data and not args.synthetic
    # 合成数据已在内存中，避免为微小批次启动多个加载进程。
    policy = PerformancePolicy(
        precision=args.precision, non_blocking=args.non_blocking, pin_memory=args.pin_memory,
        num_workers=0 if args.workers is None and not use_images else args.workers,
        batch_bytes=32 * (16 * 16 * 4 + 8),
    )
    plan = performance_plan(env.device, policy) if not args.weights else None
    report = reporter(env, precision=plan.precision if plan else "float32")
    if plan:
        print(f"训练策略 {plan}")
    if use_images:
        images, targets = folders.samples(env.data_dir, args.predict)
        dataset = args.dataset_id or str(env.data_dir.resolve())
        version = f"grayscale-16x16-v1/{args.data_version or 'unversioned'}"
    else:
        if args.dataset_id or args.data_version:
            raise ValueError("标识外部数据集需要提供输入目录")
        images, targets = data.test_samples(args.seed)
        dataset = "synthetic-lines"
        version = f"v1-seed-{args.seed}"
        if args.predict:
            targets = None
    protocol = Protocol(dataset, "predict" if args.predict else "test", "classification",
                        version=version, labels=("0", "1"))
    print(f"设备 {env.device}，数据 {dataset}，输出 {env.output_dir}")

    choices = args.weights or [(key, None) for key in ([args.model] if args.model else MODELS)]
    results = []
    runs = {}
    for index, (architecture, weights) in enumerate(choices, start=1):
        name = f"{architecture}-{index}" if weights and len(choices) > 1 else architecture
        with report.task(name) as task:
            directory = env.output_dir / name
            directory.mkdir()
            torch.manual_seed(args.seed)
            model = MODELS[architecture]().to(env.device)
            info = {"architecture": architecture, "inference": "argmax", "seed": args.seed}
            if weights:
                weights = input_path(weights, env.data_dir)
                task.update("predicting" if args.predict else "evaluating")
                load_weights(model, weights)
                info.update(mode="predict" if args.predict else "evaluate", weights=str(weights.resolve()))
            else:
                resume = input_path(args.resume, env.data_dir) if args.resume else None
                loader = (folders.training_loader(env.data_dir, args.seed, **plan.loader_kwargs()) if use_images
                          else data.training_loader(args.seed, **plan.loader_kwargs()))
                optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
                history = fit(model, loader, optimizer, nn.CrossEntropyLoss(),
                              epochs=args.epochs, device=env.device, resume=resume, policy=plan,
                              checkpoint=directory / "checkpoint.pt", task=task)
                saved = directory / "weights.pt"
                save_weights(model, saved)
                task.update("evaluating", weights=saved)
                info.update(mode="resume" if args.resume else "train",
                            resume=str(resume.resolve()) if resume else None,
                            epochs=args.epochs, history=history, batch_size=loader.batch_size,
                            train_count=len(loader.dataset), optimizer="Adam",
                            lr=optimizer.param_groups[0]["lr"], loss="CrossEntropyLoss",
                            weights=f"{name}/weights.pt")
                del optimizer, loader

            result = evaluate(name, _predictor(model, env.device), images.items(),
                              protocol=protocol, targets=targets, metadata=info)
            del model
            if index < len(choices):
                # 回收训练器可能留下的循环引用，避免下一模型构造时仍保留上一组参数。
                gc.collect()
            predictions = write_predictions(result, directory / "predictions.json")
            task.update("predicting" if args.predict else "evaluating",
                        predictions=predictions, split=protocol.split, count=len(images),
                        metrics={"test.accuracy": result.value} if targets is not None else None)
        runs[name] = {**info, "accuracy": result.value} if targets is not None else info
        results.append(result)
        print(name, f"准确率 {result.value:.2%}" if targets is not None else f"预测 {len(images)} 张")

    if len(results) > 1:
        with report.task("comparison") as task:
            task.update("comparing")
            comparison = compare(results)
            directory = write_report(comparison, env.output_dir / "comparison")
            task.update("comparing", report=directory / "report.json", metrics={
                "comparison.pairs": len(comparison["pairs"]),
                "comparison.blocked": sum(bool(pair["issues"]) for pair in comparison["pairs"]),
            })
        for pair in comparison["pairs"]:
            print(pair["baseline"], pair["candidate"], "分歧数", pair["disagreements"])
    summary = dict(run_id=env.run_id, device=env.device, dataset=dataset, version=version,
                   sample_source="images" if use_images else "synthetic",
                   data_dir=str(env.data_dir.resolve()) if env.has_data else None,
                   data_dir_source="--data" if args.data else ("environment" if env.has_data else None),
                   python_version=platform.python_version(), torch_version=str(torch.__version__),
                   cuda_version=device_info(env.device)["cuda_version"], seed=args.seed,
                   split=protocol.split, count=len(images), runs=runs)
    if plan:
        summary["performance"] = asdict(plan)
    with (env.output_dir / "run.json").open("x", encoding="utf-8") as stream:
        json.dump(summary, stream, indent=2, ensure_ascii=False, allow_nan=False)
    return env.output_dir
