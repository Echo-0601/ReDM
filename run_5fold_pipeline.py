"""文件用途：一键编排 5 折主线流程，训练检测器、训练条件图扩散攻击模型并执行评估。

主线定位：当前实验的总入口脚本，便于复现实验主线流程。
"""

import argparse
import os
import subprocess
import sys


PROJECT_ROOT = os.path.abspath(os.path.dirname(__file__))


def run_cmd(args, dry_run=False):
    print(f"Running: {' '.join(args)}")
    if dry_run:
        script_path = args[1] if len(args) > 1 else ""
        if script_path and script_path.endswith(".py") and not os.path.exists(script_path):
            raise FileNotFoundError(f"Entry script does not exist: {script_path}")
        print("dry-run: entry exists; command not executed.")
        return
    env = os.environ.copy()
    env.setdefault("PYTHONIOENCODING", "utf-8:replace")
    subprocess.run(args, check=True, cwd=PROJECT_ROOT, env=env)


def build_pipeline_steps():
    return [
        (
            "Step 1/3: train 5-fold detector (RGCN)...",
            [
                sys.executable,
                os.path.join(PROJECT_ROOT, "scripts_train", "train_models_5fold.py"),
                "--model",
                "RGCN",
            ],
        ),
        (
            "Step 2/3: train 5-fold diffusion attack model...",
            [sys.executable, os.path.join(PROJECT_ROOT, "scripts_train", "train_diffusion_5fold.py")],
        ),
        (
            "Step 3/3: run current benchmark evaluation (eval_master)...",
            [sys.executable, os.path.join(PROJECT_ROOT, "scripts_eval", "eval_master.py")],
        ),
    ]


def main():
    parser = argparse.ArgumentParser(description="Run the standard 5-fold train -> attack -> eval pipeline.")
    parser.add_argument("--dry-run", action="store_true", help="Verify the three entry scripts without launching train/eval.")
    args = parser.parse_args()

    for title, cmd in build_pipeline_steps():
        print(title)
        run_cmd(cmd, dry_run=args.dry_run)

    suffix = "dry-run verification passed" if args.dry_run else "train -> eval"
    print(f"\nPipeline finished: {suffix}")


if __name__ == "__main__":
    main()