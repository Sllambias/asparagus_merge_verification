"""Resolve every verification config against one step's asparagus configs, one YAML per config, for diffing steps.

Run it with the Python environment of the verification. It needs Hydra but not asparagus itself.
"""

import argparse
import os
import random
import sys
from pathlib import Path

import yaml
from hydra import compose, initialize_config_dir
from hydra.core.global_hydra import GlobalHydra
from hydra.core.hydra_config import HydraConfig
from omegaconf import OmegaConf


def register_resolvers() -> None:
    """The resolvers asparagus registers. version (the run id) is replaced by 0 so steps compare equal."""
    if not OmegaConf.has_resolver("random"):
        OmegaConf.register_new_resolver("random", lambda low, high: random.randint(low, high))
    if not OmegaConf.has_resolver("eval"):
        OmegaConf.register_new_resolver("eval", eval)
    if not OmegaConf.has_resolver("version"):
        OmegaConf.register_new_resolver("version", lambda resume_training, run_dir: 0)


def resolve(verify_configs: Path, repo_configs: Path, config_name: str) -> dict:
    GlobalHydra.instance().clear()
    with initialize_config_dir(config_dir=str(verify_configs), version_base="1.2"):
        cfg = compose(
            config_name=config_name,
            overrides=[f"hydra.searchpath=[file://{repo_configs}]"],
            return_hydra_config=True,
        )
        OmegaConf.set_struct(cfg, False)
        cfg.hydra.runtime.output_dir = "/output_dir"
        HydraConfig.instance().set_config(cfg)
        resolved = OmegaConf.to_container(cfg, resolve=True)
    resolved.pop("hydra")
    return resolved


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-configs", type=Path, required=True, help="configs/ of the exported code of one step")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("configs", nargs="+", help="Config names, such as verify/fingerprint/pretrain_resenc_b")
    args = parser.parse_args()
    verify_configs = Path(__file__).resolve().parent / "configs"
    # Fixed values for the environment variables the configs read, so they resolve the same at every step
    os.environ["VERIFY_STEP"] = "resolved"
    for name in ["ASPARAGUS_DATA", "ASPARAGUS_RAW_LABELS", "ASPARAGUS_MODELS"]:
        os.environ[name] = f"/{name}"
    for name in ["PRETRAINED_CKPT", "ULTRADINO_CKPT", "PRIMUS_CKPT"]:
        os.environ[name] = f"/{name}.ckpt"
    register_resolvers()
    args.out.mkdir(parents=True, exist_ok=True)
    failures = 0
    for config_name in args.configs:
        out_file = args.out / (config_name.replace("/", "__") + ".yaml")
        try:
            resolved = resolve(verify_configs, args.repo_configs.resolve(), config_name)
        except Exception as error:
            failures += 1
            print(f"FAIL {config_name}: {type(error).__name__}: {error}")
            continue
        out_file.write_text(yaml.safe_dump(resolved, sort_keys=True))
        print(f"ok   {config_name} -> {out_file}")
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()
