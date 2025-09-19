import json
import hydra
import sys
import os
import argparse
from hydra import initialize, compose
from omegaconf import DictConfig, OmegaConf

# @hydra.main(version_base=None, config_path="../configs/llama", config_name="vllm_benchmark")
# def my_app(cfg: DictConfig):
#     print(json.dumps(OmegaConf.to_container(cfg), indent=4))
#     # print(OmegaConf.to_yaml(cfg))
    
# if __name__ == "__main__":
#     my_app()  # pylint: disable=no-value-for-parameter
    
    
# @hydra.main(config_path=None, version_base=None)
def main(cfg: DictConfig):
    print("Loaded Hydra config:\n")
    print(OmegaConf.to_yaml(cfg))
    
def load_config(config_file: str):
    # split config_file into directory and name
    config_path, config_name = os.path.split(config_file)
    config_name = os.path.splitext(config_name)[0]  # drop .yaml
    
    config_path = "../" + config_path # relative to src/
    print(f"config_path: {config_path}")
    
    with initialize(config_path=config_path, version_base=None):
        cfg = compose(config_name=config_name)
    return cfg


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, required=True, help="Path to Hydra config yaml")
    args = parser.parse_args()
    
    cfg = load_config(args.config)
    main(cfg)