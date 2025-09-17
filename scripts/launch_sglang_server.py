"""
Deploy sglang server with configurations specified in a hydra config file just like vllm
"""

import os
import sys

from sglang.srt.entrypoints.http_server import launch_server
from sglang.srt.server_args import prepare_server_args
from sglang.srt.utils import kill_process_tree

import argparse
import hydra
from hydra import initialize, compose


def load_config(config_file: str):
    config_path, config_name = os.path.split(config_file)  # split config_file into directory and name
    config_name = os.path.splitext(config_name)[0]         # drop .yaml
    
    config_path = "../" + config_path                      # relative to src/
    print(f"config_path: {config_path}")
    
    with initialize(config_path=config_path, version_base=None):
        cfg = compose(config_name=config_name)
    return cfg

def dict_to_argv(args):
        argv = []
        for key, value in args.items():
            arg_name = f"--{key.replace('_', '-')}" # replace underscores with dashes for CLI convention
            if type(value) is not bool:
                argv.append(arg_name)
                argv.append(str(value))
        return argv

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    
    parser.add_argument(
        "--config",  #TODO: split into "--config-path",  "--config-name"
        type=str, 
        required=True, 
        help="Path to Hydra config yaml"
    )
    parser_args = parser.parse_args()
    
    args = load_config(parser_args.config)
        
    server_args = prepare_server_args(dict_to_argv(args))
    # print(f"server_args: {server_args}")
    try:
        launch_server(server_args)
    finally:
        kill_process_tree(os.getpid(), include_parent=False)