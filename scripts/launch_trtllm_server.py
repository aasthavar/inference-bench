"""Launch TensorRT-LLM server inside Docker container."""
import os
import sys
import argparse
import subprocess
import hydra
from hydra import initialize, compose

def run_command(cmd, env=None, detach=False):
    print(f"Running: {' '.join(cmd)}")
    if detach:
        return subprocess.Popen(cmd, env=env)
    result = subprocess.run(cmd, env=env, capture_output=True, text=True)
    if result.returncode != 0:
        print("Error:", result.stderr)
        sys.exit(result.returncode)
    return result.stdout


def load_config(config_file: str):
    config_path, config_name = os.path.split(config_file)  # split config_file into directory and name
    config_name = os.path.splitext(config_name)[0]         # drop .yaml
    
    config_path = "../" + config_path                      # relative to src/
    print(f"config_path: {config_path}")
    print(f"config_name: {config_name}")
    
    with initialize(config_path=config_path, version_base=None):
        cfg = compose(config_name=config_name)
    return cfg


def dict_to_argv(args):
    argv = []
    for key, value in args.items():
        arg_name = f"--{key}"
        if type(value) is not bool:
            argv.append(arg_name)
            argv.append(str(value))
    return ' '.join(argv)
    # return argv


def main(args):
    hf_token = os.getenv("HF_TOKEN")
    if not hf_token:
        raise ValueError("Hugging Face token not provided in config or env var HF_TOKEN")
    
    model = args.model
    port = args.server.port
    docker_args = args.docker
    server_args = dict_to_argv(args.server)
    print(f"server_args: {server_args}")
    shm_size = docker_args.get("shm_size", "2g")
    docker_image = docker_args.get("image", "nvcr.io/nvidia/tensorrt-llm/release")
    
    docker_cmd = [
        "docker", "run", "--rm", "-d", 
        "--name", "trtllm_server",
        "--net", "host",
        "--shm-size", shm_size,
        "--ulimit", "memlock=-1",
        "--ulimit", "stack=67108864",
        "--gpus=all",
        "-p", f"{port}:{port}",
        docker_image, 
        "bash", "-c", # inside container → hf login + serve
        f"huggingface-cli login --token {hf_token} && "
        f"trtllm-serve serve {model} {server_args}"
        # f"trtllm-serve serve {model} --port 8000"
    ]
    # print(f"docker_cmd: {' '.join(docker_cmd)}")
    
    # print("Launching TRTLLM server inside Docker...")
    container = run_command(docker_cmd, detach=True)

    print("\n TRTLLM server started.")
    print(f"Test with:\n  curl http://localhost:{port}/v1/models | jq")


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
    
    main(args)
