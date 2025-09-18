"""Script to stop the TRTLLM server Docker container."""
import os
import sys
import subprocess

def run_command(cmd, env=None, detach):
    print(f"Running: {' '.join(cmd)}")
    if detach:
        return subprocess.Popen(cmd, env=env)
    
    result = subprocess.run(
        cmd, 
        env=env, 
        capture_output=True, 
        text=True
    )
    if result.returncode != 0:
        print("Error:", result.stderr)
        sys.exit(result.returncode)
    return result.stdout

# NOTE: name "trtllm_server" is hardcoded in launch_trtllm_server.py
if __name__ == "__main__":
    cmd = [
        "docker", "stop", "trtllm_server"
    ]
    run_command(cmd, detach=True)
    print("\n TRTLLM server stopped.")
    