import os
import json
import requests
import logging
from typing import Optional

# import warnings
# warnings.filterwarnings(
#     "ignore",
#     # category=FutureWarning,
# )

logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)  # ensure info-level messages are captured
handler = logging.StreamHandler()
formatter = logging.Formatter("[%(levelname)s] %(name)s : L%(lineno)d: %(message)s")
handler.setFormatter(formatter)
logger.addHandler(handler)
logger.propagate = False


from uvicorn.config import LOGGING_CONFIG

    LOGGING_CONFIG["formatters"]["default"][
        "fmt"
    ] = "[%(asctime)s] %(levelprefix)s %(message)s"
    LOGGING_CONFIG["formatters"]["default"]["datefmt"] = "%Y-%m-%d %H:%M:%S"
    LOGGING_CONFIG["formatters"]["access"][
        "fmt"
    ] = '[%(asctime)s] %(levelprefix)s %(client_addr)s - "%(request_line)s" %(status_code)s'
    LOGGING_CONFIG["formatters"]["access"]["datefmt"] = "%Y-%m-%d %H:%M:%S"


def is_file_valid_json(path) -> bool:
    # Adapted from
    # https://github.com/sgl-project/sglang/blob/58f10679e1850fdc86046057c23bac5193156de9/python/sglang/bench_serving.py#L620
    if not os.path.isfile(path):
        return False

    # TODO can fuse into the real file open later
    try:
        with open(path) as f:
            json.load(f)
        return True
    except json.JSONDecodeError as e:
        print(
            f"{path} exists but json loading fails ({e=}), thus treat as invalid file"
        )
        return False
    

def download_and_cache_file(url: str, path: Optional[str], name: str,
                            timeout: int) -> str:
    # Adapted from
    # https://github.com/sgl-project/sglang/blob/58f10679e1850fdc86046057c23bac5193156de9/python/sglang/bench_serving.py#L586
    """Read and cache a file from a url."""

    # Check if the path is valid and if the file exists
    if path is None or not os.path.exists(path):
        raise ValueError("download_path is not provided or does not exist")
    filename = os.path.join(path, name)

    if is_file_valid_json(filename):
        return filename

    print(f"Downloading from {url} to {filename}")

    # Stream the response to show the progress bar
    response = requests.get(url, stream=True, timeout=timeout)
    response.raise_for_status()  # Check for request errors

    # Total size of the file in bytes
    total_size = int(response.headers.get("content-length", 0))
    chunk_size = 1024  # Download in chunks of 1KB

    # Use tqdm to display the progress bar
    with open(filename, "wb") as f, tqdm(
            desc=filename,
            total=total_size,
            unit="B",
            unit_scale=True,
            unit_divisor=1024,
    ) as bar:
        for chunk in response.iter_content(chunk_size=chunk_size):
            f.write(chunk)
            bar.update(len(chunk))

    return filename