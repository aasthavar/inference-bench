#!/usr/bin/env python3
"""
Run an async benchmark for a single experiment config.
Usage:
  conda activate bench
  python src/benchmark_serving.py --config configs/llama/vllm_benchmark.yaml
"""

"""
Current:
- name runs meaningfully

TODOs:
- get gpu utilzation stats, memory, latency and throughput per run
- add additional-sampling-params
- capture input token distribution - save this in results, and control input tokens:  tokens (mean, std)
- add flush_cache
- add warmpup steps
- add apply_chat_template
- add prompt template
- add dataset: random, shared_prefix
- maybe use uvicorn
"""

import os
import argparse
import asyncio
import dataclasses
import json
import csv
import random
import time
import warnings
from dataclasses import dataclass
from typing import AsyncGenerator, List, Optional, Tuple

import numpy as np
import pandas as pd
from backend_request_func import (ASYNC_REQUEST_FUNCS, RequestFuncInput, RequestFuncOutput)
from tqdm.asyncio import tqdm
from transformers import AutoTokenizer, PreTrainedTokenizerBase

try:
    from vllm.transformers_utils.tokenizer import get_tokenizer
except ImportError:
    from backend_request_func import get_tokenizer

try:
    from vllm.utils import FlexibleArgumentParser
except ImportError:
    from argparse import ArgumentParser as FlexibleArgumentParser


import shutil
from datetime import datetime
import sys
import hydra
from hydra import initialize, compose
from omegaconf import DictConfig, OmegaConf
from dataset_factory import get_input_requests, SampleRequest
from pathlib import Path
from utils import logger

@dataclass
class BenchmarkMetrics:
    completed: int
    total_input: int
    total_output: int
    request_throughput: float
    request_goodput: float
    output_throughput: float
    total_token_throughput: float
    mean_ttft_ms: float
    median_ttft_ms: float
    std_ttft_ms: float
    percentiles_ttft_ms: List[Tuple[float, float]]
    mean_tpot_ms: float
    median_tpot_ms: float
    std_tpot_ms: float
    percentiles_tpot_ms: List[Tuple[float, float]]
    mean_itl_ms: float
    median_itl_ms: float
    std_itl_ms: float
    percentiles_itl_ms: List[Tuple[float, float]]
    mean_e2el_ms: float # e2el: end-to-end latency per request
    median_e2el_ms: float
    std_e2el_ms: float
    percentiles_e2el_ms: List[Tuple[float, float]]


async def get_request(
    input_requests: List[SampleRequest],
    request_rate: float,
    burstiness: float = 1.0,
) -> AsyncGenerator[Tuple[int, SampleRequest], None]:
    """
    Asynchronously generates requests at a specified rate 
    with OPTIONAL burstiness.
    
    Args:
        input_requests: A list of input requests, each represented as a tuple.
        request_rate: The rate at which requests are generated (requests/s).
        burstiness (optional): The burstiness factor of the request generation. 
            Only takes effect when request_rate is not inf.
            Default value is 1, which follows a Poisson process.
            Otherwise, the request intervals follow a gamma distribution.
            A lower burstiness value (0 < burstiness < 1) results 
            in more bursty requests, while a higher burstiness value 
            (burstiness > 1) results in a more uniform arrival of requests.
    """
    # calculate scale parameter theta to maintain the desired request_rate.
    assert burstiness > 0, (f"A positive burstiness factor is expected, but given {burstiness}.")
    
    theta = 1.0 / (request_rate * burstiness)
    input_requests = iter(input_requests)
    for i, request in enumerate(input_requests):
        yield i, request
        # if the request rate is infinity, then we don't need to wait.
        if request_rate == float("inf"):
            continue
        # sample the request interval from the gamma distribution if burstiness is 1, it follows exponential distribution.
        interval = np.random.gamma(shape=burstiness, scale=theta)
        # the next request will be sent after the interval.
        await asyncio.sleep(interval)


def calculate_metrics(
    input_requests: List[Tuple[str, int, int]],
    outputs: List[RequestFuncOutput],
    dur_s: float,
    tokenizer: PreTrainedTokenizerBase,
    selected_percentile_metrics: List[str],
    selected_percentiles: List[float],
) -> Tuple[BenchmarkMetrics, List[int]]:
    actual_output_lens: List[int] = []
    total_input = 0
    completed = 0
    good_completed = 0
    itls: List[float] = []
    tpots: List[float] = []
    all_tpots: List[float] = []
    ttfts: List[float] = []
    e2els: List[float] = []
    for i in range(len(outputs)):
        if outputs[i].success:
            # We use the tokenizer to count the number of output tokens for all
            # serving backends instead of looking at len(outputs[i].itl) since
            # multiple output tokens may be bundled together
            # Note : this may inflate the output token count slightly
            output_len = len(tokenizer(outputs[i].generated_text, add_special_tokens=False).input_ids)
            actual_output_lens.append(output_len)
            total_input += input_requests[i].prompt_len
            tpot = 0
            if output_len > 1:
                tpot = (outputs[i].latency - outputs[i].ttft) / (output_len - 1)
                tpots.append(tpot)
            outputs[i].tpot = sum(tpots) / len(tpots) if len(tpots) else 0
            # Note: if output_len <= 1, we regard tpot as 0 for goodput
            all_tpots.append(tpot)
            itls += outputs[i].itl
            ttfts.append(outputs[i].ttft)
            e2els.append(outputs[i].latency)
            completed += 1
        else:
            actual_output_lens.append(0)
            outputs[i].tpot = 0

    if completed == 0:
        warnings.warn("All requests failed. This is likely due to a misconfiguration on the benchmark arguments.", stacklevel=2)
    
    metrics = BenchmarkMetrics(
        completed=completed,
        total_input=total_input,
        total_output=sum(actual_output_lens),
        request_throughput=completed / dur_s,
        request_goodput=good_completed / dur_s,
        output_throughput=sum(actual_output_lens) / dur_s,
        total_token_throughput=(total_input + sum(actual_output_lens)) / dur_s,
        mean_ttft_ms=np.mean(ttfts or 0) * 1000,  # Note: ttfts is empty if streaming is not supported by backend
        std_ttft_ms=np.std(ttfts or 0) * 1000,
        median_ttft_ms=np.median(ttfts or 0) * 1000,
        percentiles_ttft_ms=[(p, np.percentile(ttfts or 0, p) * 1000) for p in selected_percentiles],
        mean_tpot_ms=np.mean(tpots or 0) * 1000,
        std_tpot_ms=np.std(tpots or 0) * 1000,
        median_tpot_ms=np.median(tpots or 0) * 1000,
        percentiles_tpot_ms=[(p, np.percentile(tpots or 0, p) * 1000) for p in selected_percentiles],
        mean_itl_ms=np.mean(itls or 0) * 1000,
        std_itl_ms=np.std(itls or 0) * 1000,
        median_itl_ms=np.median(itls or 0) * 1000,
        percentiles_itl_ms=[(p, np.percentile(itls or 0, p) * 1000) for p in selected_percentiles],
        mean_e2el_ms=np.mean(e2els or 0) * 1000,
        std_e2el_ms=np.std(e2els or 0) * 1000,
        median_e2el_ms=np.median(e2els or 0) * 1000,
        percentiles_e2el_ms=[(p, np.percentile(e2els or 0, p) * 1000) for p in selected_percentiles],
    )

    return metrics, actual_output_lens


async def benchmark(
    backend: str,
    api_url: str,
    base_url: str,
    model_id: str,
    tokenizer: PreTrainedTokenizerBase,
    input_requests: List[SampleRequest],
    request_rate: float,
    burstiness: float,
    disable_tqdm: bool,
    profile: bool,
    selected_percentile_metrics: List[str],
    selected_percentiles: List[str],
    ignore_eos: bool,
    max_concurrency: Optional[int],
):
    if backend in ASYNC_REQUEST_FUNCS:
        request_func = ASYNC_REQUEST_FUNCS[backend]
    else:
        raise ValueError(f"Unknown backend: {backend}")

    logger.info("starting initial single prompt test run...")
    test_request = input_requests[0]
    test_input = RequestFuncInput(
        model=model_id,
        prompt=test_request.prompt,
        api_url=api_url,
        prompt_len=test_request.prompt_len,
        output_len=test_request.expected_output_len,
    )
    test_output = await request_func(request_func_input=test_input)
    if not test_output.success:
        raise ValueError(
            "Initial test run failed - Please make sure benchmark arguments "
            f"are correctly specified. Error: {test_output.error}")
    else:
        logger.info("Initial test run completed. Starting main benchmark run...")

    if profile:
        logger.info("starting profiler...")
        profile_input = RequestFuncInput(
            model=model_id,
            prompt=test_request.prompt,
            api_url=base_url+"/start_profile",
            prompt_len=test_request.prompt_len,
            output_len=test_request.expected_output_len,

        )
        profile_output = await request_func(request_func_input=profile_input)
        if profile_output.success:
            logger.info("profiler started")

    if burstiness == 1.0:
        distribution = "poisson process"
    else:
        distribution = "gamma distribution"

    logger.info(f"Traffic request rate: {request_rate}")
    logger.info(f"Burstiness factor: {burstiness} ({distribution})")
    logger.info(f"Maximum request concurrency: {max_concurrency}")

    pbar = None if disable_tqdm else tqdm(total=len(input_requests))

    # this can be used once the minimum Python version is 3.10 or higher, and it will simplify the code in limited_request_func.
    # semaphore = (asyncio.Semaphore(max_concurrency) if max_concurrency else contextlib.nullcontext())
    semaphore = (asyncio.Semaphore(max_concurrency) if max_concurrency else None)

    async def limited_request_func(request_func_input, pbar):
        if semaphore is None:
            return await request_func(request_func_input=request_func_input, pbar=pbar)
        async with semaphore:
            return await request_func(request_func_input=request_func_input, pbar=pbar)

    benchmark_start_time = time.perf_counter()
    tasks: List[asyncio.Task] = []
    expected: List[str] = []
    async for i, request in get_request(input_requests, request_rate, burstiness):
        request_func_input = RequestFuncInput(
            model=model_id,
            prompt=request.prompt,
            api_url=api_url,
            prompt_len=request.prompt_len,
            output_len=request.expected_output_len,
        )
        tasks.append(asyncio.create_task(limited_request_func(request_func_input=request_func_input, pbar=pbar)))
    
    outputs: List[RequestFuncOutput] = await asyncio.gather(*tasks)

    if profile:
        logger.info("stopping profiler...")
        profile_input = RequestFuncInput(
            model=model_id,
            prompt=test_request.prompt,
            api_url=base_url+"/stop_profile",
            prompt_len=test_request.prompt_len,
            output_len=test_request.expected_output_len,
        )
        profile_output = await request_func(request_func_input=profile_input)
        if profile_output.success:
            logger.info("profiler stopped")

    if pbar is not None:
        pbar.close()

    benchmark_duration = time.perf_counter() - benchmark_start_time

    metrics, actual_output_lens = calculate_metrics(
        input_requests=input_requests,
        outputs=outputs,
        dur_s=benchmark_duration,
        tokenizer=tokenizer,
        selected_percentile_metrics=selected_percentile_metrics,
        selected_percentiles=selected_percentiles,
    )

    print("{s:{c}^{n}}".format(s=' Serving Benchmark Result ', n=50, c='='))
    print("{:<40} {:<10}".format("Successful requests:", metrics.completed))
    print("{:<40} {:<10.2f}".format("Benchmark duration (s):", benchmark_duration))
    print("{:<40} {:<10}".format("Total input tokens:", metrics.total_input))
    print("{:<40} {:<10}".format("Total generated tokens:", metrics.total_output))
    print("{:<40} {:<10.2f}".format("Request throughput (req/s):", metrics.request_throughput))
    print("{:<40} {:<10.2f}".format("Output token throughput (tok/s):", metrics.output_throughput))
    print("{:<40} {:<10.2f}".format("Total Token throughput (tok/s):", metrics.total_token_throughput))

    result = {
        "duration": benchmark_duration,
        "completed": metrics.completed,
        "total_input_tokens": metrics.total_input,
        "total_output_tokens": metrics.total_output,
        "request_throughput": metrics.request_throughput,
        "output_throughput": metrics.output_throughput,
        "total_token_throughput": metrics.total_token_throughput,
        "ttft_description": pd.Series([output.ttft for output in outputs]).describe().to_dict(),
        "tpot_description": pd.Series([output.tpot for output in outputs]).describe().to_dict(),
        "input_lens": [output.prompt_len for output in outputs],
        "output_lens": actual_output_lens,
        "ttfts": [output.ttft for output in outputs],
        "itls": [output.itl for output in outputs],
        "errors": [output.error for output in outputs],
    }

    ret = [{
        'generated': output.generated_text,
        'expected': gt
    } for output, gt in zip(outputs, expected)]

    def process_one_metric(
        metric_attribute_name: str, # E.g., "ttft"
        metric_name: str, # E.g., "TTFT"
        metric_header: str, # E.g., "Time to First Token"
    ):
        if metric_attribute_name not in selected_percentile_metrics:
            return
        print("{s:{c}^{n}}".format(s=metric_header, n=50, c='-'))
        print("{:<40} {:<10.2f}".format(f"Mean {metric_name} (ms):", getattr(metrics, f"mean_{metric_attribute_name}_ms")))
        print("{:<40} {:<10.2f}".format(f"Median {metric_name} (ms):", getattr(metrics, f"median_{metric_attribute_name}_ms")))
        
        result[f"mean_{metric_attribute_name}_ms"] = getattr(metrics, f"mean_{metric_attribute_name}_ms")
        result[f"median_{metric_attribute_name}_ms"] = getattr(metrics, f"median_{metric_attribute_name}_ms")
        result[f"std_{metric_attribute_name}_ms"] = getattr(metrics, f"std_{metric_attribute_name}_ms")
        
        for p, value in getattr(metrics, f"percentiles_{metric_attribute_name}_ms"):
            p_word = str(int(p)) if int(p) == p else str(p)
            print("{:<40} {:<10.2f}".format(f"P{p_word} {metric_name} (ms):", value))
            result[f"p{p_word}_{metric_attribute_name}_ms"] = value

    process_one_metric("ttft", "TTFT", "Time to First Token")
    process_one_metric("tpot", "TPOT", "Time per Output Token (excl. 1st token)")
    process_one_metric("itl", "ITL", "Inter-token Latency")
    process_one_metric("e2el", "E2EL", "End-to-end Latency")
    
    print("=" * 50)
    
    return result, ret


async def run_single_benchmark(args: DictConfig, concurrency: int, request_rate: float, run_dir):
    logger.info(f"\nRunning benchmark with concurrency={concurrency}, request_rate={request_rate}")

    backend = args.backend
    model_id = args.model
    
    tokenizer_id = args.tokenizer if args.tokenizer is not None else args.model

    api_url = f"http://{args.host}:{args.port}{args.endpoint}"
    base_url = f"http://{args.host}:{args.port}"

    tokenizer = get_tokenizer(tokenizer_id, trust_remote_code=args.trust_remote_code)

    input_requests = get_input_requests(args=args, tokenizer=tokenizer)
 
    benchmark_result, ret = await benchmark(
            backend=backend,
            api_url=api_url,
            base_url=base_url,
            model_id=model_id,
            tokenizer=tokenizer,
            input_requests=input_requests,
            request_rate=request_rate,
            burstiness=args.burstiness,
            disable_tqdm=args.disable_tqdm,
            profile=args.profile,
            selected_percentile_metrics=args.percentile_metrics,
            selected_percentiles=args.metric_percentiles,
            ignore_eos=args.ignore_eos,
            max_concurrency=concurrency,
        )

    if args.save_results:

        results = {
            "backend": backend,
            "model_id": model_id,
            "tokenizer_id": tokenizer_id,
            "burstiness": args.burstiness,
            "num_prompts": args.num_prompts,
            "max_concurrency": concurrency,
            "request_rate": request_rate if request_rate < float("inf") else "inf",
        }
        results = {"outputs": ret, **results, **benchmark_result}
        
        # result_file_name = f"{args.results_dir}/{args.backend}_{args.gpu}_c{concurrency}_r{request_rate}_n{args.num_prompts}.csv"
        
        result_file_name = os.path.join(
            run_dir, 
            f"{args.backend}_{args.gpu}_c{concurrency}_r{request_rate}_n{args.num_prompts}.csv"
        )
        
        file_exists = os.path.isfile(result_file_name)
        with open(result_file_name, mode="a", newline='', encoding="utf-8") as csvfile:
            writer = csv.DictWriter(csvfile, fieldnames=results.keys())
            if not file_exists:
                writer.writeheader()
            writer.writerow(results)
        print(f"results saved to: {result_file_name}")


async def main(args: DictConfig, run_dir):
    random.seed(args.seed)
    np.random.seed(args.seed)

    if args.sweep:
        # Iterate over all concurrency × request_rate combinations
        for concurrency in args.concurrency_list:
            for request_rate in args.request_rate_list:
                await run_single_benchmark(args, concurrency, request_rate, run_dir)
    else:
        await run_single_benchmark(args, args.max_concurrency, args.request_rate, run_dir)


# def create_run_directory(results_dir, benchmark_config_file: str, server_config_file: str) -> str:
#     timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
#     run_dir_name = f"run_{timestamp}"
#     run_dir = os.path.join(results_dir, run_dir_name)
#     os.makedirs(run_dir, exist_ok=True)

#     # Copy config file
#     shutil.copy(benchmark_config_file, os.path.join(run_dir, "config.yaml"))
    
#     # # Optionally copy benchmark script
#     # current_script = os.path.abspath(__file__)
#     # shutil.copy(current_script, os.path.join(run_dir, "benchmark_serving.py"))
    
#     # copy server_config_file
#     shutil.copy(server_config_file, os.path.join(run_dir, "server.yaml"))
    
#     # # Make logs folder
#     # os.makedirs(os.path.join(run_dir, "logs"), exist_ok=True)
    
#     return run_dir


# def load_config(config_file: str):
#     config_path, config_name = os.path.split(config_file)  # split config_file into directory and name
#     config_name = os.path.splitext(config_name)[0]         # drop .yaml
    
#     config_path = "../" + config_path                      # relative to src/
#     logger.info(f"config_path: {config_path}")
    
#     with initialize(config_path=config_path, version_base=None):
#         cfg = compose(config_name=config_name)
#     return cfg


# if __name__ == "__main__":
#     parser = argparse.ArgumentParser()
#     parser.add_argument(
#         "--config", 
#         type=str, 
#         required=True, 
#         help="Path to Hydra config yaml"
#     ) # "--config-path",  "--config-name"
#     parser_args = parser.parse_args()
    
#     cfg = load_config(parser_args.config)
#     args = cfg.benchmark
    
#     run_dir = create_run_directory(args.results_dir, parser_args.config, args.server_config_file)
    
#     # run asyncio main
#     asyncio.run(main(args, run_dir))

    
def create_run_directory(
    results_dir: str, 
    config_path: str,   # e.g., "../configs/llama/vllm/benchmark"
    config_name: str,   # e.g., "instruct_throughput.yaml"
    server_config_file: str  # e.g., "~/inference-bench/configs/llama/vllm/serve/baseline.yaml"
) -> str:
    path_parts = Path(config_path).parts  # tuple of path components
    try:
        model = path_parts[-3]      # e.g., llama, phi
        backend = path_parts[-2]    # e.g., vllm, sglang
        preset_type = path_parts[-1]  # either "serve" or "benchmark"
    except IndexError:
        raise ValueError(f"Unexpected config path structure: {config_path}")
    benchmark_preset = Path(config_name).stem  # e.g., instruct_throughput
    serve_preset = Path(server_config_file).stem  # e.g., baseline
    
    timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    run_dir_name = f"{model}_{backend}_{serve_preset}_{benchmark_preset}_{timestamp}"
    run_dir = os.path.join(results_dir, run_dir_name)
    
    config_path = config_path.lstrip("../")
    benchmark_config_file = f"{config_path}/{config_name}"
    server_config_file = os.path.abspath(server_config_file)
    
    os.makedirs(run_dir, exist_ok=True)
    shutil.copy(benchmark_config_file, os.path.join(run_dir, "benchmark.yaml"))
    shutil.copy(server_config_file, os.path.join(run_dir, "serve.yaml"))
    
    # current_script = os.path.abspath(__file__)
    # shutil.copy(current_script, os.path.join(run_dir, "benchmark_serving.py"))
    # os.makedirs(os.path.join(run_dir, "logs"), exist_ok=True)
    return run_dir


def load_config(
    config_path: str,
    config_name: str
):  
    logger.info(f"config_path: {config_path}")
    logger.info(f"config_name: {config_name}")
    
    with initialize(config_path=config_path, version_base=None):
        cfg = compose(config_name=config_name)
    return cfg


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config-path",  # relative to src/ -> needed for hydra initialize
        type=str, 
        required=True, 
        help="hydra config file path"
    )
    parser.add_argument(
        "--config-name", 
        type=str, 
        required=True, 
        help="config file name"
    )    

    parser_args = parser.parse_args()
    
    cfg = load_config(
        config_path=parser_args.config_path, 
        config_name=parser_args.config_name
    )
    args = cfg.benchmark
    logger.info(f"benchmark args: {args}")
    
    # run_dir = create_run_directory(
    #     results_dir=args.results_dir, 
    #     config_path=parser_args.config_path,
    #     config_name=parser_args.config_name,
    #     server_config_file=args.server_config_file
    # )
    # logger.info(f"run_dir: {run_dir}")
    
    # # run asyncio main
    # asyncio.run(main(args, run_dir))