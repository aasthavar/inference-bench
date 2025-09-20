"""
Adopted from:
- https://github.com/NVIDIA/TensorRT-LLM/blob/2e317a7db60ec34305ebff3b69305b0733dd8f86/tensorrt_llm/serve/scripts/benchmark_dataset.py
- https://github.com/vllm-project/vllm/blob/200bbf92e8861e2458a6f90bca73f40cc3b1ad1f/benchmarks/benchmark_dataset.py#L586
"""

"""
Current:
- dataset from local path
- support for single-instruction and conversations dataset
- dataset from local path and HD id

TODOs:
- support for multi-lora
- modality support: images, videos
- add random dataset
- bring your own system prompt

"""

import os
import json
import random
import logging
import requests
from dataclasses import dataclass
from abc import ABC, abstractmethod
from typing import (
    Any, 
    List, 
    Union, 
    Optional, 
    Callable, 
    Mapping
)
from datasets import load_dataset
from transformers import PreTrainedTokenizerBase

logger = logging.getLogger(__name__)

# TODO: read from config file or initilize project level
MIN_PROMPT_LEN = 4       # min tokens for input prompt
MAX_PROMPT_LEN = 1024    # max tokens for input prompt
MAX_TOTAL_LEN = 2048     # sum of input prompt and output completions tokens
SHAREGPT_URL = "https://huggingface.co/datasets/anon8231489123/ShareGPT_Vicuna_unfiltered/resolve/main/ShareGPT_V3_unfiltered_cleaned_split.json"

def is_valid_sequence(
    prompt_len: int,
    output_len: int,
    min_len: int = MIN_PROMPT_LEN,
    max_prompt_len: int = MAX_PROMPT_LEN,
    max_total_len: int = MAX_TOTAL_LEN,
    skip_min_output_len_check: bool = False,
) -> bool:
    prompt_too_short = prompt_len < min_len
    output_too_short = (not skip_min_output_len_check) and (output_len < min_len)
    prompt_too_long = prompt_len > max_prompt_len
    combined_too_long = (prompt_len + output_len) > max_total_len
    # return True if none of the invalid conditions are met
    return not (prompt_too_short or output_too_short or prompt_too_long or combined_too_long)

@dataclass
class SampleRequest:
    """represents a single inference request for benchmarking."""
    prompt: Union[str, Any]
    prompt_len: int
    expected_output_len: int
    # lora_request: Optional[LoRARequest] = None
    # multi_modal_data: Optional[dict] = None
    # system_prompt: Optional[str] = None


class BenchmarkDataset(ABC):
    DEFAULT_SEED = 0
    IS_MULTIMODAL = False
    
    def __init__(
        self,
        # dataset_type: str = "instruct",
        dataset_path: Optional[str] = None,
    ) -> None:
        self.data = []
        # self.dataset_type = dataset_type
        self.dataset_path = dataset_path
        self.seed = self.DEFAULT_SEED
        random.seed(self.DEFAULT_SEED)

    @abstractmethod
    def load_data(self) -> None:
        """load dataset into self.data"""
        raise NotImplementedError("load_data must be implemented in subclassses.")
    
    @abstractmethod
    def sample(
        self, 
        tokenizer: PreTrainedTokenizerBase, 
        num_requests: int,
    ) -> List[SampleRequest]:
        """returns list of SampleRequest objects"""
        raise NotImplementedError("sample must be implemented in subclasses")
    
    def maybe_oversample_requests(self, requests, num_requests) -> None:
        """pad with repeast if dataset is smaller than num_requests"""
        if len(requests) < num_requests:
            additional = random.choices(requests, k=num_requests-len(requests))
            requests.extend(additional)
            logger.info("Oversampled requests to reach %d total samples.", num_requests)
        return requests
  

class LocalDataset(BenchmarkDataset):
    """loads (single-prompt instruction or conversation) data from local JSONL/JSON/CSV file. Add system prompt. Generate sample requests"""
    def __init__(
        self,
        dataset_type: str = "instruct",
        **kwargs
    ) -> None:
        super().__init__(**kwargs)
        self.dataset_type = dataset_type
        self.load_data()
        
    def load_data(self) -> None:
        if self.dataset_path is None:
            raise ValueError("--dataset_path must be provided for loading data")
        
        if self.dataset_path.endswith(".jsonl"):
            with open(self.dataset_path, "r", encoding="utf-8") as f:
                self.data = [json.loads(line) for line in f]
        elif self.dataset_path.endswith(".json"):
            with open(self.dataset_path, "r", encoding="utf-8") as f:
                # self.data = json.load(f)
                # TODO: allowing to test the available dataset - else use json.load directly
                data = json.load(f)
                self.data = data.get("prompts", [])
        elif self.dataset_path.endswith(".csv"):
            self.data = pd.read_csv(self.dataset_path).tolist()
        else:
            raise NotImplementedError("load_data only supports one of [.jsonl, .json, .csv]")
        
        random.shuffle(self.data)
        
    def sample(
        self, 
        tokenizer: PreTrainedTokenizerBase, 
        num_requests: int,
        output_len: Optional[int] = None,
    ) -> List[SampleRequest]:
        samples: list = []
        
        if self.dataset_type == "conversation":
            # filter examples with at least 2 conversations
            self.data = self.data.filter(lambda x: len(x["conversations"]) >= 2)
        
        # TODO: add assert statement to ensure every item in the self.data list must contain prompt inside "text" key
        for entry in self.data:
            if len(samples) >= num_requests:
                break
            
            if self.dataset_type == "instruct":
                prompt = entry["text"]
                # prompt_len = entry["token_count"] # TODO: temporary - this is for testing the availanle dataset
                prompt_len = len(tokenizer(prompt).input_ids)
                expected_output_len = output_len
            elif self.dataset_type == "conversation":
                conv = entry["conversations"]
                prompt, completion = conv[0]["value"], conv[1]["value"]
                prompt_len = len(tokenizer(prompt).input_ids)
                completion_len = len(tokenizer(completion).input_ids)
                expected_output_len = completion_len if output_len else output_len

            # check if sequence length of prompt is acceptable
            if not is_valid_sequence(
                prompt_len=prompt_len, 
                output_len=expected_output_len,
                skip_min_output_len_check=output_len is not None
            ):
                continue
            samples.append(
                SampleRequest(
                    prompt=prompt,
                    prompt_len=prompt_len,
                    expected_output_len=expected_output_len
                )
            )
        samples = self.maybe_oversample_requests(
            requests=samples, 
            num_requests=num_requests
        )
        return samples


class RandomDataset(BenchmarkDataset):
    def __init__(self):
        pass
    
    def load_data(self):
        pass
    
    def sample(
        self, 
        tokenizer: PreTrainedTokenizerBase, 
        num_requests: int,
    ) -> List[SampleRequest]:
        pass
    

class HuggingFaceDataset(BenchmarkDataset):
    def __init__(
        self,
        dataset_id: str,
        dataset_split: str = "train",
        dataset_prompt_key: str = "text",
        dataset_subset: Optional[str] = None,
        **kwargs
    ) -> None:
        super().__init__(dataset_path=dataset_id, **kwargs)
        self.dataset_split = dataset_split
        self.dataset_prompt_key = dataset_prompt_key
        self.dataset_subset = dataset_subset
        self.load_data()
    
    def load_data(self) -> None:
        ds = load_dataset(
            self.dataset_path,
            name=self.dataset_subset,
            split=self.dataset_split,
            # streaming=True
        )
        self.data = ds.shuffle(seed=self.seed)
        logger.info(f"Loaded HF dataset: {self.dataset_path} (split={self.dataset_split}, size={len(self.data)})")
    
    def sample(
        self,
        tokenizer: PreTrainedTokenizerBase,
        num_requests: int,
        output_len: Optional[int] = None
    ) -> List[SampleRequest]:
        samples: list = []
        for entry in self.data:
            if len(samples) >= num_requests:
                break
            
            prompt = entry[self.dataset_prompt_key]
            prompt_len = len(tokenizer(prompt).input_ids)
            
            if not is_valid_sequence(
                prompt_len=prompt_len,
                output_len=output_len,
                skip_min_output_len_check=output_len is not None
            ):
                continue
            
            samples.append(
                SampleRequest(
                    prompt=prompt,
                    prompt_len=prompt_len,
                    expected_output_len=output_len
                )
            )
        samples = self.maybe_oversample_requests(
            requests=samples, 
            num_requests=num_requests
        )
        return samples


def get_input_requests(args, tokenizer):
    if args.dataset_source is None:
        raise ValueError("Please specify '--dataset-source' and the corresponding '--dataset-path'")
    
    if args.dataset_source == "local":
        dataset = LocalDataset(
            dataset_path=args.dataset_path,
            dataset_type=args.dataset_type
        )
    elif args.dataset_source == "hf":
        dataset = HuggingFaceDataset(
            dataset_id=args.dataset_path,
            dataset_split=args.dataset_split,
            dataset_prompt_key=args.dataset_prompt_key,
            dataset_subset=None
        )
    else:
        raise ValueError("Valid options for `--dataset_name` are: instruct, conversation")
        
    
    input_requests = dataset.sample(
        tokenizer=tokenizer,
        num_requests=args.num_prompts,
        output_len=args.output_len
    )
    return input_requests


# ds = load_dataset("OpenAssistant/oasst2", split="train")
# print(len(ds))