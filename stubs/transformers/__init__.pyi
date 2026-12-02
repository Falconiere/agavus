"""Narrow typed surface used by the optional local experiment and CPU tests."""

from dataclasses import dataclass
from pathlib import Path

from tokenizers import Tokenizer
from torch import Tensor, nn

class PretrainedConfig:
  hidden_size: int

class PreTrainedModel(nn.Module):
  config: PretrainedConfig
  def save_pretrained(self, save_directory: str, *, safe_serialization: bool = True) -> None: ...

class AutoModel:
  @classmethod
  def from_pretrained(
    cls,
    pretrained_model_name_or_path: str,
    *,
    local_files_only: bool = False,
    trust_remote_code: bool = False,
    revision: str | None = None,
    dtype: object = None,
    cache_dir: Path | None = None,
  ) -> PreTrainedModel: ...

class AutoModelForCausalLM:
  @classmethod
  def from_pretrained(
    cls, pretrained_model_name_or_path: str, *, dtype: object = None, device_map: str | None = None
  ) -> PreTrainedModel: ...

class BertConfig(PretrainedConfig):
  def __init__(
    self,
    vocab_size: int = 30522,
    hidden_size: int = 768,
    num_hidden_layers: int = 12,
    num_attention_heads: int = 12,
    intermediate_size: int = 3072,
    hidden_dropout_prob: float = 0.1,
    attention_probs_dropout_prob: float = 0.1,
    max_position_embeddings: int = 512,
    pad_token_id: int = 0,
  ) -> None: ...

class BertModel(PreTrainedModel):
  def __init__(self, config: BertConfig) -> None: ...

# Agathe fine-tuning on the rented GPU (src/agavus/gpu/sft.py).
class BatchEncoding(dict[str, Tensor]):
  def to(self, device: str) -> BatchEncoding: ...

class PreTrainedTokenizerBase:
  backend_tokenizer: Tokenizer
  def save_pretrained(self, save_directory: str) -> tuple[str, ...]: ...
  # Baseline answers on the rented GPU (src/agavus/gpu/answer.py).
  def apply_chat_template(
    self,
    conversation: list[dict[str, str]],
    *,
    tokenize: bool = True,
    add_generation_prompt: bool = False,
  ) -> str: ...
  def decode(self, token_ids: Tensor, *, skip_special_tokens: bool = False) -> str: ...
  def __call__(
    self,
    text: list[str],
    *,
    padding: bool = False,
    truncation: bool = False,
    max_length: int | None = None,
    return_tensors: str | None = None,
  ) -> BatchEncoding: ...

class AutoTokenizer:
  @classmethod
  def from_pretrained(
    cls,
    pretrained_model_name_or_path: str,
    *,
    revision: str | None = None,
    padding_side: str | None = None,
    cache_dir: Path | None = None,
  ) -> PreTrainedTokenizerBase: ...

class BitsAndBytesConfig:
  def __init__(
    self,
    *,
    load_in_4bit: bool = False,
    bnb_4bit_quant_type: str = "fp4",
    bnb_4bit_compute_dtype: object = None,
    bnb_4bit_use_double_quant: bool = False,
  ) -> None: ...

@dataclass
class TrainingArguments:
  output_dir: str | None = None
  num_train_epochs: float = 3.0
  max_steps: int = -1
  learning_rate: float = 5e-5
  lr_scheduler_type: str = "linear"
  warmup_steps: float = 0
  per_device_train_batch_size: int = 8
  per_device_eval_batch_size: int = 8
  gradient_accumulation_steps: int = 1
  activation_checkpointing: bool = False
  eval_on_start: bool = False
  load_best_model_at_end: bool = False
  metric_for_best_model: str | None = None
  greater_is_better: bool | None = None
  bf16: bool = False
  logging_steps: float = 500
  eval_strategy: str = "no"
  eval_steps: float | None = None
  save_steps: float = 500
  save_total_limit: int | None = None
  optim: str = "adamw_torch"
  report_to: str | list[str] | None = None
  remove_unused_columns: bool = True
  seed: int = 42

class TrainerState:
  global_step: int
  max_steps: int
  epoch: float | None

class TrainerControl: ...

class TrainerCallback:
  def on_train_begin(
    self, args: TrainingArguments, state: TrainerState, control: TrainerControl, **kwargs: object
  ) -> None: ...
  def on_log(
    self, args: TrainingArguments, state: TrainerState, control: TrainerControl, **kwargs: object
  ) -> None: ...
