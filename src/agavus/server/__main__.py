"""Start the local Agathe REST service with python -m agavus.server."""

import argparse
import json
import sys
from collections.abc import Callable, Sequence
from contextlib import suppress
from functools import partial
from pathlib import Path
from socketserver import ThreadingMixIn
from wsgiref.simple_server import WSGIServer, make_server

import torch

from agavus.answer.compose import Answer, compose
from agavus.classify.router import QueryRouter
from agavus.classify.router_store import ensure_router
from agavus.config.settings import load_settings
from agavus.corpus.storage import CorpusStorage
from agavus.decide import rule
from agavus.model.bundle import BUNDLE_FILE
from agavus.model.chat_search import load_extractor
from agavus.model.checkpoint import load_checkpoint
from agavus.model.law_search import SEARCH_FILE
from agavus.model.lora import load_base
from agavus.model.named_search import panel_search
from agavus.model.psychology import psychology_search
from agavus.model.report import THREADS
from agavus.model.sft_context import CONTEXT_CHARS
from agavus.model.tokenizer import TOKENIZER_FILE
from agavus.retrieve.encoder import IndexEncoder, load_encoder
from agavus.retrieve.research import FOLDER, Passage, encoder_table, nearest
from agavus.server.api import application
from agavus.server.gemma import CONTEXT, Gemma
from agavus.server.research import Tools, official_web, research

# A window above the GPU's 7,168 tokens (the MacBook) shows longer excerpts: up to 4,000
# characters each, 24,000 in all (about 7k tokens, ~23 s to read at 300 tokens/s on the MacBook).
# 24,000 characters (about 8k tokens) took ~30 s to read on the MacBook before each answer;
# the research step adds its own excerpts first (2026-12-05).
LONG_EXCERPT, LONG_BUDGET = 4_000, 14_000


class LocalServer(ThreadingMixIn, WSGIServer):
  """Serve browser assets while other connections are idle or generating replies."""

  daemon_threads = True


class ProductAnswerer:
  """Use the product router, decision rule and cited composer for local chat."""

  def __init__(self, router: QueryRouter, storage: CorpusStorage, encoder: IndexEncoder) -> None:
    self._router, self._storage, self._encoder = router, storage, encoder

  def answer(self, question: str) -> Answer:
    """Return the normal area-aware answer for one local chat question."""
    probabilities = self._router.probabilities([question])[0]
    return compose(question, probabilities, self._storage, self._encoder)

  def research(self, question: str) -> list[Passage]:
    """Search the local statute and scholarship collections with the shared CPU encoder."""
    if not (self._storage.root / FOLDER).is_dir():
      return []
    return nearest(encoder_table(self._storage.root, self._encoder), self._encoder, question)


def product_answerer(data_dir: Path) -> ProductAnswerer | None:
  """Build the normal cited route only when its router and corpus are available."""
  encoder, storage = load_encoder(data_dir), CorpusStorage(data_dir)
  registry = data_dir / "store" / "agathe.db"
  if encoder is None or not registry.is_file():
    return None
  router = ensure_router(registry, encoder)
  return ProductAnswerer(router, storage, encoder)


def in_scope(data_dir: Path) -> Callable[[str], bool] | None:
  """The area router's check: False only when the three-way rule rejects the question."""
  encoder, registry = load_encoder(data_dir), data_dir / "store" / "agathe.db"
  if encoder is None or not registry.is_file():
    return None
  router = ensure_router(registry, encoder)
  return lambda text: rule.decide(router.probabilities([text])[0]).action != "reject"


def _gemma(options: argparse.Namespace, data_dir: Path) -> Gemma:
  base = options.gemma_base or None
  check = in_scope(data_dir) if base else None
  # The benchmark's search (docs/evals.md): a panel names the articles, the store supplies them.
  # Without an OpenRouter key it shows the plain search's hits. No cache: questions stay off disk.
  search = panel_search(data_dir)
  if options.gemma_context > CONTEXT:  # room for whole articles: they are no longer cut at 1,200
    search.budget, search.full = LONG_BUDGET, LONG_EXCERPT
  web = official_web(load_settings().exa_api_key)
  tools = Tools(
    search.by_meaning, search.fetch, search.precedents, web, psychology_search(data_dir)
  )
  url, name = options.gemma_research, options.gemma_research_model
  researcher = partial(research, url, name, tools) if url else None
  search.panel = researcher is None  # the research step names articles locally
  return Gemma(
    options.gemma,
    options.gemma_model,
    search.hits,
    base,
    check,
    options.gemma_thinking,
    options.gemma_context,
    LONG_EXCERPT if options.gemma_context > CONTEXT else CONTEXT_CHARS,
    researcher,
  )


def serve(arguments: Sequence[str]) -> int:
  """Serve the static chat and CPU inference API on one loopback origin."""
  data_dir = load_settings().data_dir
  parser = argparse.ArgumentParser(prog="python -m agavus.server")
  parser.add_argument("--port", type=int, default=7861, help="porta local (padrão: 7861)")
  choice = parser.add_mutually_exclusive_group()
  choice.add_argument(
    "--run", type=Path, default=data_dir / "lab/runs/long-civil", help="diretório do checkpoint"
  )
  choice.add_argument("--pilot", type=Path, help="checkpoint pilot profile.json + weights.pt")
  parser.add_argument(
    "--tokenizer", type=Path, default=data_dir / TOKENIZER_FILE, help="tokenizer do checkpoint"
  )
  parser.add_argument(
    "--search", type=Path, default=data_dir / SEARCH_FILE, help="índice de busca dos artigos"
  )
  parser.add_argument(
    "--bundle", type=Path, default=data_dir / BUNDLE_FILE, help="pacote de textos do checkpoint"
  )
  parser.add_argument(
    "--gemma", metavar="URL", help="Agathe no GPU (vLLM, ex.: http://127.0.0.1:18864)"
  )
  parser.add_argument("--gemma-model", default="agathe", help="modelo servido (padrão: agathe)")
  parser.add_argument(
    "--gemma-thinking", action="store_true", help="Agathe pensa antes de responder (mais lenta)"
  )
  parser.add_argument(
    "--gemma-context", type=int, default=7168, help="janela do servidor em tokens (MacBook: 32768)"
  )
  parser.add_argument(
    "--gemma-base",
    default="",
    help="modelo base para perguntas fora de família e Maria da Penha (ex.: gemma-4-12b-it)",
  )
  parser.add_argument(
    "--gemma-research",
    metavar="URL",
    default="",
    help="Gemma 4 sozinho pesquisa antes (ferramentas)",
  )
  parser.add_argument(
    "--gemma-research-model", default="gemma-4-12b-it", help="modelo que pesquisa"
  )
  options = parser.parse_args(arguments)
  run: Path = options.pilot or options.run
  torch.set_num_threads(THREADS)
  try:
    if options.pilot:
      model, chat = load_base(run, options.tokenizer), True
    else:
      model = load_checkpoint(run, options.bundle, options.tokenizer, data_dir)
      # Chat-tuned runs (`python -m agavus.model sft`) answer in turn format.
      chat = json.loads((run / "run.json").read_bytes()).get("chat") is True
  except (OSError, ValueError) as error:
    parser.exit(1, f"{error}\n")
  # A chat run only quotes passages; it needs the index and the reranker, never generates.
  db: Path = options.search
  extractor = load_extractor(data_dir, db) if chat and db.is_file() else None
  answerer = product_answerer(data_dir) if chat else None
  gemma = _gemma(options, data_dir) if options.gemma else None
  try:
    app = application(
      model,
      run.resolve().name,
      chat=chat,
      extractor=extractor,
      answerer=gemma or answerer,
    )
  except ValueError as error:
    parser.exit(1, f"{error}\n")
  with make_server("127.0.0.1", options.port, app, server_class=LocalServer) as server:
    print(f"Agathe · http://127.0.0.1:{server.server_port}", flush=True)
    with suppress(KeyboardInterrupt):
      server.serve_forever()
  return 0


if __name__ == "__main__":
  sys.exit(serve(sys.argv[1:]))
