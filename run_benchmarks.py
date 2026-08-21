#!/usr/bin/env python3
"""
LLM Benchmarking Script supporting OpenAI API and vLLM offline API.
"""

import argparse
import copy
import json
import logging
import statistics
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

# ============================================================================
# Data Models
# ============================================================================


@dataclass(frozen=True)
class TestItem:
    """Represents a single benchmark test item."""

    id: int
    prompt: str
    solution: list[str]
    choices: set[str]
    type: str
    level: str

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "TestItem":
        return cls(**data)


@dataclass(frozen=True)
class ModelConfig:
    """Model configuration loaded from JSONL."""

    uid: str
    model: str
    temperature: float | None = None
    presence_penalty: float | None = None
    repetition_penalty: float | None = None
    top_p: float | None = None
    top_k: int | None = None
    enable_thinking: bool | None = None
    vllm_args: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ModelConfig":
        return cls(**data)


@dataclass(frozen=True)
class Response:
    """LLM response with reasoning and content."""

    reasoning: str | None
    tokens_generated: int
    parsed_json: dict[str, Any] | None = None


@dataclass
class BenchmarkResult:
    """Result of benchmarking a single test item."""

    test_id: int
    model_uid: str
    response: Response
    latency_ms: float = 0.0


# ============================================================================
# Backend Protocol and Implementations
# ============================================================================


@runtime_checkable
class Backend(Protocol):
    """Protocol for LLM backends."""

    def do_request(
        self, prompt: str, json_schema: dict[str, Any], n: int
    ) -> list[tuple[dict[str, Any], str | None, int]]:
        """
        Execute inference request.

        Args:
            prompt: Input prompt text
            json_schema: Optional JSON schema for structured output
            n: Number of completions to generate

        Returns:
            List of tuples: (parsed_json, reasoning_content, tokens_generated)
        """
        ...


class OpenAIBackend:
    """OpenAI API backend implementation."""

    def __init__(
        self,
        model_config: ModelConfig,
        endpoint: str = "http://localhost:8000/v1",
        api_key: str | None = None,
    ) -> None:
        self.model_config = model_config
        self.endpoint = endpoint.rstrip("/")
        self.api_key = api_key or ""

        # Initialize OpenAI client
        try:
            from openai import OpenAI

            self.client = OpenAI(
                base_url=self.endpoint, api_key=self.api_key or "not-needed"
            )
        except ImportError:
            logging.warning(
                "openai package not installed; backend will fail on requests"
            )
            self.client = None  # type: ignore

    def do_request(
        self,
        prompt: str,
        json_schema: dict[str, Any],
        n: int = 1,
    ) -> list[tuple[dict[str, Any], str | None, int]]:
        if self.client is None:
            raise RuntimeError("OpenAI client not initialized")

        kwargs: dict[str, Any] = {
            "model": self.model_config.model,
            "messages": [{"role": "user", "content": prompt}],
            "response_format": {
                "type": "json_schema",
                "json_schema": json_schema,
            },
            "extra_body": {},
            "n": n,
        }

        if self.model_config.enable_thinking is not None:
            kwargs["extra_body"]["chat_template_kwargs"] = {
                "enable_thinking": self.model_config.enable_thinking
            }

        if self.model_config.temperature is not None:
            kwargs["temperature"] = self.model_config.temperature
        if self.model_config.top_p is not None:
            kwargs["top_p"] = self.model_config.top_p
        if self.model_config.top_k is not None:
            kwargs["extra_body"]["top_k"] = self.model_config.top_k
        if self.model_config.presence_penalty is not None:
            kwargs["presence_penalty"] = self.model_config.presence_penalty
        if self.model_config.repetition_penalty is not None:
            kwargs["repetition_penalty"] = self.model_config.repetition_penalty

        response = self.client.chat.completions.create(**kwargs)

        results = []
        response_usage = getattr(response, "usage", None)
        for choice in response.choices:
            content = choice.message.content or ""
            logging.debug(f"OpenAI Backend - Raw content: {repr(content)[:200]}")
            logging.debug(f"OpenAI Backend - Finish reason: {choice.finish_reason}")
            logging.debug(
                f"OpenAI Backend - Message dict: {choice.message.__dict__ if hasattr(choice.message, '__dict__') else 'no __dict__'}"
            )
            reasoning = getattr(choice.message, "reasoning_content", "") or ""
            tokens = response_usage.completion_tokens if response_usage else 0

            try:
                parsed_json = json.loads(content)
                # Validate that parsed JSON is a dictionary, not a primitive type
                if not isinstance(parsed_json, dict):
                    logging.warning(
                        f"Expected JSON object but got {type(parsed_json).__name__}: {content[:100]}..."
                    )
                    parsed_json = None
                else:
                    logging.debug(
                        f"Successfully parsed JSON: {type(parsed_json).__name__}"
                    )
            except json.JSONDecodeError as e:
                logging.warning(
                    f"Failed to parse JSON from response: {e}. Content: {content[:200]}..."
                )
                parsed_json = None

            results.append((parsed_json, reasoning, tokens))

        return results


class VLLMBackend:
    """vLLM offline API backend implementation."""

    def __init__(
        self,
        model_config: ModelConfig,
        max_context_len: int | None = None,
    ) -> None:
        self.model_config = model_config

        # Set max model length context limit
        vllm_init_args = model_config.vllm_args.copy()
        if max_context_len is not None:
            vllm_init_args["max_model_len"] = max_context_len

        try:
            from vllm import LLM

            logger = logging.getLogger("vllm")
            logger.setLevel(logging.INFO)

            self.llm = LLM(model=model_config.model, **vllm_init_args)
            params = self.llm.get_default_sampling_params()
            # Set a reasonable max_tokens for generation (default is too low in vLLM)
            # if params.max_tokens is None or params.max_tokens < 256:
            #     raise ValueError(f"max_tokens: {params.max_tokens}")  # Reasonable default for thinking + JSON
            params.max_tokens = None
            if model_config.temperature is not None:
                params.temperature = model_config.temperature
            if model_config.presence_penalty is not None:
                params.presence_penalty = model_config.presence_penalty
            if model_config.repetition_penalty is not None:
                params.repetition_penalty = model_config.repetition_penalty
            if model_config.top_p is not None:
                params.top_p = model_config.top_p
            if model_config.top_k is not None:
                params.top_k = model_config.top_k
            self.reasoning_parser = vllm_init_args.get("reasoning_parser", None)
            self.params = params
        except ImportError:
            logging.warning("vllm package not installed; backend will fail on requests")
            self.llm = None  # type: ignore

    def do_request(
        self,
        prompt: str,
        json_schema: dict[str, Any],
        n: int = 1,
    ) -> list[tuple[dict[str, Any], str | None, int]]:
        if self.llm is None:
            raise RuntimeError("vLLM not initialized")

        from vllm.entrypoints.chat_utils import ChatCompletionMessageParam
        from vllm.reasoning import ReasoningParserManager
        from vllm.sampling_params import StructuredOutputsParams

        # Copy params to avoid modifying the shared instance
        params = copy.deepcopy(self.params)
        params.structured_outputs = StructuredOutputsParams(json=json_schema["schema"])
        params.n = n
        messages: list[ChatCompletionMessageParam] = [
            {"role": "user", "content": prompt}
        ]
        chat_template_kwargs = {}
        if self.model_config.enable_thinking is not None:
            chat_template_kwargs["enable_thinking"] = self.model_config.enable_thinking
        outputs = self.llm.chat(
            messages, params, chat_template_kwargs=chat_template_kwargs
        )

        results = []
        for output in outputs:
            for generation in output.outputs:
                tokens = len(generation.token_ids)
                logging.debug(
                    f"VLLM Backend - Finish reason: {generation.finish_reason}"
                )
                logging.debug(
                    f"VLLM Backend - Max tokens: {getattr(params, 'max_tokens', 'not set')}"
                )
                logging.debug(f"VLLM Backend - Tokens generated: {tokens}")
                logging.debug(
                    f"VLLM Backend - Full generation text: {repr(generation.text)[:500]}"
                )

                # Extract reasoning/thinking content based on reasoning_parser setting
                if self.reasoning_parser is not None:
                    from vllm.entrypoints.openai.chat_completion.protocol import (
                        ChatCompletionRequest,
                    )

                    # Get the tokenizer from the engine
                    tokenizer = self.llm.llm_engine.get_tokenizer()

                    # Instantiate the parser by name (same name you passed to LLM)
                    parser_cls = ReasoningParserManager.get_reasoning_parser(
                        self.reasoning_parser
                    )
                    parser = parser_cls(tokenizer)
                    request = ChatCompletionRequest(
                        messages=messages, seed=0
                    )  # This is a dummy object. No reasoning parser uses it
                    reasoning, content = parser.extract_reasoning(
                        generation.text, request
                    )
                    logging.debug(
                        f"VLLM Backend - After reasoning parser - reasoning: {repr(reasoning)[:100]}, content: {repr(content)[:200]}"
                    )
                    if content is None:
                        logging.warning(f"content is none, tokens: {tokens}")
                        # content = ""
                else:
                    reasoning = None
                    content = generation.text
                    logging.debug(
                        "VLLM Backend - No reasoning parser, using raw generation text as content"
                    )
                logging.debug(
                    f"VLLM Backend - Raw content (before reasoning parser): {repr(content)[:200]}"
                )

                if content is not None:
                    try:
                        parsed_json = json.loads(content)
                        # Validate that parsed JSON is a dictionary, not a primitive type
                        if not isinstance(parsed_json, dict):
                            logging.warning(
                                f"Expected JSON object but got {type(parsed_json).__name__}: {content[:100]}..."
                            )
                            parsed_json = None
                        else:
                            logging.debug(
                                f"Successfully parsed JSON: {type(parsed_json).__name__}"
                            )
                    except json.JSONDecodeError as e:
                        if not content.startswith("{"):
                            raise ValueError(
                                f"Did not receive JSON output: {content[:200]}"
                            )
                        else:
                            logging.warning(
                                f"Failed to parse JSON from response: {e}. Content: {content}"
                            )
                            parsed_json = {}
                else:  # content is None
                    parsed_json = None

                results.append((parsed_json, reasoning, tokens))

        return results

    def __del__(self):
        from vllm.distributed import cleanup_dist_env_and_memory

        try:
            self.llm.llm_engine.engine_core.shutdown()
        except Exception:
            pass
        del self.llm
        cleanup_dist_env_and_memory()


def create_backend(
    config: ModelConfig,
    max_context_len: int | None = None,
    use_vllm: bool = False,
    endpoint: str = "http://localhost:8000/v1",
) -> Backend:
    """Factory function to create appropriate backend."""
    if use_vllm:
        return VLLMBackend(
            model_config=config,
            max_context_len=max_context_len,
        )
    else:
        # For OpenAI, max_context_length is used as max_tokens for generation
        return OpenAIBackend(
            model_config=config,
            endpoint=endpoint,
        )


# ============================================================================
# Benchmark Functions
# ============================================================================


def load_tests(test_path: Path) -> list[TestItem]:
    """Load test items from JSON file."""
    with open(test_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    return [TestItem.from_dict(item) for item in data]


def prepare_tests(
    tests: list[TestItem], instruction: str = "", base_path: Path | None = None
) -> list[TestItem]:
    """Read .md files and append instructions so TestItem.prompt holds the final prompt."""
    prepared = []
    for test in tests:
        prompt_text = test.prompt
        if prompt_text.endswith(".md"):
            if base_path:
                prompt_path = base_path / prompt_text
            else:
                prompt_path = Path(prompt_text)
            if prompt_path.exists():
                prompt_text = prompt_path.read_text(encoding="utf-8")
            else:
                logging.warning(f"Could not find .md file: {prompt_path}")
        if instruction:
            prompt_text = prompt_text + instruction
        prepared.append(
            TestItem(
                id=test.id,
                prompt=prompt_text,
                solution=test.solution,
                choices=test.choices,
                type=test.type,
                level=test.level,
            )
        )
    return prepared


def load_models(models_path: Path) -> list[ModelConfig]:
    """Load model configurations from JSONL file."""
    configs = []
    with open(models_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                data = json.loads(line)
                configs.append(ModelConfig.from_dict(data))
    return configs


def benchmark_model(
    backend: Backend,
    tests: list[TestItem],
    model_uid: str,
    n: int = 1,
    log_file: str | None = None,
) -> list[BenchmarkResult]:
    """
    Run benchmark for a model across all tests.

    Args:
        backend: LLM backend instance
        tests: List of test items
        model_uid: Unique identifier for the model
        n: Number of runs per test

    Returns:
        List of BenchmarkResult objects
    """
    logf = sys.stdout
    if log_file:
        try:
            logf = open(log_file, "a")
        except OSError:
            logging.error(f"Failed to open log file {log_file}")

    results = []

    for test in tests:
        num_answers = len(test.solution)
        json_object = {
            "title": "Antworten",
            "type": "object",
            "properties": {},
            "additionalProperties": False,
            "required": [],
        }
        for i in range(1, num_answers + 1):
            json_object["required"].append(f"Antwort {i}")
            json_object["properties"][f"Antwort {i}"] = {
                "description": f"Die Antwort nummer {i}",
                "enum": sorted(test.choices),
            }
        json_schema = {
            "name": "antwort_schema",
            "strict": True,
            "schema": json_object,
        }

        if n > 0:
            start_time = time.perf_counter()
            responses = backend.do_request(test.prompt, json_schema, n)
            latency_ms = (time.perf_counter() - start_time) * 1000

            for parsed_json, reasoning, tokens in responses:
                response = Response(
                    reasoning=reasoning,
                    tokens_generated=tokens,
                    parsed_json=parsed_json,
                )

                result = BenchmarkResult(
                    test_id=test.id,
                    model_uid=model_uid,
                    response=response,
                    latency_ms=latency_ms,
                )
                results.append(result)

                # log response to file/stdout
                record = {
                    "test_id": result.test_id,
                    "model_uid": result.model_uid,
                    "reasoning": result.response.reasoning,
                    "tokens_generated": result.response.tokens_generated,
                    "latency_ms": result.latency_ms,
                    "parsed_json": result.response.parsed_json,
                }
                log_line = json.dumps(record)
                logf.write(log_line + "\n")

    if log_file:
        logf.close()
    return results


def evaluate_results(
    tests: list[TestItem],
    results: list[BenchmarkResult],
) -> dict[str, list[float]]:
    """
    Evaluate benchmark results against ground truth.

    Args:
        tests: Original test items with solutions
        results: Benchmark results to evaluate

    Returns:
        Dictionary mapping test_id to list of mean scores per subtest
    """
    test_map = {t.id: t for t in tests}
    evaluation: dict[str, list[float]] = {}
    """
    # Group results by test_id
    grouped: dict[int, list[BenchmarkResult]] = {}
    for result in results:
        grouped.setdefault(result.test_id, []).append(result)
    """
    # Group results by model_uid
    grouped_by_model: dict[str, list[BenchmarkResult]] = {}
    for result in results:
        grouped_by_model.setdefault(result.model_uid, []).append(result)

    for model_uid, test_results in grouped_by_model.items():
        # Group results by test_id
        grouped: dict[int, list[BenchmarkResult]] = {}
        for result in test_results:
            grouped.setdefault(result.test_id, []).append(result)

        scores = [-1.0] * len(tests)
        invalid_json = [0] * len(tests)
        total_valid = 0
        total_invalid = 0
        for test_id, grouped_results in grouped.items():
            test = test_map[test_id]
            if not test:
                continue

            tscores = []
            num_invalid = 0
            for result in grouped_results:
                # Extract answers from the parsed JSON (keys like "Antwort 1", "Antwort 2", ...)
                answer = []
                if (
                    isinstance(result.response.parsed_json, dict)
                    and result.response.parsed_json
                ):
                    num_answers = len(test.solution)
                    answer = [
                        result.response.parsed_json[f"Antwort {i}"]
                        for i in range(1, num_answers + 1)
                    ]
                    # Element-wise comparison against ground truth
                    correct = sum(1 for a, s in zip(answer, test.solution) if a == s)
                    tscores.append(correct)
                    total_valid += 1
                else:
                    # No fallback available without content field
                    num_invalid += 1
                    total_invalid += 1

            if num_invalid > 0:
                logging.warning(
                    f"Number of invalid json responses for {model_uid}:{test_id}: {num_invalid}"
                )
            scores[test_id] = statistics.mean(tscores)
            invalid_json[test_id] = num_invalid

        # print(model_uid, scores)
        evaluation[model_uid] = scores
        if total_invalid > 0:
            print(
                f"Invalid json responses for {model_uid}: {total_invalid} / {total_valid + total_invalid} = {total_invalid / (total_invalid + total_valid):.5f}"
            )
    return evaluation


def load_results_from_log(log_path: Path) -> list[BenchmarkResult]:
    """Load benchmark results from log file."""
    results = []
    with open(log_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                data = json.loads(line)
                response = Response(
                    reasoning=data.get("reasoning", None),
                    tokens_generated=data["tokens_generated"],
                    parsed_json=data.get("parsed_json"),
                )
                results.append(
                    BenchmarkResult(
                        test_id=data["test_id"],
                        model_uid=data["model_uid"],
                        response=response,
                        latency_ms=data.get("latency_ms", 0.0),
                    )
                )
            except (json.JSONDecodeError, KeyError) as e:
                logging.warning(f"Failed to parse log line: {e}")
    return results


def log_results(results: list[BenchmarkResult], log_file: Path | None) -> None:
    """Log benchmark results to file or stdout."""
    if log_file:
        with open(log_file, "a", encoding="utf-8") as f:
            for result in results:
                record = {
                    "test_id": result.test_id,
                    "model_uid": result.model_uid,
                    "reasoning": result.response.reasoning,
                    "tokens_generated": result.response.tokens_generated,
                    "latency_ms": result.latency_ms,
                    "parsed_json": result.response.parsed_json,
                }
                log_line = json.dumps(record)
                f.write(log_line + "\n")
    else:
        for result in results:
            record = {
                "test_id": result.test_id,
                "model_uid": result.model_uid,
                "reasoning": result.response.reasoning,
                "tokens_generated": result.response.tokens_generated,
                "latency_ms": result.latency_ms,
                "parsed_json": result.response.parsed_json,
            }
            log_line = json.dumps(record)
            print(log_line)


def print_overview(
    evaluation: dict[str, list[float]], tests: list[TestItem], jsonl_output: bool
) -> None:
    test_map = {t.id: t for t in tests}
    """Print benchmark overview to stdout."""
    if not jsonl_output:
        print("\n" + "=" * 80)
        print("BENCHMARK OVERVIEW")
    # print("=" * 80)

    if not evaluation:
        print("No evaluation results available.")
        return

    # print("\nScores:")
    # print("-" * 80)

    totals = {}
    for model_uid in evaluation:
        if not jsonl_output:
            print(f"\n\nModel {model_uid}\n")
        totals[model_uid] = {}
        scores = evaluation[model_uid]
        level_scores = {}
        max_level_scores = {}
        for test_id, score in enumerate(scores):
            if score < 0.0:
                continue
            max_score = len(test_map[test_id].solution)
            # print(max_score)
            # percent = score / max_score
            if not jsonl_output:
                print(f"Test {test_id}: {score / max_score:.2%}")
            level_scores.setdefault(tests[test_id].level, []).append(score)
            max_level_scores.setdefault(tests[test_id].level, []).append(max_score)
        if not jsonl_output:
            print()
        for level in level_scores:
            level_score = sum(level_scores[level]) / sum(max_level_scores[level])
            if not jsonl_output:
                print(f"Level {level}: {level_score:.2%}")
            totals[model_uid][level] = level_score
    if jsonl_output:
        print(json.dumps(totals))


# ============================================================================
# CLI and Main
# ============================================================================


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Benchmark LLMs via OpenAI API or vLLM offline API",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    parser.add_argument(
        "models",
        type=Path,
        help="Path to JSONL file containing model configurations",
    )
    parser.add_argument(
        "test",
        type=Path,
        help="Path to JSON file containing test items",
    )
    parser.add_argument(
        "--log-file",
        type=Path,
        default=None,
        help="Path to log file (default: stdout)",
    )
    parser.add_argument(
        "-n",
        "--runs",
        type=int,
        default=1,
        help="Number of runs per model per test",
    )
    parser.add_argument(
        "--vllm",
        action="store_true",
        help="Use vLLM offline API instead of OpenAI",
    )
    parser.add_argument(
        "--max-context-len",
        type=int,
        default=1 << 16,
        help="Maximum context length (total token budget; vLLM only)",
    )
    parser.add_argument(
        "--endpoint",
        type=str,
        default="http://localhost:8000/v1",
        help="OpenAI-compatible API endpoint",
    )
    parser.add_argument(
        "--read-log",
        type=Path,
        default=None,
        help="Read results from log file instead of running benchmarks",
    )
    parser.add_argument(
        "--instruction",
        type=Path,
        default=None,
        help="Path to file with instruction text to append to every prompt",
    )

    parser.add_argument(
        "--jsonl-output",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Set JSONL output for displaying results in combination with --read-log",
    )

    return parser.parse_args()


def main() -> int:
    args = parse_args()

    # Configure logging
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(levelname)s - %(message)s",
    )

    # Load tests
    try:
        tests = load_tests(args.test)
        logging.info(f"Loaded {len(tests)} test items")
    except Exception as e:
        logging.error(f"Failed to load tests: {e}")
        return 1

    # If reading from log file
    if args.read_log:
        logging.info(f"Reading results from log file: {args.read_log}")
        results = load_results_from_log(args.read_log)
        evaluation = evaluate_results(tests, results)
        print_overview(evaluation, tests, args.jsonl_output)
        return 0

    # Load models
    try:
        models = load_models(args.models)
        logging.info(f"Loaded {len(models)} model configurations")
    except Exception as e:
        logging.error(f"Failed to load models: {e}")
        return 1

    # Load instruction text and prepare prompts
    instruction = (
        args.instruction.read_text(encoding="utf-8") if args.instruction else ""
    )
    tests = prepare_tests(tests, instruction, base_path=args.test.parent)

    all_results: list[BenchmarkResult] = []
    model_uids: list[str] = []

    # Run benchmark for each model
    for config in models:
        logging.info(f"Benchmarking model: {config.uid}")
        model_uids.append(config.uid)

        try:
            backend = create_backend(
                config=config,
                max_context_len=args.max_context_len,
                use_vllm=args.vllm,
                endpoint=args.endpoint,
            )
            logging.info("Backend created.")
            results = benchmark_model(
                backend=backend,
                tests=tests,
                model_uid=config.uid,
                n=args.runs,
                log_file=args.log_file,
            )
            del backend
            # Log results
            # log_results(results, args.log_file)
            all_results.extend(results)

            logging.info(f"Completed {len(results)} benchmark runs for {config.uid}")

        except Exception as e:
            logging.error(f"Failed to benchmark {config.uid}: {e}")
            continue

    # Evaluate and print overview
    if all_results:
        evaluation = evaluate_results(tests, all_results)
        print_overview(evaluation, tests, args.jsonl_output)
    else:
        logging.warning("No benchmark results to evaluate")

    return 0


if __name__ == "__main__":
    sys.exit(main())
