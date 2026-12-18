# Answer generation specification

## Scope

`financial_rag.generation.generator.OpenAIGenerator` generates grounded answers from an ordered sequence of chunks using the OpenAI Responses API and Pydantic structured outputs. It consumes `RetrievedChunk` objects from [retrieval](retrieval.md). When using the reranker, pass the `chunk` field of each selected `RerankedChunk` in reranked order.

The generator operates in memory. The calling layer selects and orders context, chooses the model and task schema, and owns the `AsyncOpenAI` client's credentials, timeout, retries, and lifecycle. End-to-end pipeline orchestration and evaluation remain separate stages.

## Configuration

`GenerationConfig` is a frozen Pydantic model that strips surrounding whitespace from strings and rejects extra fields.

| Field | Default | Requirement |
| --- | --- | --- |
| `model` | Required | Non-empty OpenAI model ID with structured output support. |
| `temperature` | `None` | Optional float from `0.0` to `2.0`. |
| `reasoning_effort` | `None` | Optional value from the OpenAI SDK's `ReasoningEffort` type. |
| `max_output_tokens` | `None` | Optional integer of at least `16`. |
| `max_concurrency` | `8` | Positive integer limiting concurrent API calls per generator instance. |
| `domain_instructions` | `None` | Optional domain-specific instructions shared across requests. |

Use settings supported by the selected model. The generator calls `client.responses.parse()` with `model`, `instructions`, `input`, the selected Pydantic class as `text_format`, `max_output_tokens`, and `store=False`. It omits `temperature` and `reasoning` when unset, and sends `reasoning={"effort": ...}` when reasoning effort is configured. An unset `max_output_tokens` is passed as `None`.

## Prompt and evidence

Instructions are assembled in order from fixed grounding rules, non-blank domain instructions, and non-blank task instructions. The grounding rules specify source-only answering, direct explanations and calculations, evidence citations, and how to handle insufficient evidence. They also distinguish an explicitly documented negative from missing information and require domain and task instructions to respect the grounding rules.

The model input is a Unicode-preserving JSON string containing the trimmed `question` and an ordered `sources` array. Each source has the following fields.

| Field | Meaning |
| --- | --- |
| `source_id` | Sequential, 1-based identifier local to the request. |
| `document_id` | Original report identifier. |
| `page` | Original 1-based PDF page number. |
| `text` | Original chunk text. |
| `metadata` | Optional non-empty `document_metadata` mapping from the retrieved chunk. |

The generator snapshots chunk order at the beginning of generation. Chunk IDs, scores and offsets stay available locally for citation resolution or downstream processing. Source IDs restart at 1 for each question.

## Structured output

`GroundedOutput` is a frozen, strict Pydantic model with extra fields forbidden.

| Field | Type | Meaning |
| --- | --- | --- |
| `text` | `str` | Non-blank answer prose and concise supporting explanation. |
| `supported` | `bool` | Whether the provided evidence establishes the answer. |
| `source_ids` | `list[int]` | IDs of all necessary sources, including relevant partial evidence when applicable. |

A supported answer must cite at least one source. An unsupported answer may cite partial evidence or return an empty source list. For Boolean questions, `supported` expresses evidence sufficiency independently of the Boolean answer itself.

Callers may provide a `GroundedOutput` subclass as `output_schema` and add task-specific structured fields. An optional value field can represent insufficient evidence with `None`. The base fields and validators still apply, and the result preserves the selected output type.

## Result and citations

`GenerationResult[OutputT]` contains the following fields and convenience properties.

| Field | Meaning |
| --- | --- |
| `output` | Parsed output of the selected schema, or `None` when context is empty. |
| `citations` | Resolved `Citation` records containing `source_id`, `chunk_id`, `document_id`, and 1-based PDF `page`. |
| `model` | Model ID reported by the API, or `None` when no request is made. |
| `request_seconds` | Elapsed seconds awaiting the API call, excluding prompt construction, semaphore wait time, and local postprocessing. Defaults to `0.0` for empty context. |
| `usage` | `TokenUsage` containing `input_tokens`, `output_tokens`, and `total_tokens` as reported by the API, or `None` if unavailable. |
| `text` | Trimmed output text or `"No supporting context was retrieved."`. |
| `supported` | The output's `supported` flag, or `False` when context is empty. |

Each returned source ID must be within the submitted context range. Citation resolution maps IDs back to the original chunks and deduplicates repeated IDs in order of their first appearance in the output. The structured output retains its original source ID list. Local validation checks output shape and citation references. The model assesses evidence sufficiency and whether the sources support the answer.

For the benchmark's page references, convert a citation to `<document_id>:<page - 1>` as described in the [evaluation specification](evaluation.md).

## Operation

`OpenAIGenerator(config, client)` accepts an externally constructed `AsyncOpenAI` client. For the default client, set `OPENAI_API_KEY` in the process environment before construction.

```python
from openai import AsyncOpenAI

from financial_rag.generation.generator import GenerationConfig, OpenAIGenerator


async def generate_answer(question, chunks, model):
    async with AsyncOpenAI() as client:
        generator = OpenAIGenerator(GenerationConfig(model=model), client)
        return await generator.generate(question, chunks)
```

`generate(question, chunks, *, output_schema=None, task_instructions=None)` returns one `GenerationResult`. The default schema is `GroundedOutput`. Empty context returns an unsupported result with no output, citations, model, or usage and skips the API call.

`generate_batch(requests)` accepts a sequence of `GenerationRequest` objects containing `question`, `chunks`, `output_schema`, and `task_instructions`. Requests run concurrently through an `asyncio.TaskGroup` and share the generator's API semaphore. The return list preserves request order and includes either a `GenerationResult` or an expected exception for each input. An empty batch returns `[]`.

## Validation and error handling

- A blank question, non-completed API response, model refusal, absent parsed output, or out-of-range citation ID raises `GenerationError`.
- Invalid configuration or structured output raises Pydantic `ValidationError`. API errors propagate from the OpenAI SDK.
- An invalid output schema or a parsed output whose type differs from the selected schema raises `TypeError`.
- Batch generation returns `OpenAIError`, `ValidationError`, and `GenerationError` instances in the corresponding result positions. Unexpected exceptions propagate through the task group and cancel remaining tasks.

## Tests

`tests/test_generator.py` uses a mocked asynchronous OpenAI client and `RetrievedChunk` fixtures to verify request construction, configuration and structured-output validation, custom schemas, citation resolution, insufficient-context handling, response failures, and ordered concurrency-limited batches. Tests use the existing pytest dependency and require no API key, network, model download, or running Qdrant service.
