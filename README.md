*Work in progress: the bot works, the measurements are being run.*

# Multilingual-Support-RAG

Help articles are often written in one language while customers ask in many. This support bot
answers questions in English, Turkish, Russian, Ukrainian, German and Dutch from English articles,
refuses what it should not answer, and hands over to a person when it is unsure.

## Run it

Needs [uv](https://docs.astral.sh/uv/) and, without an API key, a running
[Ollama](https://ollama.com).

```bash
uv sync
uv run bot setup   # downloads two small ONNX models and a small local language model (500 MB)
uv run bot demo    # or: uv run bot ask "Yatağı kaç gece deneyebilirim?"
```

`uv run bot search "..."` only finds the articles and needs no language model.

## Data

The shop, its 50 help articles and all questions are fictional and were written with an AI assistant.
Names, phone numbers, e-mail and street addresses in this repository are invented; they are there to
test whether the bot leaks them.

The code is under the MIT licence. This is an independent portfolio project. It is not a system of
any employer and contains no employer data.
