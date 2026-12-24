*Work in progress: search works, the bot and the measurements are being built.*

# multilingual-support-bot

Help articles are often written in one language while customers ask in many. This support bot will
answer questions in English, Turkish, Russian, Ukrainian, German and Dutch from English articles,
refuse what it should not answer, and hand over to a person when it is unsure.

## What works now

Finding the right English article for a question in any of the six languages:

```bash
uv sync
uv run bot search "Keten çarşafları kaç derecede yıkamalıyım?"
```

The first run downloads two small ONNX models (about 240 MB). No API key, no PyTorch.

## Data

The shop, its 50 help articles and all questions are fictional and were written with an AI assistant.
Names, phone numbers, e-mail and street addresses in `evals/` are invented; they are there to test
whether the bot leaks them.

The code is under the MIT licence. This is an independent portfolio project. It is not a system of
any employer and contains no employer data.
