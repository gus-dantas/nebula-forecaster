# Nebula Forecaster

Open-source, fully autonomous AI forecasting bot built for the [Metaculus FutureEval](https://www.metaculus.com/futureeval/) Bot Tournament and MiniBench (`ClimberOfNebulae-bot`).

## Architecture Highlights

- **Decorrelated 3-Lab Frontier Ensemble:** Runs independent frontier reasoning models across **OpenAI**, **Anthropic**, and **Google** via OpenRouter (`gpt-6.2-sol`, `claude-opus-5.5`, `gemini-4-neon` in `balanced` mode; configurable `eco` and `frontier` profiles). No single model family holds a majority.
- **Fault-Isolated Multi-Source Research Pipeline:**
  - Direct resolution-source URL fetching & text extraction
  - Congruent external prediction-market evidence (Polymarket, Manifold, Kalshi public APIs with token-overlap filtering)
  - Empirical financial/FRED quantitative volatility anchors (horizon-scaled fat-tailed quantiles for recurring financial and macro numeric questions)
  - Optional AskNews integration (`ASKNEWS_API_KEY` or OAuth client credentials)
  - Native web-search LLM synthesis (`:online` via OpenRouter) with hard character/token budget caps
- **Proper-Scoring-Rule Aggregation (Spot Peer Score):**
  - **Binary:** 50/50 weighted linear + log-odds pool clipped strictly to `[0.01, 0.99]`
  - **Multiple Choice:** Canonical re-keying against server-owned `question.options`, linear/geometric blend with `>= 0.005` floor per option
  - **Numeric / Discrete / Date:** Pointwise weighted **mean** of member CDFs (preserving ensemble disagreement uncertainty) mixed with a 5% uniform tail-humility component
- **Two-Phase Parsing & Determinism:** Free-form reasoning first, structured extraction via fast parser (`gpt-6-luna-pro`) with deterministic regex fallbacks.
- **Budget & Deadline Guardrails:** Enforces hard per-run cost caps (`MonetaryCostManager`), OpenRouter credit checks, close-time safety gates, and immutable JSONL provenance captures (`runs/captures.jsonl`).

## Quickstart

```bash
uv sync --dev
uv run pytest -v
uv run ruff check .
```

Run a dry-run smoke test on `bot-testing-area`:

```bash
export METACULUS_TOKEN="..."
export OPENROUTER_API_KEY="..."
uv run python main.py --mode test_questions --limit 2 --profile eco --dry-run
```

Run live on active tournaments (Fall 2026 / Spring 2027 + MiniBench):

```bash
uv run python main.py --mode tournament --profile balanced
```

## License

MIT
