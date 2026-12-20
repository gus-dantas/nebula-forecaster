# Nebula Forecaster

Open-source, fully autonomous AI forecasting bot built for the [Metaculus FutureEval](https://www.metaculus.com/futureeval/) Bot Tournament and MiniBench (`ClimberOfNebulae-bot`).

## Architecture Highlights

- **Decorrelated 5-member, 4-lab ensemble (default `standard` profile):** `gpt-6.2-sol` at high reasoning effort (weight 1.3), `gpt-6.1-terra`, `claude-sonnet-5.5`, `gemini-4-hydrogen` and `x-ai/grok-4.3`, all via OpenRouter. Measured cost about US$0.16 per question. Other profiles: `eco` (3 members, about US$0.09), `balanced`, `frontier` and `micro` (3 cheap members, one search route, about US$0.02; measured on few questions). `tournaments.toml` says which tournaments the bot plays and may give one tournament its own profile and a cap on the number of questions.
- **Coverage first:** one surviving member is enough to post (`required_successful_predictions=0`). If every member fails, cheap fallback forecasters (`claude-haiku-5.5`, then `deepseek-v4-pro`) answer instead of skipping. A research failure never blocks the forecast.
- **Fault-isolated, two-route research:**
  - Route 1: native web-search synthesis (`:online` via OpenRouter)
  - Route 2: an independent search model (`perplexity/sonar`) run in parallel
  - Raw, capped evidence passed straight to the forecasters: AskNews articles (optional, never blocking), free Google News RSS headlines with dates, and the resolution source page
  - Prediction markets (Polymarket, Manifold, Kalshi) and FRED/Yahoo quantitative anchors
  - Every source has its own timeout; prompts treat all web text as untrusted data
- **Timing guards in every prompt:** the question had not resolved when it opened; assume the event has not happened unless a dated primary source after the open date says so; "before"/"by" questions are forward-looking.
- **Proper-scoring-rule aggregation (spot peer score):**
  - **Binary:** with 4+ members, drop the single highest and lowest, then a 50/50 weighted linear + log-odds pool, clipped to `[0.02, 0.98]`. No extremizing.
  - **Multiple choice:** canonical re-keying against `question.options`, linear/geometric blend with a `>= 0.005` floor per option
  - **Numeric / discrete / date:** pointwise weighted mean of member CDFs plus a 1.5% uniform tail-humility component
- **Robust parsing:** structured extraction (`gpt-6-luna-pro`), then tolerant regex fallbacks (markdown, `P10 = ...`, `10th percentile`, currency, scientific notation, unicode minus), then a cheap reformat re-ask before a member is dropped.
- **Calibration log:** `runs/captures.jsonl` stores every member forecast, the aggregate, errors, research size and per-question cost, for later recalibration once questions resolve.
- **Money and run guardrails:** per-run cost cap (`MonetaryCostManager`), a spendable-balance floor (`--min-balance-usd`, default 15.50) checked at start, between tournaments and before every question, close-time gates, a run lock so overlapping schedules never double-forecast, and a time split between a local and a cloud runner (below).

## Quickstart

```bash
uv sync --dev
uv run pytest -v
uv run ruff check .
```

Dry run (nothing is posted):

```bash
export METACULUS_TOKEN="..."
export OPENROUTER_API_KEY="..."
uv run python main.py --mode test_questions --limit 2 --dry-run
uv run python main.py --dry-run --only-posts 12345 67890
```

Run live on active tournaments (seasonal FutureEval + MiniBench + Market Pulse; a new season or Market Pulse quarter is found by itself from the Metaculus tournament list: bots-only leaderboard, or a Market Pulse that includes bots):

```bash
uv run python main.py --mode tournament --profile standard --min-balance-usd 15.5
```

## Two runners: a local machine and the cloud workflow

Question windows are three hours long, so one machine that goes offline misses questions.
The bot can run in two places at once, on the same Metaculus account and OpenRouter key,
without ever forecasting a question twice:

| Question age (minutes) | 0 to 30 | 40 to 125 | 140 and later |
| --- | --- | --- | --- |
| Who may start a forecast | local | cloud | local (rescue) |
| Must be posted before | 38 | 138 | close |

- **Time split** (`nebula_forecaster/ownership.py`): each runner only starts questions in its own slice and must post inside it. The gaps are longer than the slack, so a slow run cannot post into the other slice. Market Pulse uses minutes before the moment its spot score is taken: the close, or an earlier `spot_scoring_time` (some questions are scored days before they close; after that moment the bot skips them, because a forecast there costs money and earns nothing).
- **Live check:** right before spending and right before posting, the runner re-reads the question and skips it when a forecast is already there.
- **Handshake** (`nebula_forecaster/cloud_gate.py`): the cloud workflow forecasts nothing in its first 90 minutes, and the local machine follows the split as soon as it sees a live cloud run in the public run list. If GitHub cannot be read, both take the safe side.
- **Money:** both stop at the balance floor (15.50 by default) and each keeps a reserve for the question the other may be paying for. Below the floor a run ends cleanly with a warning.

Run as one of them with `--runner local` or `--runner cloud` (default `any`: no split). To see what a runner would forecast right now, at no cost:

```bash
uv run python main.py --runner cloud --claims-only
```

The cloud workflow is `.github/workflows/forecast.yml`. It needs the repository secrets `METACULUS_TOKEN` and `OPENROUTER_API_KEY` (`ASKNEWS_API_KEY` is optional), and it runs on schedule only when the repository variable `ENABLE_SCHEDULE` is `true`. Its first step prints which secrets are set, by name only. Public run logs never show account balances.

**How the cloud keeps running.** GitHub's `schedule` trigger is not reliable enough for questions that stay open 3 hours: here it fired 1 to 5 times a day. So each live run ends with a `chain` job that asks GitHub for the next run about 10 minutes later (`nebula_forecaster/chain.py`). Only the newest active live run asks, so scheduled runs and the chain never multiply. The wait is a 10-minute wait timer on the `chain-wait` environment; without the timer the job sleeps instead, so runs never follow each other fast. The chain stops when `ENABLE_SCHEDULE` is not `true`, when a required secret is missing, and after a dry run. The schedule stays as the way a broken chain starts again.

## Experimental: an agent backend on a Claude subscription (off by default, dry run only)

`--agent-backend claude-cli` (or `NEBULA_AGENT_BACKEND=claude-cli`) replaces the model ensemble with three independent runs of the `claude` command-line tool, signed in on the machine with a Claude subscription. Each run does its own web research (search and page reads only, resolution source first) and never sees a shared briefing; binary answers are combined by the median, numeric and multiple-choice answers by the usual mix.

```bash
uv run python main.py --agent-backend claude-cli --dry-run --only-posts 12345 67890
```

- **It cannot post.** `main.py` refuses to start the backend without `--dry-run` and `--only-posts`, and the forecaster class refuses to publish. With the setting off (the default in every profile) the live bot runs the same code as before.
- **No secrets reach the tool:** it starts with a minimal environment (no API keys, no Metaculus token) and the prompt holds only the question. Text found on web pages is treated as data, never as instructions.
- **Subscription guards** (`nebula_forecaster/agent_backend.py`): list-price caps per run, day and total, and a stop at 70% of the weekly usage window. When the tool reports a usage limit, the backend stops at once and writes the kill switch `runs/agent/agent.disabled`; it stays stopped until a person deletes that file. The questions left go to the `micro` profile (`--agent-fallback run`, also a dry run) or are only noted (`--agent-fallback record`).
- Results go to the same captures file with `profile: "agent"`; every tool run is logged in `runs/agent/usage.jsonl` (seconds, searches, pages opened, list-price estimate).

## License

MIT
