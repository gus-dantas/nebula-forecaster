# Nebula Forecaster

Open-source, fully autonomous AI forecasting bot built for the [Metaculus FutureEval](https://www.metaculus.com/futureeval/) Bot Tournament and MiniBench (`ClimberOfNebulae-bot`).

## Architecture Highlights

- **Live design (`agent` profile, `tournaments.toml`):** three independent runs of an agent that does its own web research (one run when the weekly usage limit gets close), on one local machine, with the cheap `micro` ensemble as reserve (section "The agent" below).
- **Decorrelated 5-member, 4-lab ensemble (`standard` profile, not in use since 24 Dec 2026):** `gpt-6.2-sol` at high reasoning effort (weight 1.3), `gpt-6.1-terra`, `claude-sonnet-5.5`, `gemini-4-hydrogen` and `x-ai/grok-4.3`, all via OpenRouter. Measured cost about US$0.16 per question. Other profiles: `eco` (3 members, about US$0.09), `balanced`, `frontier` and `micro` (the default: 3 cheap members, one search route, about US$0.02; measured on few questions). `tournaments.toml` says which tournaments the bot plays and may give one tournament its own profile and a cap on the number of questions.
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
uv run python main.py --mode tournament --profile micro --min-balance-usd 15.5
```

## Two runners: a local machine and the cloud workflow

Question windows are three hours long, so one machine that goes offline misses questions.
The bot can run in two places at once, on the same Metaculus account and OpenRouter key,
without ever forecasting a question twice:

| Question age (minutes) | 0 to 60 | 78 to 140 | 155 and later |
| --- | --- | --- | --- |
| Who may start a forecast | local | cloud | local (rescue) |
| Must be posted before | 75 | 153 | close |

- **Time split** (`nebula_forecaster/ownership.py`): each runner only starts questions in its own slice and must post inside it. The gaps are longer than the slack, so a slow run cannot post into the other slice. Market Pulse uses minutes before the moment its spot score is taken: the close, or an earlier `spot_scoring_time` (some questions are scored days before they close; after that moment the bot skips them, because a forecast there costs money and earns nothing).
- **Live check:** right before spending and right before posting, the runner re-reads the question and skips it when a forecast is already there. The time slice is checked again after that read, and once more right before each request with a forecast leaves, in case the machine slept. A forecast that got no clear answer is looked up on Metaculus; when that fails too, nobody on this machine forecasts the question again.
- **Comment:** every forecast gets its private comment with the reasoning. A comment that fails is sent again alone (never the forecast); if it still fails, its text is kept in `unsent-comments/` next to the captures file and the row says `comment_posted: false`.
- **Named posts:** `--only-posts` refuses to start without `--dry-run`, `--claims-only` or `--live`, because it posts over a forecast that is already there.
- **Handshake** (`nebula_forecaster/cloud_gate.py`): the cloud workflow forecasts nothing in its first 90 minutes, and the local machine follows the split as soon as it sees a live cloud run in the public run list. If GitHub cannot be read, both take the safe side.
- **Money:** both stop at the balance floor (15.50 by default) and each keeps a reserve for the question the other may be paying for. Below the floor a run ends cleanly with a warning.

Run as one of them with `--runner local` or `--runner cloud` (default `any`: no split). To see what a runner would forecast right now, at no cost:

```bash
uv run python main.py --runner cloud --claims-only
```

The cloud workflow is `.github/workflows/forecast.yml`. It needs the repository secrets `METACULUS_TOKEN` and `OPENROUTER_API_KEY` (`ASKNEWS_API_KEY` is optional), and it runs on schedule only when the repository variable `ENABLE_SCHEDULE` is `true`. Its first step prints which secrets are set, by name only. Public run logs never show account balances.

**How the cloud keeps running.** GitHub's `schedule` trigger is not reliable enough for questions that stay open 3 hours: here it fired 1 to 5 times a day. So each live run ends with a `chain` job that asks GitHub for the next run about 10 minutes later (`nebula_forecaster/chain.py`). Only the newest active live run asks, so scheduled runs and the chain never multiply. The wait is a 10-minute wait timer on the `chain-wait` environment; without the timer the job sleeps instead, so runs never follow each other fast. The chain stops when `ENABLE_SCHEDULE` is not `true`, when a required secret is missing, and after a dry run. The schedule stays as the way a broken chain starts again.

## The agent (local machine only)

A rule in `tournaments.toml` with `profile = "agent"` gives a tournament to three independent runs of the official `claude` command-line tool, signed in on the owner's own machine with the owner's own subscription. Each run does its own web research (search and page reads only, resolution source first) and never sees a shared briefing; binary answers are combined by the median, numeric and multiple-choice answers by the usual mix.

- **One run instead of three:** from the moment either weekly window of the usage page is half used, each question gets one run; the other two stand in one at a time, only when no run before them gave a forecast. The published comment says whether one run or several are behind the forecast.
- **Where it runs:** only on a local machine that sets `NEBULA_AGENT_LIVE=1`. The cloud workflow has no sign-in for the tool and refuses to use it: there the same rule means the `micro` profile.
- **Reserve:** a question the agent cannot answer (error, usage limit, usage page not readable, too little time left) goes to `micro` in the same run while it is under 60 minutes old; after that the cloud runner takes it with `micro`. What the agent did publish never goes to the reserve, so a question gets one forecast.
- **Fall 2026 since 25 Dec 2026:** the cloud is switched off there (`mode = "off"` in GitHub's copy of `tournaments.toml`; the local machine's copy says `"on"`), so the cloud never takes a Fall question with `micro`. MiniBench is unchanged.
- **No secrets reach the tool:** it starts with a minimal environment (no API keys, no Metaculus token) and the prompt holds only the question. Text found on web pages is treated as data, never as instructions.
- **Usage guards** (`nebula_forecaster/agent_backend.py`): list-price caps per run, day and total; the subscription's own usage page is read before every five questions and must show the week of all models and the week of the model in use, or the agent does not start; it stops at 70% of any weekly window; a real usage limit, or a run that starts to use paid extra usage, stops it for 5 hours. The file `agent.disabled` in its state folder stops it until a person deletes it.
- Results go to the same captures file with `profile: "agent"`; every tool run is logged in `usage.jsonl` in the state folder (seconds, searches, pages opened, list-price estimate).

Dry run on chosen questions (nothing is posted):

```bash
uv run python main.py --agent-backend claude-cli --dry-run --only-posts 12345 67890
```

## License

MIT
