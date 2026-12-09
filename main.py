"""CLI entrypoint for Nebula Forecaster on Metaculus FutureEval tournaments."""

from __future__ import annotations

import argparse
import asyncio
import logging
import os
import sys
from datetime import UTC, datetime
from typing import Literal

import dotenv
import httpx
from forecasting_tools import MetaculusClient, MonetaryCostManager

from nebula_forecaster.bot import NebulaForecaster
from nebula_forecaster.config import build_config, check_openrouter_balance

dotenv.load_dotenv()
logger = logging.getLogger(__name__)

RunMode = Literal[
    "tournament",
    "minibench",
    "market_pulse",
    "fall",
    "spring",
    "test_questions",
    "metaculus_cup",
]


def _discover_active_tournaments(client: MetaculusClient) -> list[int | str]:
    """Return active bot-eligible FutureEval, MiniBench, and Market Pulse tournaments."""
    tournaments: list[int | str] = [
        client.CURRENT_AI_COMPETITION_ID,
        client.CURRENT_MINIBENCH_ID,
        client.CURRENT_MARKET_PULSE_ID,
    ]
    seen_slugs: set[str] = {str(t).lower() for t in tournaments}
    if client.CURRENT_AI_COMPETITION_ID == 33121:
        seen_slugs.add("fall-futureeval-2026")

    token = os.getenv("METACULUS_TOKEN", "").strip()
    if not token:
        return tournaments
    try:
        resp = httpx.get(
            "https://www.metaculus.com/api/projects/tournaments/",
            headers={"Authorization": f"Token {token}"},
            timeout=15.0,
        )
        if resp.status_code == 200:
            now_iso = datetime.now(UTC).isoformat()
            for item in resp.json():
                slug = str(item.get("slug") or "").strip()
                fend = str(item.get("forecasting_end_date") or "")
                bots = str(item.get("bot_leaderboard_status") or "")
                if not slug or slug.lower() in seen_slugs:
                    continue
                if fend and fend < now_iso:
                    continue
                if (
                    ("futureeval" in slug.lower() and bots == "bots_only")
                    or ("market-pulse" in slug.lower() and bots == "include")
                    or ("minibench" in slug.lower())
                ):
                    tournaments.append(slug)
                    seen_slugs.add(slug.lower())
    except Exception as exc:
        logger.debug("Tournament auto-discovery skipped: %s", exc)
    return tournaments


def _check_required_env(dry_run: bool) -> None:
    missing: list[str] = []
    if not os.getenv("METACULUS_TOKEN"):
        missing.append("METACULUS_TOKEN")
    if not os.getenv("OPENROUTER_API_KEY"):
        missing.append("OPENROUTER_API_KEY")
    if missing:
        raise SystemExit(
            f"Missing required environment variable(s): {', '.join(missing)}. "
            "Set them in your environment or GitHub Actions secrets."
        )
    if dry_run:
        logger.info("DRY RUN mode enabled: forecasts will NOT be published to Metaculus.")


async def _run(args: argparse.Namespace) -> int:
    if args.check_balance:
        bal = await check_openrouter_balance()
        logger.info("OpenRouter key status: %s", bal)
        return 0 if bal.get("status") == "ok" else 1

    _check_required_env(dry_run=args.dry_run)
    config = build_config(profile=args.profile, max_run_cost_usd=args.max_cost_usd)

    bal = await check_openrouter_balance()
    logger.info("OpenRouter credit balance check: %s", bal)
    remaining = bal.get("effective_remaining")
    if isinstance(remaining, (int, float)) and remaining < 0.50:
        logger.error(
            "OpenRouter spendable balance ($%.2f) is below $0.50 safety floor "
            "(key limit_remaining=%s, account_remaining=%s, is_free_tier=%s). "
            "Add credits at https://openrouter.ai/settings/credits; aborting.",
            remaining,
            bal.get("limit_remaining"),
            bal.get("account_remaining"),
            bal.get("is_free_tier"),
        )
        return 1

    bot = NebulaForecaster(
        config=config,
        publish_reports_to_metaculus=not args.dry_run,
        skip_previously_forecasted_questions=(args.mode != "test_questions"),
    )
    client = MetaculusClient()

    reports = []
    with MonetaryCostManager(config.max_run_cost_usd) as cost_manager:
        if args.only_posts:
            questions = [client.get_question_by_post_id(pid) for pid in args.only_posts]
            bot.skip_previously_forecasted_questions = False
            reports = await bot.forecast_questions(questions, return_exceptions=True)
        elif args.mode == "tournament":
            tournaments = _discover_active_tournaments(client)
            for tid in tournaments:
                logger.info("Checking tournament %s...", tid)
                batch = await bot.forecast_on_tournament(tid, return_exceptions=True)
                reports.extend(batch)
        elif args.mode == "minibench":
            reports = await bot.forecast_on_tournament(
                client.CURRENT_MINIBENCH_ID, return_exceptions=True
            )
        elif args.mode == "market_pulse":
            reports = await bot.forecast_on_tournament(
                client.CURRENT_MARKET_PULSE_ID, return_exceptions=True
            )
        elif args.mode == "fall":
            reports = await bot.forecast_on_tournament("fall-futureeval-2026", return_exceptions=True)
        elif args.mode == "spring":
            reports = await bot.forecast_on_tournament(
                "spring-futureeval-2027", return_exceptions=True
            )
        elif args.mode == "metaculus_cup":
            bot.skip_previously_forecasted_questions = False
            reports = await bot.forecast_on_tournament(
                client.CURRENT_METACULUS_CUP_ID, return_exceptions=True
            )
        elif args.mode == "test_questions":
            bot.skip_previously_forecasted_questions = False
            questions = client.get_all_open_questions_from_tournament("bot-testing-area")
            if args.limit:
                questions = questions[: args.limit]
            reports = await bot.forecast_questions(questions, return_exceptions=True)

        logger.info(
            "Run finished. Forecasted %d item(s). Tracked LLM cost: $%.4f / $%.2f cap.",
            len(reports),
            cost_manager.current_usage,
            config.max_run_cost_usd,
        )

    bot.log_report_summary(reports)
    failures = [r for r in reports if isinstance(r, BaseException)]
    if failures and len(failures) == len(reports):
        return 1
    return 0


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run Nebula Forecaster on Metaculus FutureEval")
    parser.add_argument(
        "--mode",
        choices=[
            "tournament",
            "minibench",
            "market_pulse",
            "fall",
            "spring",
            "test_questions",
            "metaculus_cup",
        ],
        default="tournament",
        help="Target competition mode (default: tournament = seasonal + minibench + market pulse).",
    )
    parser.add_argument(
        "--profile",
        choices=["balanced", "eco", "frontier"],
        default=os.getenv("NEBULA_PROFILE", "balanced"),
        help="Model ensemble budget profile (default: balanced).",
    )
    parser.add_argument(
        "--max-cost-usd",
        type=float,
        default=None,
        help="Hard per-run USD cost cap via MonetaryCostManager.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Run research and forecasting without publishing predictions to Metaculus.",
    )
    parser.add_argument(
        "--only-posts",
        type=int,
        nargs="+",
        default=None,
        help="Forecast only these specific Metaculus post IDs.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Limit number of questions in test_questions mode.",
    )
    parser.add_argument(
        "--check-balance",
        action="store_true",
        help="Only check OpenRouter API credit remaining and exit.",
    )
    return parser.parse_args(argv)


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(levelname)s - %(name)s - %(message)s",
    )
    sys.exit(asyncio.run(_run(parse_args())))
