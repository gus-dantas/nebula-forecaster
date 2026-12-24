"""CLI entrypoint for Nebula Forecaster on Metaculus FutureEval tournaments."""

from __future__ import annotations

import argparse
import asyncio
import fcntl
import json
import logging
import os
import sys
import time
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal

import dotenv
import httpx
from forecasting_tools import MetaculusClient, MonetaryCostManager

from nebula_forecaster import agent_backend
from nebula_forecaster.bot import NebulaForecaster, find_skip
from nebula_forecaster.cloud_gate import cloud_armed_now
from nebula_forecaster.config import (
    AGENT_BACKENDS,
    AGENT_RESERVE_PROFILE,
    DEFAULT_MIN_BALANCE_USD,
    DEFAULT_PROFILE,
    BotConfig,
    balance_for_log,
    build_config,
    check_openrouter_balance,
    money,
)
from nebula_forecaster.ownership import is_bot_prize_tournament, scoring_deadline
from nebula_forecaster.tournament_switch import Switch, load_switch

dotenv.load_dotenv()
logger = logging.getLogger(__name__)

LOCK_PATH = Path(__file__).resolve().parent / "runs" / "bot.lock"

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
                name = str(item.get("name") or "").strip().lower()
                fend = str(item.get("forecasting_end_date") or "")
                bots = str(item.get("bot_leaderboard_status") or "")
                tid_key = slug.lower() if slug else str(item.get("id") or "")
                if not tid_key or tid_key in seen_slugs:
                    continue
                if fend and fend < now_iso:
                    continue
                if is_bot_prize_tournament(slug, name, bots):
                    tournaments.append(slug or int(item["id"]))
                    seen_slugs.add(tid_key)
    except Exception as exc:
        logger.debug("Tournament auto-discovery skipped: %s", exc)
    return tournaments


def apply_tournament_switch(
    tournaments: list[int | str], switch: Switch | None = None
) -> tuple[list[int | str], list[tuple[int | str, str]]]:
    """(tournaments to forecast, [(tournament switched off, reason)]) from `tournaments.toml`.

    The file is read again on every run, so flipping a line takes effect on the next cycle
    of each runner. A tournament that is off is never listed: it costs nothing.
    """
    switch = switch or load_switch()
    playing: list[int | str] = []
    paused: list[tuple[int | str, str]] = []
    for tid in tournaments:
        mode, why = switch.decide(tid)
        if mode == "on":
            playing.append(tid)
        else:
            paused.append((tid, why))
    return playing, paused


def count_forecast_questions(tournament: int | str, get=httpx.get, pause: float = 2.0) -> int | None:
    """Questions of this tournament the bot account has already forecast, open or not.

    Read from Metaculus, so both runners count the same thing without sharing a file. None
    when it cannot be read: a cap that cannot be checked must not spend.
    """
    token = os.getenv("METACULUS_TOKEN", "").strip()
    if not token:
        return None
    headers = {"Authorization": f"Token {token}"}
    try:
        me = get("https://www.metaculus.com/api/users/me/", headers=headers, timeout=20.0)
        if me.status_code != 200:
            return None
        user_id = me.json().get("id")
        if not isinstance(user_id, int):
            return None
        mine = 0
        for offset in range(0, 1000, 100):
            resp = get(
                "https://www.metaculus.com/api/posts/",
                params={
                    "tournaments": str(tournament),
                    "forecaster_id": user_id,
                    "with_cp": "true",
                    "limit": 100,
                    "offset": offset,
                },
                headers=headers,
                timeout=40.0,
            )
            if resp.status_code != 200:
                return None
            data = resp.json()
            posts = data.get("results") or []
            for post in posts:
                single = post.get("question")
                group = (post.get("group_of_questions") or {}).get("questions") or []
                for question in [single] if single else group:
                    if ((question or {}).get("my_forecasts") or {}).get("latest"):
                        mine += 1
            if not data.get("next") or not posts:
                return mine
            time.sleep(pause)
    except Exception as exc:
        logger.debug("Counting forecast questions of %s failed: %s", tournament, exc)
    return None


def _annotate(level: str, message: str) -> None:
    """Show a line on the GitHub Actions run page (no effect anywhere else)."""
    if os.getenv("GITHUB_ACTIONS") == "true":
        print(f"::{level}::{message}", flush=True)


def split_outcomes(reports: list) -> tuple[list, list, list]:
    """(posted reports, skips, real failures). A skip is a choice, not an error."""
    done = [r for r in reports if not isinstance(r, BaseException)]
    errors = [r for r in reports if isinstance(r, BaseException)]
    skips = [r for r in errors if find_skip(r) is not None]
    failures = [r for r in errors if find_skip(r) is None]
    return done, skips, failures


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


def _is_market_pulse(tid: int | str) -> bool:
    return "market-pulse" in str(tid).lower()


def _filter_market_pulse_due(
    questions: list,
    min_seconds: int,
    max_seconds: int,
) -> list:
    """Keep only Market Pulse questions whose spot score is taken within the fresh-data window.

    The spot score is usually taken at the close, sometimes days earlier; a question whose
    moment has passed is dropped, because a forecast there costs money and earns nothing.
    """
    now = datetime.now(UTC)
    due = []
    for q in questions:
        if getattr(q, "already_forecasted", False):
            continue
        deadline = scoring_deadline(q)
        if deadline is not None:
            secs = (deadline - now).total_seconds()
            if min_seconds <= secs <= max_seconds:
                due.append(q)
        else:
            due.append(q)
    return due


async def _forecast_tournament_with_agent(
    bot: NebulaForecaster,
    reserve: NebulaForecaster,
    client: MetaculusClient,
    tid: int | str,
    config: BotConfig,
    limit: int | None = None,
) -> list:
    """The tournament's due questions with the live agent; `reserve` takes what it leaves."""
    from nebula_forecaster.agent_forecaster import forecast_live

    questions = client.get_all_open_questions_from_tournament(tid)
    if _is_market_pulse(tid):
        questions = _filter_market_pulse_due(
            questions,
            min_seconds=config.min_seconds_before_close,
            max_seconds=config.market_pulse_max_seconds_before_close,
        )
    fresh = [q for q in questions if not getattr(q, "already_forecasted", False)]
    return await forecast_live(fresh if limit is None else fresh[:limit], bot, reserve)


async def _forecast_tournament(
    bot: NebulaForecaster,
    client: MetaculusClient,
    tid: int | str,
    config,
    limit: int | None = None,
) -> list:
    """Forecast the tournament's due questions. `limit` (a rule's cap, minus what the bot
    account already forecast there) is the most new questions this run may take."""
    if _is_market_pulse(tid):
        open_qs = client.get_all_open_questions_from_tournament(tid)
        due = _filter_market_pulse_due(
            open_qs,
            min_seconds=config.min_seconds_before_close,
            max_seconds=config.market_pulse_max_seconds_before_close,
        )
        if limit is not None:
            due = [q for q in due if not getattr(q, "already_forecasted", False)][:limit]
        if not due:
            logger.info(
                "Market Pulse %s: %d open question(s), 0 within %dh spot-score window.",
                tid,
                len(open_qs),
                config.market_pulse_max_seconds_before_close // 3600,
            )
            return []
        logger.info("Market Pulse %s: forecasting %d question(s) inside close window.", tid, len(due))
        return await bot.forecast_questions(due, return_exceptions=True)
    if limit is not None:
        open_qs = client.get_all_open_questions_from_tournament(tid)
        fresh = [q for q in open_qs if not getattr(q, "already_forecasted", False)][:limit]
        return await bot.forecast_questions(fresh, return_exceptions=True)
    return await bot.forecast_on_tournament(tid, return_exceptions=True)


def _acquire_run_lock(path: Path = LOCK_PATH):
    """Return an open, exclusively locked file handle, or None if another run holds it.

    Frequent schedules can overlap a long run; two live runs would double-forecast and
    double-spend, so the second one exits cleanly instead.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    handle = path.open("a+")
    try:
        fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        handle.close()
        return None
    handle.seek(0)
    handle.truncate()
    handle.write(f"{os.getpid()} {datetime.now(UTC).isoformat()}\n")
    handle.flush()
    return handle


def questions_for_posts(client: MetaculusClient, post_ids: list[int]) -> list:
    """Questions of the given posts. A group post gives its open sub-questions.

    A group post (every Market Pulse question) holds several questions, and the plain
    lookup raises on it; here its sub-questions are unpacked and the closed ones dropped.
    """
    questions: list = []
    for pid in post_ids:
        found = client.get_question_by_post_id(pid, group_question_mode="unpack_subquestions")
        if isinstance(found, list):
            open_now = [q for q in found if str(getattr(q.state, "value", q.state)).lower() == "open"]
            logger.info("Post %s is a group: %d of %d sub-question(s) open.", pid, len(open_now), len(found))
            questions.extend(open_now)
        else:
            questions.append(found)
    return questions


def summarize_question_costs(reports: list) -> tuple[int, float, float]:
    """(count, total, mean) of per-question cost from successful ForecastReports."""
    costs = [
        float(r.price_estimate)
        for r in reports
        if not isinstance(r, BaseException) and isinstance(getattr(r, "price_estimate", None), (int, float))
    ]
    if not costs:
        return 0, 0.0, 0.0
    return len(costs), sum(costs), sum(costs) / len(costs)


async def _run_agent_dry(args: argparse.Namespace, config: BotConfig) -> int:
    """Dry run of the `claude -p` backend on the given posts. Nothing is posted.

    Exit status: 0 done, 1 a question failed, 3 a subscription guard said not to start.
    """
    from nebula_forecaster.agent_forecaster import (
        FALLBACK_PROFILE,
        AgentForecaster,
        agent_config,
        forecast_with_fallback,
    )

    blocked = agent_backend.blocked_reason(agent_backend.read_usage(), datetime.now(UTC))
    if blocked:
        logger.warning("Agent backend not started: %s.", blocked)
        return 3
    started = datetime.now(UTC).isoformat(timespec="seconds")
    questions = questions_for_posts(MetaculusClient(), args.only_posts)
    bot = AgentForecaster(agent_config(config, config.captures_path))

    def micro_bot() -> NebulaForecaster:
        micro = build_config(
            profile="micro",
            max_run_cost_usd=config.max_run_cost_usd,
            min_balance_usd=config.min_balance_usd,
            runner=config.runner,
            agent_backend="off",
        )
        micro = replace(micro, profile=FALLBACK_PROFILE, captures_path=config.captures_path)  # type: ignore[arg-type]
        return NebulaForecaster(
            config=micro,
            publish_reports_to_metaculus=False,
            skip_previously_forecasted_questions=False,
        )

    # OpenRouter money is used only by the parse rescue of a loose answer, or by `micro`.
    with MonetaryCostManager(config.max_run_cost_usd):
        summary = await forecast_with_fallback(
            questions, bot, micro_bot, getattr(args, "agent_fallback", "run"), config.captures_path
        )
    summary.update(agent_backend.summarize_usage(agent_backend.read_usage(), started))
    logger.info("Agent backend (dry run, nothing posted): %s", json.dumps(summary))
    return 1 if summary["failed"] else 0


async def _run(args: argparse.Namespace) -> int:
    if args.check_balance:
        bal = await check_openrouter_balance()
        logger.info("OpenRouter key status: %s", balance_for_log(bal, DEFAULT_MIN_BALANCE_USD))
        return 0 if bal.get("status") == "ok" else 1

    _check_required_env(dry_run=args.dry_run)
    config = build_config(
        profile=args.profile,
        max_run_cost_usd=args.max_cost_usd,
        min_balance_usd=args.min_balance_usd,
        runner=args.runner,
        agent_backend=getattr(args, "agent_backend", None),
    )
    if config.profile == "agent":
        logger.error("The agent profile runs only through a rule of tournaments.toml; refusing to start.")
        return 2
    if config.agent_backend != "off" and not (args.dry_run and args.only_posts):
        # This switch is the test bench: a dry run on named posts, so it can post nothing.
        # Live use goes through a rule of tournaments.toml with profile = "agent".
        logger.error(
            "Agent backend %s runs only with --dry-run and --only-posts; refusing to start.",
            config.agent_backend,
        )
        return 2
    if getattr(args, "only_posts", None) and not (
        args.dry_run or args.claims_only or getattr(args, "live", False)
    ):
        logger.error(
            "--only-posts publishes over a forecast that is already there. Add --dry-run to test, "
            "or --live to really publish; refusing to start."
        )
        return 2
    floor = config.min_balance_usd
    logger.info("Runner: %s (see nebula_forecaster/ownership.py).", config.runner)

    if config.runner == "cloud" and not args.dry_run and not args.claims_only:
        # The cloud forecasts only once the local machine had time to notice it is on.
        armed, why = await asyncio.to_thread(cloud_armed_now)
        logger.info("Cloud gate: %s", why)
        if not armed:
            _annotate("notice", f"runner=cloud forecasts=0 ({why})")
            return 0

    bal = await check_openrouter_balance()
    logger.info("OpenRouter credit balance check: %s", balance_for_log(bal, floor))
    start_usage = bal.get("usage") if isinstance(bal.get("usage"), (int, float)) else None
    remaining = bal.get("effective_remaining")
    if isinstance(remaining, (int, float)) and remaining < floor:
        # Planned stop, not a crash: nothing is spent and the run ends cleanly. The local
        # routine raises the "balance_near_floor" alert; in the cloud the run page shows it.
        logger.warning(
            "OpenRouter spendable balance (%s) is below the $%.2f safety floor "
            "(key limit_remaining=%s, account_remaining=%s, is_free_tier=%s); "
            "not forecasting, nothing spent.",
            money(remaining),
            floor,
            money(bal.get("limit_remaining")),
            money(bal.get("account_remaining")),
            bal.get("is_free_tier"),
        )
        _annotate(
            "warning",
            f"Balance floor reached: spendable balance is under ${floor:.2f}. No forecasts until it rises.",
        )
        return 0

    if config.agent_backend != "off":
        return await _run_agent_dry(args, config)

    bot = NebulaForecaster(
        config=config,
        publish_reports_to_metaculus=not (args.dry_run or args.claims_only),
        skip_previously_forecasted_questions=(args.mode != "test_questions"),
    )
    bot.claims_only = bool(args.claims_only)
    client = MetaculusClient()
    # One bot per budget profile. Only a rule of tournaments.toml asks for a second one.
    bots: dict[str, NebulaForecaster] = {config.profile: bot}
    configs = {config.profile: config}

    def bot_for(profile: str) -> tuple[NebulaForecaster, object]:
        if profile not in bots:
            configs[profile] = build_config(
                profile=profile,  # type: ignore[arg-type]
                max_run_cost_usd=args.max_cost_usd,
                min_balance_usd=args.min_balance_usd,
                runner=args.runner,
            )
            bots[profile] = NebulaForecaster(
                config=configs[profile],
                publish_reports_to_metaculus=not (args.dry_run or args.claims_only),
                skip_previously_forecasted_questions=True,
            )
            bots[profile].claims_only = bool(args.claims_only)
        return bots[profile], configs[profile]

    def live_agent() -> tuple[NebulaForecaster | None, str]:
        """(the publishing agent, "") or (None, why this run may not use it)."""
        if args.dry_run or args.claims_only:
            return None, "a run that publishes nothing does not use the subscription on tournament questions"
        why = agent_backend.not_ready_reason(config.runner)
        if why:
            return None, why
        if "agent" not in bots:
            from nebula_forecaster.agent_forecaster import AgentForecaster

            agent_backend.use_live_limits()
            configs["agent"] = build_config(
                profile="agent",
                max_run_cost_usd=args.max_cost_usd,
                min_balance_usd=args.min_balance_usd,
                runner=args.runner,
            )
            bots["agent"] = AgentForecaster(configs["agent"], live=True)
        return bots["agent"], ""

    reports = []
    with MonetaryCostManager(config.max_run_cost_usd) as cost_manager:
        if args.only_posts:
            questions = questions_for_posts(client, args.only_posts)
            bot.skip_previously_forecasted_questions = bool(args.claims_only)
            reports = await bot.forecast_questions(questions, return_exceptions=True)
        elif args.mode == "tournament":
            switch = load_switch()
            tournaments, paused = apply_tournament_switch(_discover_active_tournaments(client), switch)
            for tid, why in paused:
                logger.info("Tournament %s is switched off in tournaments.toml (%s); not forecasting it.", tid, why)
            if paused:
                _annotate(
                    "notice",
                    "Switched off in tournaments.toml: " + ", ".join(str(tid) for tid, _ in paused),
                )
            for tid in tournaments:
                rule = switch.rule_for(tid)
                profile = (rule.profile if rule else "") or config.profile
                cap = rule.max_questions if rule else 0
                room: int | None = None
                if cap:
                    taken = await asyncio.to_thread(count_forecast_questions, tid)
                    if taken is None:
                        logger.warning(
                            "Tournament %s has a cap of %d question(s) and the count could not be read; "
                            "not forecasting it in this run.",
                            tid,
                            cap,
                        )
                        continue
                    room = cap - taken
                    if room <= 0:
                        logger.warning(
                            "Tournament %s: cap of %d question(s) in tournaments.toml reached (%d forecast); stopped.",
                            tid,
                            cap,
                            taken,
                        )
                        _annotate("warning", f"Cap reached in {tid}: {taken} of {cap} question(s). Stopped there.")
                        continue
                logger.info(
                    "Checking tournament %s (profile %s%s)...",
                    tid,
                    profile,
                    f", room for {room} more question(s)" if room is not None else "",
                )
                agent = None
                if profile == "agent":
                    try:
                        agent, why = live_agent()
                    except Exception as exc:
                        logger.exception("The agent could not be set up.")
                        agent, why = None, f"{type(exc).__name__}: {exc}"
                    if agent is None:
                        profile = AGENT_RESERVE_PROFILE
                        logger.info("The agent does not run here (%s); profile %s instead.", why, profile)
                t_bot, t_config = bot_for(profile if agent is None else AGENT_RESERVE_PROFILE)
                try:
                    if agent is not None:
                        batch = await _forecast_tournament_with_agent(
                            agent, t_bot, client, tid, configs["agent"], limit=room
                        )
                    else:
                        batch = await _forecast_tournament(t_bot, client, tid, t_config, limit=room)
                except Exception as exc:
                    # Counted as a failure of this run; the other tournaments still get theirs.
                    logger.exception("Tournament %s stopped with an error.", tid)
                    batch = [exc]
                reports.extend(batch)
                if batch:
                    mid_bal = await check_openrouter_balance()
                    mid_rem = mid_bal.get("effective_remaining")
                    mid_usage = mid_bal.get("usage")
                    real_spent = (
                        float(mid_usage) - float(start_usage)
                        if isinstance(mid_usage, (int, float)) and start_usage is not None
                        else 0.0
                    )
                    if real_spent >= config.max_run_cost_usd:
                        logger.warning(
                            "Real OpenRouter run spend ($%.4f) reached cap ($%.2f); stopping remaining tournaments.",
                            real_spent,
                            config.max_run_cost_usd,
                        )
                        break
                    if isinstance(mid_rem, (int, float)) and mid_rem < floor:
                        logger.warning(
                            "OpenRouter spendable balance (%s) dropped below the $%.2f safety floor; stopping.",
                            money(mid_rem),
                            floor,
                        )
                        break
        elif args.mode == "minibench":
            reports = await bot.forecast_on_tournament(
                client.CURRENT_MINIBENCH_ID, return_exceptions=True
            )
        elif args.mode == "market_pulse":
            reports = await _forecast_tournament(
                bot, client, client.CURRENT_MARKET_PULSE_ID, config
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

        end_bal = await check_openrouter_balance()
        end_usage = end_bal.get("usage")
        real_spent = (
            float(end_usage) - float(start_usage)
            if isinstance(end_usage, (int, float)) and start_usage is not None
            else None
        )
        logger.info(
            "Run finished. Forecasted %d item(s). LiteLLM est: $%.4f | Real OpenRouter spend: %s | Remaining: %s.",
            len(reports),
            cost_manager.current_usage,
            f"${real_spent:.4f}" if real_spent is not None else "n/a",
            money(end_bal.get("effective_remaining")),
        )

    n_cost, total_cost, mean_cost = summarize_question_costs(reports)
    logger.info(
        "Per-question cost (OpenRouter-reported, this bot only): %d question(s), total $%.4f, mean $%.4f.",
        n_cost,
        total_cost,
        mean_cost,
    )
    done, skips, failures = split_outcomes(reports)
    # Skips are choices, not errors: keep them out of the error list. The exit code below
    # decides success, so the library summary only logs.
    skip_ids = {id(r) for r in skips}
    bot.log_report_summary([r for r in reports if id(r) not in skip_ids], raise_errors=False)
    for other in bots.values():
        if other is not bot:
            bot.skipped.extend(other.skipped)
            bot.claimed.extend(other.claimed)
    for post_id, reason in bot.skipped:
        logger.info("Skipped post %s: %s", post_id, reason)
    if args.claims_only:
        logger.info(
            "CLAIMS ONLY (nothing forecast, nothing spent): runner %s would forecast %d post(s) now: %s",
            config.runner,
            len(bot.claimed),
            sorted(p for p in bot.claimed if p is not None),
        )
        return 0
    logger.info(
        "Outcome: %d forecast(s) %s, %d skipped, %d failed.",
        len(done),
        "computed (dry run)" if args.dry_run else "posted",
        len(bot.skipped),
        len(failures),
    )
    _annotate(
        "notice",
        f"runner={config.runner} forecasts={len(done)} skipped={len(bot.skipped)} failed={len(failures)}",
    )
    if any("Balance floor" in reason for _, reason in bot.skipped):
        _annotate("warning", "Balance floor reached during the run: some questions were not started.")
    if failures:
        _annotate("error", f"{len(failures)} question(s) failed; see the log.")
    if failures and not done:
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
        choices=["standard", "balanced", "eco", "frontier", "micro"],
        default=os.getenv("NEBULA_PROFILE", DEFAULT_PROFILE),
        help=f"Model ensemble budget profile (default: {DEFAULT_PROFILE}).",
    )
    parser.add_argument(
        "--runner",
        choices=["any", "local", "cloud"],
        default=None,
        help=(
            "Which machine this is. local and cloud split every question by time so the two "
            "never forecast the same one (default: env NEBULA_RUNNER or any = no split)."
        ),
    )
    parser.add_argument(
        "--min-balance-usd",
        type=float,
        default=None,
        help=(
            "Never start or continue forecasting when the OpenRouter spendable balance is below "
            f"this many USD (default: env NEBULA_MIN_BALANCE_USD or {DEFAULT_MIN_BALANCE_USD})."
        ),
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
        "--claims-only",
        action="store_true",
        help="List which open questions this runner would forecast right now, then stop. Costs nothing.",
    )
    parser.add_argument(
        "--only-posts",
        type=int,
        nargs="+",
        default=None,
        help="Forecast only these specific Metaculus post IDs (with --dry-run, --claims-only or --live).",
    )
    parser.add_argument(
        "--live",
        action="store_true",
        help="With --only-posts: really publish, also over a forecast that is already there.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Limit number of questions in test_questions mode.",
    )
    parser.add_argument(
        "--agent-backend",
        choices=list(AGENT_BACKENDS),
        default=None,
        help=(
            "Forecast with independent `claude -p` runs on a Claude subscription instead of the "
            "model ensemble. Dry run on --only-posts only; it never posts "
            "(default: env NEBULA_AGENT_BACKEND or off)."
        ),
    )
    parser.add_argument(
        "--agent-fallback",
        choices=["run", "record"],
        default="run",
        help=(
            "Agent backend, on a usage limit: run = the micro profile forecasts the questions "
            "left (dry run, paid); record = only note that micro takes them (default: run)."
        ),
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
    cli_args = parse_args()
    # Only live (publishing) runs need the lock; dry runs and balance checks never block them.
    needs_lock = not (cli_args.check_balance or cli_args.dry_run or cli_args.claims_only)
    lock = _acquire_run_lock() if needs_lock else None
    if needs_lock and lock is None:
        logger.info("Another Nebula Forecaster run holds %s; exiting without work.", LOCK_PATH)
        sys.exit(0)
    sys.exit(asyncio.run(_run(cli_args)))
