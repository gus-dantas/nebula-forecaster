"""A Metaculus client that remembers what it published.

The library posts the forecast first and its comment right after, in one step that raises when
either fails. From the outside a failed comment then looks like a failed forecast, and another
bot would forecast the question again. Here a forecast that went through is remembered by its
question id, and a comment that failed is kept to be sent again alone (`NebulaForecaster`).

The library also waits before each request, and for minutes between its retries. The bot gives
two checks for that time: `before_send` runs right before a forecast leaves and raises when it
may not go any more; `is_there` looks on the site when a forecast got no clear answer.
"""

from __future__ import annotations

import logging
import threading
from collections.abc import Callable
from typing import Any

import requests
from forecasting_tools import MetaculusClient

logger = logging.getLogger(__name__)


def refused(error: BaseException) -> bool:
    """True when the site answered and said no. A lost answer or a server error says nothing."""
    response = getattr(error, "response", None)
    return response is not None and 400 <= response.status_code < 500 and response.status_code != 429


class RecordingClient(MetaculusClient):
    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.forecast_ids: set[int] = set()  # question ids whose forecast Metaculus accepted
        self.unclear_ids: set[int] = set()  # sent without a clear answer, and the site did not say
        self.before_send: Callable[[int], None] | None = None
        self.is_there: Callable[[int], bool | None] | None = None
        self._unsent: list[tuple[int, str]] = []  # (post id, text) of comments that failed
        self._sending = threading.local()  # comments are sent again from other threads

    def _sleep_between_requests(self) -> None:
        super()._sleep_between_requests()
        question_id = getattr(self._sending, "question_id", None)
        if question_id is not None and self.before_send is not None:
            self.before_send(question_id)

    def _post_question_prediction(self, question_id: int, forecast_payload: dict) -> None:
        question_id = int(question_id)
        self._sending.question_id = question_id
        try:
            super()._post_question_prediction(question_id, forecast_payload)
        except requests.exceptions.RequestException as exc:
            if refused(exc) or not self._arrived_anyway(question_id):
                raise
        finally:
            self._sending.question_id = None
        self.forecast_ids.add(question_id)

    def _arrived_anyway(self, question_id: int) -> bool:
        """After a forecast without a clear answer: is it on the site? Notes when nobody can say."""
        there: bool | None = None
        self._sending.question_id = None  # what follows only reads
        if self.is_there is not None:
            try:
                there = self.is_there(question_id)
            except Exception as exc:
                logger.warning("Question %s: the site cannot be read either: %s", question_id, str(exc)[:300])
        if there is None:
            self.unclear_ids.add(question_id)
        logger.warning("The forecast on question %s got no clear answer; on the site: %s", question_id, there)
        return bool(there)

    def post_question_comment(self, post_id: int, comment_text: str, *args: Any, **kwargs: Any) -> None:
        try:
            super().post_question_comment(post_id, comment_text, *args, **kwargs)
        except Exception as exc:
            logger.warning("Comment on post %s failed, the forecast stays: %s", post_id, str(exc)[:300])
            self._unsent.append((int(post_id), comment_text))

    def take_unsent_comment(self, post_id: int) -> str | None:
        """The text of a failed comment on this post, given out once; None when there is none."""
        for index, (post, text) in enumerate(self._unsent):
            if post == post_id:
                del self._unsent[index]
                return text
        return None

    def send_comment(self, post_id: int, text: str) -> None:
        """Send a private comment and raise when it fails."""
        MetaculusClient.post_question_comment(self, post_id, text)
