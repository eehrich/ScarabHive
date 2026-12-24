"""``context.timezone`` is what every prompt calls "now": a name nobody knows is refused, not replaced."""
from __future__ import annotations

import re
from datetime import datetime, timedelta

import pytest
import pytz
from pydantic import ValidationError

from agent_system.config.models import ContextConfig
from agent_system.utils.prompt_renderer import get_datetime_context


def test_a_mistyped_time_zone_is_refused_with_the_name_it_was_meant_to_be():
    with pytest.raises(ValidationError, match="Europe/Berln.*did you mean 'Europe/Berlin'"):
        ContextConfig(timezone="Europe/Berln")


@pytest.mark.parametrize("given, hours", [("UTC+2", 2), ("GMT+1", 1), ("Etc/UTC+2", 2), ("utc-05:00", -5), ("+02:00", 2)])
def test_an_offset_is_answered_with_the_zone_that_has_it(given, hours):
    """These zones carry the sign the other way round, and the closest name of all is plain UTC."""
    with pytest.raises(ValidationError) as refused:
        ContextConfig(timezone=given)
    [zone] = re.findall(r"did you mean '([^']+)'", str(refused.value))
    assert datetime.now(pytz.timezone(zone)).utcoffset() == timedelta(hours=hours)


@pytest.mark.parametrize("given", ["UTC+5:30", "UTC+20", "CET+1"])
def test_an_offset_without_a_zone_of_its_own_gets_no_suggestion(given):
    with pytest.raises(ValidationError) as refused:
        ContextConfig(timezone=given)
    assert "did you mean" not in str(refused.value)


@pytest.mark.parametrize("given, known", [("Asia/Tokyo", "Asia/Tokyo"), ("asia/tokyo", "Asia/Tokyo"), ("utc", "UTC")])
def test_a_known_time_zone_reaches_the_prompt_under_its_own_name(given, known):
    zone = ContextConfig(timezone=given).timezone
    now = get_datetime_context(zone)
    assert now["current_timezone"] == known
    assert now["current_datetime"].endswith("+09:00" if known == "Asia/Tokyo" else "+00:00")
