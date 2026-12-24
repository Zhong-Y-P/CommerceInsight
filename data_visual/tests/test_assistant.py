from datetime import date

import pytest

from dashboard.assistant import AssistantError, parse_intent


def test_intent_defaults_to_selected_dates():
    start, end = date(2023, 2, 25), date(2023, 3, 3)
    actual = parse_intent('{"action":"category","start":null,"end":null}', start, end)
    assert actual == ("category", start, end)


@pytest.mark.parametrize("reply", [
    '{"action":"sql","start":null,"end":null}',
    '{"action":"overview","start":"2024-01-01","end":"2024-01-02"}',
    '{"action":"overview","start":"2023-03-03","end":"2023-02-25"}',
    '{"action":"category","start":"2023-02-25","end":null}',
])
def test_intent_rejects_unsupported_actions_and_dates(reply):
    with pytest.raises(AssistantError):
        parse_intent(reply, date(2023, 2, 25), date(2023, 3, 3))
