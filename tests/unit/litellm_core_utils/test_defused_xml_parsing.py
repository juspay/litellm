"""XML from release feeds, the ECB rate feed, blog feeds, tool-call text and S3 error bodies is parsed with
defusedxml, so an entity-expansion payload is refused instead of expanded (fork #280)."""

from datetime import date

import pytest
from defusedxml import DefusedXmlException

_ENTITY_BOMB = (
    '<?xml version="1.0"?><!DOCTYPE r [<!ENTITY a "aaaaaaaaaa"><!ENTITY b "&a;&a;&a;&a;&a;&a;&a;&a;&a;&a;">]>'
    "<rss><channel><item><link>&b;</link></item></channel></rss>"
)


def test_the_changelog_feed_parser_refuses_entities() -> None:
    from litellm.proxy.ui_crud_endpoints.latest_release_endpoints import latest_changelog_entry

    with pytest.raises(DefusedXmlException):
        latest_changelog_entry(_ENTITY_BOMB.encode())


def test_tool_call_xml_refuses_entities() -> None:
    from litellm.litellm_core_utils.prompt_templates.factory import parse_xml_params

    with pytest.raises(DefusedXmlException):
        parse_xml_params(_ENTITY_BOMB)


def test_the_ecb_feed_still_parses_a_plain_document() -> None:
    from litellm.litellm_core_utils.ecb_reference_rates import EcbFeedRejected, parse_ecb_daily_feed

    feed = (
        b'<?xml version="1.0" encoding="UTF-8"?>'
        b'<gesmes:Envelope xmlns:gesmes="http://www.gesmes.org/xml/2002-08-01"'
        b' xmlns="http://www.ecb.int/vocabulary/2002-08-01/eurofxref">'
        b'<Cube><Cube time="2026-12-22"><Cube currency="USD" rate="1.0800"/></Cube></Cube></gesmes:Envelope>'
    )

    assert not isinstance(parse_ecb_daily_feed(feed, date(2026, 12, 23)), EcbFeedRejected)
