"""Exercise event responses without making HTTP requests."""

import asyncio
import json
import unittest
from unittest.mock import MagicMock, Mock

from examples.wos_client import main


def response(status, text):
    return Mock(status_code=status, text=text, json=lambda: json.loads(text))


class TestEventResponse(unittest.TestCase):
    def run_client(self, status, text):
        factory = MagicMock()
        client = factory.return_value.__aenter__.return_value
        client.post.side_effect = [
            response(status, text),
            response(200, '{"recommendation_id":"r-9"}'),
            response(200, '{"status":"recorded"}'),
        ]
        client.get.return_value = response(200, "[]")
        messages = []

        exit_code = asyncio.run(main(output=messages.append, client_factory=factory))

        self.assertEqual(
            [call.args[0] for call in client.post.await_args_list],
            ["/v1/events", "/v1/recommendations", "/v1/feedback"],
        )
        client.get.assert_awaited_once_with("/v1/skills")
        return exit_code, messages

    def test_plain_text_event_error(self):
        exit_code, messages = self.run_client(502, "sample proxy down")
        self.assertEqual(exit_code, 1)
        self.assertIn("Event: 502 sample proxy down", messages)

    def test_json_event_error(self):
        exit_code, messages = self.run_client(503, '{"detail":"fake outage"}')
        self.assertEqual(exit_code, 1)
        self.assertIn('Event: 503 {"detail":"fake outage"}', messages)

    def test_successful_event(self):
        exit_code, messages = self.run_client(200, '{"status":"accepted"}')
        self.assertEqual(exit_code, 0)
        self.assertIn("Event: 200 {'status': 'accepted'}", messages)
