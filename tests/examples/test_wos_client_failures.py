"""Exercise the example client without a network or an HTTPX installation."""

import io
import runpy
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import MagicMock, Mock, patch


CLIENT = Path(__file__).resolve().parents[2] / "examples" / "wos_client.py"


def response(status, body):
    result = Mock(status_code=status)
    result.json.return_value = body
    return result


def run_client(status, body):
    httpx = MagicMock()
    client = httpx.AsyncClient.return_value.__aenter__.return_value
    client.post.side_effect = [
        response(200, {}),
        response(status, body),
        response(200, {}),
    ]
    client.get.return_value = response(200, {})
    output = io.StringIO()
    with patch.dict("sys.modules", {"httpx": httpx}), redirect_stdout(output):
        try:
            runpy.run_path(str(CLIENT), run_name="__main__")
        except SystemExit as exc:
            if exc.code is None:
                raise
            exit_code = exc.code
        else:
            exit_code = None

    feedback = [
        call.kwargs["json"]
        for call in client.post.await_args_list
        if call.args[0] == "/v1/feedback"
    ]
    return output.getvalue(), feedback, exit_code


class TestRecommendationFeedback(unittest.TestCase):
    def test_unavailable_with_identifier(self):
        output, feedback, exit_code = run_client(
            503, {"detail": "unavailable", "recommendation_id": "r-7"}
        )
        self.assertEqual(exit_code, 1)
        self.assertEqual(feedback, [])
        self.assertIn("Recommendation failed: 503", output)

    def test_unavailable_without_identifier(self):
        output, feedback, exit_code = run_client(503, {"detail": "unavailable"})
        self.assertEqual(exit_code, 1)
        self.assertEqual(feedback, [])
        self.assertIn("Recommendation failed: 503", output)

    def test_success_sends_one_acceptance(self):
        _, feedback, exit_code = run_client(200, {"recommendation_id": "r-7"})
        self.assertIsNone(exit_code)
        self.assertEqual(len(feedback), 1)
        self.assertEqual(feedback[0]["request_id"], "r-7")
        self.assertEqual(feedback[0]["feedback_type"], "accept")
