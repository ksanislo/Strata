"""STRATA_TEST_TOGGLE: the engine's SET / TOGGLES lines and their acks, and GET/POST /api/test/toggle (404 unless the
engine said INFO toggle=1)."""
import io
import json
import queue
import threading
import unittest
import urllib.error
import urllib.request
from pathlib import Path
from unittest import mock

from serve.frontend import ChatTemplate
from serve.server import ByteTokenizer, EngineDied, Service, StrataEngine, serve
from serve.test_lifecycle import ResidentEngine


class FakeStdin(io.StringIO):
    """The engine's stdin: each SET / TOGGLES written is answered on the toggle queue as the engine would."""
    def __init__(self, engine, answers):
        super().__init__()
        self.engine, self.answers = engine, list(answers)

    def flush(self):
        if self.answers:
            self.engine._toggles.put(self.answers.pop(0))


def engine(answers, toggle=True):
    e = StrataEngine("missing-executable", [], lazy=True)
    e.proc = mock.Mock()
    e.proc.poll.return_value = None
    e.proc.stdin = FakeStdin(e, answers)
    e.ended = False
    e.info = {"toggle": 1} if toggle else {}
    e.wlock = threading.Lock()
    e._toggles = queue.Queue()
    e._toggle_lock = threading.Lock()
    return e


class EngineLines(unittest.TestCase):
    def test_set_is_acked(self):
        e = engine(["TOGGLE STRATA_MMQ_DIRECT 1 0 req=3\n"])
        out = e.toggle("MMQ_DIRECT", 0)
        self.assertEqual(e.proc.stdin.getvalue(), "SET STRATA_MMQ_DIRECT 0\n")
        self.assertEqual(out, {"name": "STRATA_MMQ_DIRECT", "old": 1, "new": 0, "at": "req=3"})

    def test_skip_words_pass_through(self):
        e = engine(["TOGGLE STRATA_BF16_TC_SKIP 0 7 req=0\n"])
        self.assertEqual(e.toggle("STRATA_BF16_TC_SKIP", "indexer,router,ssm")["new"], 7)
        self.assertEqual(e.proc.stdin.getvalue(), "SET STRATA_BF16_TC_SKIP indexer,router,ssm\n")

    def test_list(self):
        e = engine(["TOGGLE LIST STRATA_MMQ_DIRECT=1 STRATA_MMQ_KTAIL=1 STRATA_GDN_KEYHEAD=-1 req=5\n"])
        self.assertEqual(e.toggle(), {"values": {"STRATA_MMQ_DIRECT": 1, "STRATA_MMQ_KTAIL": 1,
                                                 "STRATA_GDN_KEYHEAD": -1}, "at": "req=5"})
        self.assertEqual(e.proc.stdin.getvalue(), "TOGGLES\n")

    def test_refusals(self):
        e = engine(["TOGGLE ERR STRATA_KQL class b: read inside captured decode graphs\n"])
        with self.assertRaisesRegex(ValueError, "class b"):
            e.toggle("KQL", 0)
        with self.assertRaisesRegex(ValueError, "STRATA_TEST_TOGGLE"):
            engine([], toggle=False).toggle("MMQ_DIRECT", 0)
        with self.assertRaises(ValueError):
            engine([]).toggle("MMQ_DIRECT", True)
        with self.assertRaises(ValueError):
            engine([]).toggle("MMQ_DIRECT", "1 2")

    def test_stale_answer_dropped_timeout_and_end(self):
        e = engine(["TOGGLE STRATA_SELECT_SM75 1 0 req=1\n"])
        e._toggles.put("TOGGLE STRATA_MMQ_KTAIL 0 1 req=0\n")      # a late answer to a timed-out call
        self.assertEqual(e.toggle("SELECT_SM75", 0)["name"], "STRATA_SELECT_SM75")
        e = engine([])
        with self.assertRaises(TimeoutError):
            e.toggle("SELECT_SM75", 1, timeout=0.05)
        with self.assertRaisesRegex(ValueError, "timed out"):      # the load is tainted: no further arms
            e.toggle("SELECT_SM75", 0)
        with self.assertRaises(EngineDied):
            engine([None]).toggle("SELECT_SM75", 1)


class ToggleEngine(ResidentEngine):
    def __init__(self, tok, offered=True):
        super().__init__(tok)
        self.info = {"toggle": 1} if offered else {}
        self.calls = []

    def toggle(self, name=None, value=None, timeout=900.0):
        self.calls.append((name, value))
        if name is None:
            return {"values": {"STRATA_MMQ_DIRECT": 1}, "at": "req=0"}
        if name == "KQL":
            raise ValueError("STRATA_KQL: class b")
        if name == "SLOW":
            raise TimeoutError("no quiet point")
        return {"name": "STRATA_" + name, "old": 1, "new": value, "at": "req=0"}


class Route(unittest.TestCase):
    def start(self, offered=True):
        tok = ByteTokenizer()
        self.engine = ToggleEngine(tok, offered)
        self.svc = Service(self.engine, tok, ChatTemplate(Path(__file__).parent / "chat_template.jinja"))
        self.httpd = serve(self.svc, port=0)
        self.base = f"http://127.0.0.1:{self.httpd.server_address[1]}"

    def tearDown(self):
        self.httpd.shutdown()
        self.httpd.server_close()

    def request(self, path, body=None):
        req = urllib.request.Request(self.base + path, data=json.dumps(body).encode() if body is not None else None,
                                     headers={"Content-Type": "application/json"})
        try:
            response = urllib.request.urlopen(req, timeout=10)
        except urllib.error.HTTPError as error:
            response = error
        with response:
            return response.status, json.loads(response.read().decode())

    def test_set_list_and_errors(self):
        self.start()
        code, body = self.request("/api/test/toggle", {"name": "MMQ_DIRECT", "value": 0})
        self.assertEqual((code, body["new"], body["name"]), (200, 0, "STRATA_MMQ_DIRECT"))
        self.assertEqual(self.request("/api/test/toggle")[1]["values"], {"STRATA_MMQ_DIRECT": 1})
        self.assertEqual(self.request("/api/test/toggle", {"name": "KQL", "value": 0})[0], 400)
        self.assertEqual(self.request("/api/test/toggle", {"name": "SLOW", "value": 0})[0], 504)
        self.assertEqual(self.request("/api/test/toggle", {"value": 0})[0], 400)

    def test_404_without_the_engine_flag(self):
        self.start(offered=False)
        self.assertEqual(self.request("/api/test/toggle", {"name": "MMQ_DIRECT", "value": 0})[0], 404)
        self.assertEqual(self.request("/api/test/toggle")[0], 404)
        self.assertEqual(self.engine.calls, [])


if __name__ == "__main__":
    unittest.main()
