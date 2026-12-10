import contextlib
import io
import json
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from scripts import regen_responses


class _Handler(BaseHTTPRequestHandler):
    """Minimal OpenAI-compatible mock that answers with the prompt it got.

    Every user prompt is recorded, so tests can check which samples were
    actually sent.
    """

    requests = []

    def do_POST(self):
        length = int(self.headers.get("Content-Length", 0))
        body = json.loads(self.rfile.read(length))
        last_user = next(m for m in reversed(body["messages"]) if m["role"] == "user")
        _Handler.requests.append(last_user["content"])
        payload = {
            "id": "chatcmpl-1",
            "object": "chat.completion",
            "created": 0,
            "model": body.get("model", "default"),
            "choices": [
                {
                    "index": 0,
                    "finish_reason": "stop",
                    "message": {
                        "role": "assistant",
                        "content": f"answer to {last_user['content']}",
                    },
                }
            ],
            "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
        }
        data = json.dumps(payload).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, *args):
        pass


def _lines(rows):
    return "".join(json.dumps(row) + "\n" for row in rows).encode()


class TestDoneIds(unittest.TestCase):
    # The test classes take the script under test from MODULE, so the
    # multimodal regenerator reuses them by subclassing.
    MODULE = regen_responses

    def setUp(self):
        self.tmp = TemporaryDirectory()
        self.path = Path(self.tmp.name) / "out.jsonl"

    def tearDown(self):
        self.tmp.cleanup()

    def test_missing_or_empty_file(self):
        self.assertEqual(set(), self.MODULE._done_ids(str(self.path)))
        self.path.write_bytes(b"")
        self.assertEqual(set(), self.MODULE._done_ids(str(self.path)))
        self.assertEqual(b"", self.path.read_bytes())

    def test_reads_ids_and_skips_blank_lines(self):
        self.path.write_bytes(b'\n{"id": "a"}\n\n{"id": "b", "x": 1}\n')
        self.assertEqual({"a", "b"}, self.MODULE._done_ids(str(self.path)))

    def test_trims_a_torn_last_line(self):
        self.path.write_bytes(b'{"id": "a"}\n{"id": "b", "convers')
        self.assertEqual({"a"}, self.MODULE._done_ids(str(self.path)))
        self.assertEqual(b'{"id": "a"}\n', self.path.read_bytes())

    def test_terminates_a_complete_last_line(self):
        self.path.write_bytes(b'{"id": "a"}\n{"id": "b"}')
        self.assertEqual({"a", "b"}, self.MODULE._done_ids(str(self.path)))
        self.assertEqual(b'{"id": "a"}\n{"id": "b"}\n', self.path.read_bytes())

    def test_invalid_complete_line_is_an_error(self):
        self.path.write_bytes(b'{"id": "a"}\nnot json\n{"id": "b"}\n')
        with self.assertRaisesRegex(ValueError, r"out.jsonl:2: invalid JSON"):
            self.MODULE._done_ids(str(self.path))

    def test_row_without_string_id_is_an_error(self):
        for row in ({"idx": 1}, {"id": 7}, {"id": None}, {"id": ""}, [1, 2]):
            self.path.write_bytes(_lines([{"id": "a"}, row]))
            with self.assertRaisesRegex(ValueError, r"out.jsonl:2: id must be"):
                self.MODULE._done_ids(str(self.path))


class TestResume(unittest.TestCase):
    MODULE = regen_responses
    EXTRA_ARGV = []  # script-specific flags, e.g. --image-dir

    @classmethod
    def setUpClass(cls):
        cls.server = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
        cls.url = f"http://127.0.0.1:{cls.server.server_address[1]}/v1"
        threading.Thread(target=cls.server.serve_forever, daemon=True).start()

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()

    def setUp(self):
        _Handler.requests = []
        self.tmp = TemporaryDirectory()
        self.base = Path(self.tmp.name)
        self.n = 10
        self.samples = [
            {
                "id": f"s{i}",
                "conversations": [
                    {"role": "user", "content": f"q{i}"},
                    {"role": "assistant", "content": ""},
                ],
            }
            for i in range(self.n)
        ]
        self.input = self.base / "in.jsonl"
        self.out = self.base / "out" / "in_regen.jsonl"
        self.err = self.base / "out" / "in_regen_error.jsonl"
        self._write_input(self.samples)

    def tearDown(self):
        self.tmp.cleanup()

    def _write_input(self, samples):
        self.input.write_bytes(_lines(samples))

    def _done(self, sample_id):
        return {
            "id": sample_id,
            "conversations": [
                {"role": "user", "content": f"q{sample_id[1:]}"},
                {"role": "assistant", "content": f"answer to q{sample_id[1:]}"},
            ],
            "status": "success",
        }

    def _rows(self, path):
        return [json.loads(line) for line in path.read_bytes().splitlines() if line.strip()]

    def _asked(self):
        return sorted(int(q[1:]) for q in _Handler.requests if q.startswith("q"))

    def _main(self, *extra):
        argv = [
            "regen_responses.py",
            "--input", str(self.input),
            "--output-dir", str(self.base / "out"),
            "--vllm-url", self.url,
            "--num-workers", "4",
            *self.EXTRA_ARGV,
            *extra,
        ]
        stdout = io.StringIO()
        with patch("sys.argv", argv), contextlib.redirect_stdout(stdout):
            self.MODULE.main()
        return stdout.getvalue()

    def test_skips_by_id_not_by_line_count(self):
        # A killed run left s3, s0, s9 (completion order) and an error for s5.
        # Skipping the first 4 input rows instead would lose s1, s2 and redo s9.
        self.out.parent.mkdir()
        self.out.write_bytes(_lines([self._done(i) for i in ("s3", "s0", "s9")]))
        self.err.write_bytes(_lines([dict(self.samples[5], status="error", error="boom")]))

        self._main("--resume")

        self.assertEqual([1, 2, 4, 6, 7, 8], self._asked())
        self.assertEqual(["s3", "s0", "s9"], [r["id"] for r in self._rows(self.out)][:3])
        self.assertCountEqual(
            [f"s{i}" for i in range(self.n) if i != 5], [r["id"] for r in self._rows(self.out)]
        )
        self.assertEqual(["s5"], [r["id"] for r in self._rows(self.err)])
        self.assertTrue(all(r["status"] == "success" for r in self._rows(self.out)))

    def test_without_resume_the_output_is_rewritten(self):
        self.out.parent.mkdir()
        self.out.write_bytes(_lines([self._done("s3")]))
        self._main()
        self.assertEqual(list(range(self.n)), self._asked())
        self.assertCountEqual(
            [f"s{i}" for i in range(self.n)], [r["id"] for r in self._rows(self.out)]
        )

    def test_fresh_resume(self):
        self._main("--resume")
        self.assertEqual(list(range(self.n)), self._asked())

    def test_nothing_left_makes_no_request(self):
        self.out.parent.mkdir()
        self.out.write_bytes(_lines([self._done(f"s{i}") for i in reversed(range(self.n))]))
        text = self._main("--resume")
        self.assertEqual([], _Handler.requests)
        self.assertIn("All samples already processed", text)
        self.assertEqual(
            _lines([self._done(f"s{i}") for i in reversed(range(self.n))]),
            self.out.read_bytes(),
        )

    def test_trims_a_torn_last_line(self):
        self.out.parent.mkdir()
        self.out.write_bytes(_lines([self._done("s3")]) + b'{"id": "s0", "convers')

        text = self._main("--resume")

        self.assertIn("dropping torn last line", text)
        self.assertEqual([i for i in range(self.n) if i != 3], self._asked())
        self.assertCountEqual(
            [f"s{i}" for i in range(self.n)], [r["id"] for r in self._rows(self.out)]
        )

    def test_warns_about_ids_that_are_not_in_the_input(self):
        self.out.parent.mkdir()
        self.out.write_bytes(_lines([self._done("s1"), self._done("from-another-run")]))
        text = self._main("--resume")
        self.assertIn("1 ids in the output/error files are not in this input", text)
        self.assertIn("skipping 1 already-processed samples", text)
        self.assertEqual([i for i in range(self.n) if i != 1], self._asked())

    def test_refuses_samples_without_an_id(self):
        del self.samples[3]["id"]
        self._write_input(self.samples)
        with self.assertRaisesRegex(ValueError, "non-empty string 'id'"):
            self._main("--resume")
        self.assertEqual([], _Handler.requests)

    def test_refuses_duplicate_ids(self):
        self.samples[7]["id"] = "s2"
        self._write_input(self.samples)
        with self.assertRaisesRegex(
            ValueError, r"unique ids; duplicated ids \(first of 1\): 's2' appears 2 times"
        ):
            self._main("--resume")
        self.assertEqual([], _Handler.requests)

    def test_refuses_duplicate_ids_lists_one_per_duplicated_id(self):
        self.samples[7]["id"] = "s2"
        self.samples[9]["id"] = "s4"
        self._write_input(self.samples)
        with self.assertRaisesRegex(ValueError, r"first of 2\): 's2' appears 2 times"):
            self._main("--resume")


class TestSharedClient(unittest.TestCase):
    # The multimodal regenerator runs this too by subclassing (see
    # test_regen_responses_mm.py).
    MODULE = regen_responses
    EXTRA_ARGV = []
    @classmethod
    def setUpClass(cls):
        cls.server = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
        cls.url = f"http://127.0.0.1:{cls.server.server_address[1]}/v1"
        threading.Thread(target=cls.server.serve_forever, daemon=True).start()

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()

    def test_one_client_for_the_whole_run(self):
        # A client per sample kept a pooled connection open per sample until
        # the cyclic GC released it; long runs ran out of file descriptors.
        n = 40
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        base = Path(tmp.name)
        samples = [
            {
                "id": f"s{i}",
                "conversations": [
                    {"role": "user", "content": f"q{i}"},
                    {"role": "assistant", "content": ""},
                ],
            }
            for i in range(n)
        ]
        (base / "in.jsonl").write_bytes(_lines(samples))
        argv = [
            "regen_responses.py",
            "--input", str(base / "in.jsonl"),
            "--output-dir", str(base / "out"),
            "--vllm-url", self.url,
            "--num-workers", "4",
            *self.EXTRA_ARGV,
        ]

        with patch.object(self.MODULE, "OpenAI", wraps=self.MODULE.OpenAI) as spy:
            with patch("sys.argv", argv), contextlib.redirect_stdout(io.StringIO()):
                self.MODULE.main()

        self.assertEqual(1, spy.call_count)
        out = base / "out" / "in_regen.jsonl"
        rows = [json.loads(line) for line in out.read_bytes().splitlines()]
        self.assertCountEqual([f"s{i}" for i in range(n)], [r["id"] for r in rows])
        self.assertEqual(b"", (base / "out" / "in_regen_error.jsonl").read_bytes())


if __name__ == "__main__":
    unittest.main()
