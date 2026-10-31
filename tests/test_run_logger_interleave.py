"""分块日志与裸查询交错的流测试，不打开串口。"""
import importlib.util
import os
import unittest

patch = os.environ.get("RUN_LOGGER_PATCH")
if patch:
    spec = importlib.util.spec_from_file_location("patched_run_logger", patch)
    run_logger = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(run_logger)
else:
    import run_logger


class InterleavedQueries(unittest.TestCase):
    def test_queries_inside_every_fragment_preserve_the_whole_log_line(self):
        line = b"@L,1000,42,I,ARM_CTL," + b"123,"*30 + b"0\r\n"
        chunks = [line[i:i+64] for i in range(0, len(line), 64)]
        stream = b"\x04".join(chunks)
        for receive_size in (1, 3, 64, 512):
            with self.subTest(receive_size=receive_size):
                extractor = run_logger.LineExtractor()
                rest, logs = b"", []
                for i in range(0, len(stream), receive_size):
                    data, found = extractor.feed(stream[i:i+receive_size])
                    rest += data
                    logs.extend(found)
                self.assertEqual(rest, b"\x04"*(len(chunks)-1))
                self.assertEqual(logs, [line.decode().strip()])

    def test_all_raw_tasks_pass_through_a_partial_line(self):
        extractor = run_logger.LineExtractor()
        self.assertEqual(extractor.feed(b"@S,1000,1,"), (b"", []))
        self.assertEqual(extractor.feed(bytes(range(1, 6))), (bytes(range(1, 6)), []))
        self.assertEqual(extractor.feed(b"0\r\n"), (b"", ["@S,1000,1,0"]))

    def test_overlong_log_does_not_swallow_queries(self):
        extractor = run_logger.LineExtractor()
        rest, logs = extractor.feed(b"@L," + b"x"*600 + b"\x01\x04\n@S,2\r\n")
        self.assertEqual(rest, b"\x01\x04")
        self.assertEqual(logs, ["@S,2"])


if __name__ == "__main__":
    unittest.main()
