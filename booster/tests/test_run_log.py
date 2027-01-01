"""booster_deploy's run log: every run on the robot leaves run.json and console.log.

    PYTHONPATH=booster <python> -m unittest booster.tests.test_run_log
"""

import json
import os
import subprocess
import sys
import tempfile
import unittest
import unittest.mock
from pathlib import Path

DEPLOY = Path(__file__).resolve().parents[1] / "booster_deploy"

# A stand-in for a run: prints from this process and from a child, then ends as asked.
RUN = """
import os, subprocess, sys
sys.path.insert(0, {deploy!r})
from booster_deploy.utils import run_log
log = run_log.start("k1_test", sys.argv, "a note")
ended = "ok"
try:
    print("[kick] #1: ball at x=0.64 m")
    print("to stderr", file=sys.stderr)
    subprocess.run([sys.executable, "-c", "print('from the policy process')"], check=True)
    if {fail!r}:
        raise RuntimeError("motor fault")
except BaseException as e:
    ended = f"{{type(e).__name__}}: {{e}}"
finally:
    log.finish(ended)
print("after the log")
"""


@unittest.skipUnless((DEPLOY / "booster_deploy" / "utils" / "run_log.py").is_file(), "booster_deploy not checked out")
class RunLogTest(unittest.TestCase):
    def run_once(self, fail: bool, root: Path):
        env = dict(os.environ, K1_RUN_LOG_DIR=str(root))
        out = subprocess.run([sys.executable, "-c", RUN.format(deploy=str(DEPLOY), fail=fail)],
                             capture_output=True, text=True, env=env, cwd=DEPLOY, timeout=60)
        self.assertEqual(out.returncode, 0, out.stderr)
        (run,) = list(root.iterdir())
        return out, run, json.loads((run / "run.json").read_text()), (run / "console.log").read_text()

    def test_a_run_leaves_what_ran_and_what_it_printed(self):
        with tempfile.TemporaryDirectory() as tmp:
            out, run, meta, console = self.run_once(False, Path(tmp))
            self.assertTrue(run.name.endswith("_k1_test"))
            self.assertEqual((meta["task"], meta["note"], meta["ended"]), ("k1_test", "a note", "ok"))
            self.assertIsNotNone(meta["end"])
            self.assertIsNotNone(meta["version"])
            for line in ("[kick] #1: ball at x=0.64 m", "to stderr", "from the policy process"):
                self.assertIn(line, console)
                self.assertIn(line, out.stdout)  # the terminal still shows it
            self.assertNotIn("after the log", console)
            self.assertIn("after the log", out.stdout)

    def test_a_failed_run_says_how_it_ended(self):
        with tempfile.TemporaryDirectory() as tmp:
            _, _, meta, console = self.run_once(True, Path(tmp))
            self.assertEqual(meta["ended"], "RuntimeError: motor fault")
            self.assertIn("RuntimeError: motor fault", console)

    def test_a_fall_is_recorded_as_a_fall(self):
        for printed, ended in (("Falling detected, stopping policy for safety.", "safety stop: fell"),
                               ("ERROR Safety stop: no /low_state for 1.02 s", "safety stop: no /low_state for 1.02 s")):
            with tempfile.TemporaryDirectory() as tmp:
                code = (f"import sys, time; sys.path.insert(0, {str(DEPLOY)!r})\n"
                        "from booster_deploy.utils import run_log\n"
                        "log = run_log.start('k1_test', sys.argv)\n"
                        f"print({printed!r}, flush=True); time.sleep(0.3)\n"
                        "log.finish('safety stop')\n")
                env = dict(os.environ, K1_RUN_LOG_DIR=tmp)
                out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=env, timeout=60)
                self.assertEqual(out.returncode, 0, out.stderr)
                (run,) = list(Path(tmp).iterdir())
                self.assertEqual(json.loads((run / "run.json").read_text())["ended"], ended)

    def test_no_log_dir_does_not_stop_the_run(self):
        with tempfile.TemporaryDirectory() as tmp:
            blocked = Path(tmp) / "file"
            blocked.write_text("")
            sys.path.insert(0, str(DEPLOY))
            try:
                from booster_deploy.utils import run_log
                with unittest.mock.patch.dict(os.environ, K1_RUN_LOG_DIR=str(blocked)):
                    self.assertIsNone(run_log.start("k1_test", ["deploy.py"]))
            finally:
                sys.path.remove(str(DEPLOY))


if __name__ == "__main__":
    unittest.main()
