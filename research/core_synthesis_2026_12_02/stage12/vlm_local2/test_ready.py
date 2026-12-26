"""Cold start of a local server can reset TCP before returning any HTTP response."""
import unittest
from unittest.mock import Mock
import ready


class ReadyTests(unittest.TestCase):
    def test_reset_then_loading_then_ready(self):
        probe = Mock(side_effect=[ConnectionResetError(), ConnectionRefusedError(), None, b"ok"])
        active = Mock(return_value=True)
        wait = Mock()
        self.assertEqual(ready.await_server(probe,active,wait), b"ok")
        self.assertEqual(wait.call_count,3)

    def test_dead_container(self):
        probe = Mock(return_value=b"unrelated service")
        with self.assertRaises(RuntimeError):
            ready.await_server(probe,lambda:False,Mock())
        probe.assert_not_called()

    def test_wrong_model(self):
        with self.assertRaises(ValueError):
            ready.validate(b'{"data":[{"id":"different"}]}')
        ready.validate(b'{"data":[{"id":"qwen4-35b-a3b-fp8"}]}')

    def test_timeout(self):
        with self.assertRaises(TimeoutError):
            ready.await_server(Mock(),lambda:True,Mock(),timeout=0)


if __name__=="__main__":
    unittest.main()
