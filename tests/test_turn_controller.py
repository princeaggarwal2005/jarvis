"""Offline unit tests for TurnController, Brain-Dump signaling order, and jarvis_app config."""

import asyncio
import unittest

from app.voice.jarvis_app import (
    ActiveSessionState,
    END_ACTIVITY,
    START_ACTIVITY,
    build_live_config,
    enqueue_control_signal,
    enqueue_outbound_audio,
    outbound_sender,
    parse_args,
)
from app.voice.turn_controller import Mode, TurnController


class _RecordingSession:
    """Records exact ordering of realtime_input calls for offline verification."""

    def __init__(self) -> None:
        self.events: list[tuple[str, object]] = []

    async def send_realtime_input(
        self,
        *,
        audio: object = None,
        activity_start: object = None,
        activity_end: object = None,
    ) -> None:
        if activity_start is not None:
            self.events.append(("activity_start", None))
        if activity_end is not None:
            self.events.append(("activity_end", None))
        if audio is not None:
            self.events.append(("audio", audio.data))


class TurnControllerTests(unittest.TestCase):
    def test_validation_rejects_non_positive_idle_timeout_or_negative_debounce(self) -> None:
        with self.assertRaises(ValueError):
            TurnController(idle_timeout=0)
        with self.assertRaises(ValueError):
            TurnController(debounce_seconds=-0.1)

    def test_alt_j_toggles_between_sleeping_and_normal(self) -> None:
        tc = TurnController(idle_timeout=60.0)
        self.assertEqual(tc.mode, Mode.SLEEPING)

        wake = tc.handle_hotkey("alt+j", now=10.0)
        self.assertEqual(wake.next_mode, Mode.NORMAL)
        self.assertTrue(wake.open_session)
        self.assertFalse(wake.manual_vad)
        self.assertTrue(wake.mic_active)
        self.assertEqual(wake.cue, "wake")

        sleep = tc.handle_hotkey("alt+j", now=15.0)
        self.assertEqual(sleep.next_mode, Mode.SLEEPING)
        self.assertTrue(sleep.close_session)
        self.assertTrue(sleep.drain_speaker)
        self.assertFalse(sleep.mic_active)
        self.assertEqual(sleep.cue, "sleep")

    def test_braindump_full_cycle_and_alt_j_hangup(self) -> None:
        tc = TurnController(idle_timeout=60.0)

        t1 = tc.handle_hotkey("alt+b", now=1.0)
        self.assertEqual(t1.next_mode, Mode.BRAINDUMP_LISTENING)
        self.assertTrue(t1.open_session)
        self.assertTrue(t1.manual_vad)
        self.assertTrue(t1.send_activity_start)
        self.assertTrue(t1.mic_active)
        self.assertEqual(t1.cue, "wake")

        t2 = tc.handle_hotkey("alt+b", now=20.0)
        self.assertEqual(t2.next_mode, Mode.BRAINDUMP_REPLYING)
        self.assertTrue(t2.send_activity_end)
        self.assertFalse(t2.mic_active)
        self.assertEqual(t2.cue, "send")

        t3 = tc.handle_hotkey("alt+b", now=25.0)
        self.assertEqual(t3.next_mode, Mode.BRAINDUMP_LISTENING)
        self.assertTrue(t3.drain_speaker)
        self.assertTrue(t3.send_activity_start)
        self.assertTrue(t3.mic_active)
        self.assertEqual(t3.cue, "wake")

        t4 = tc.handle_hotkey("alt+j", now=30.0)
        self.assertEqual(t4.next_mode, Mode.SLEEPING)
        self.assertTrue(t4.close_session)
        self.assertTrue(t4.drain_speaker)
        self.assertEqual(t4.cue, "sleep")

        # Also verify Alt+J hangs up directly from BRAINDUMP_REPLYING.
        tc.handle_hotkey("alt+b", now=40.0)
        tc.handle_hotkey("alt+b", now=41.0)
        t5 = tc.handle_hotkey("alt+j", now=42.0)
        self.assertEqual(t5.prev_mode, Mode.BRAINDUMP_REPLYING)
        self.assertEqual(t5.next_mode, Mode.SLEEPING)
        self.assertTrue(t5.close_session)

    def test_alt_b_is_explicitly_ignored_in_normal_mode(self) -> None:
        tc = TurnController()
        tc.handle_hotkey("alt+j", now=1.0)
        ignored = tc.handle_hotkey("alt+b", now=2.0)
        self.assertEqual(ignored.next_mode, Mode.NORMAL)
        self.assertFalse(ignored.open_session)
        self.assertFalse(ignored.close_session)
        self.assertIsNone(ignored.cue)

    def test_debounce_ignores_duplicate_hotkey_within_300ms(self) -> None:
        tc = TurnController(debounce_seconds=0.30)
        first = tc.handle_hotkey("alt+j", now=10.00)
        self.assertFalse(first.debounced)
        self.assertEqual(tc.mode, Mode.NORMAL)

        dup = tc.handle_hotkey("alt+j", now=10.20)
        self.assertTrue(dup.debounced)
        self.assertEqual(tc.mode, Mode.NORMAL)

        accepted = tc.handle_hotkey("alt+j", now=10.30)
        self.assertFalse(accepted.debounced)
        self.assertEqual(tc.mode, Mode.SLEEPING)

        # Different hotkey can still cancel immediately without being blocked by prior hotkey.
        tc.handle_hotkey("alt+b", now=20.00)
        hangup = tc.handle_hotkey("alt+j", now=20.05)
        self.assertFalse(hangup.debounced)
        self.assertEqual(tc.mode, Mode.SLEEPING)

    def test_idle_timeout_rules_across_modes(self) -> None:
        tc = TurnController(idle_timeout=60.0)
        self.assertIsNone(tc.check_idle_timeout(now=100.0))

        # NORMAL mode auto-sleeps after 60s of inactivity, reset by activity & paused during reply.
        tc.handle_hotkey("alt+j", now=10.0)
        self.assertIsNone(tc.check_idle_timeout(now=69.9))
        tc.record_activity(now=50.0)
        self.assertIsNone(tc.check_idle_timeout(now=109.9))
        tc.mark_reply_active(True, now=105.0)
        self.assertIsNone(tc.check_idle_timeout(now=200.0))
        tc.mark_reply_active(False, now=200.0)
        timed_out = tc.check_idle_timeout(now=260.0)
        self.assertIsNotNone(timed_out)
        assert timed_out is not None
        self.assertEqual(timed_out.next_mode, Mode.SLEEPING)
        self.assertTrue(timed_out.close_session)

        # BRAINDUMP_LISTENING never auto-sleeps during long thinking pauses.
        tc.handle_hotkey("alt+b", now=300.0)
        self.assertIsNone(tc.check_idle_timeout(now=1000.0))

        # BRAINDUMP_REPLYING auto-sleeps after reply completes and stays idle for 60s.
        tc.handle_hotkey("alt+b", now=1005.0)
        tc.mark_reply_active(True, now=1006.0)
        self.assertIsNone(tc.check_idle_timeout(now=1100.0))
        tc.mark_reply_active(False, now=1100.0)
        self.assertIsNone(tc.check_idle_timeout(now=1159.9))
        bd_sleep = tc.check_idle_timeout(now=1160.0)
        self.assertIsNotNone(bd_sleep)
        assert bd_sleep is not None
        self.assertEqual(bd_sleep.next_mode, Mode.SLEEPING)


class JarvisAppHelpersTests(unittest.TestCase):
    def test_build_live_config_toggles_manual_vad(self) -> None:
        normal = build_live_config(manual_vad=False)
        self.assertIsNone(normal.realtime_input_config)

        braindump = build_live_config(manual_vad=True)
        self.assertIsNotNone(braindump.realtime_input_config)
        assert braindump.realtime_input_config is not None
        assert braindump.realtime_input_config.automatic_activity_detection is not None
        self.assertTrue(braindump.realtime_input_config.automatic_activity_detection.disabled)

    def test_parse_args_defaults_and_validation(self) -> None:
        defaults = parse_args([])
        self.assertIsNone(defaults.input_device)
        self.assertIsNone(defaults.output_device)
        self.assertEqual(defaults.idle_timeout, 60.0)

        custom = parse_args(["--input-device", "2", "--output-device", "4", "--idle-timeout", "90"])
        self.assertEqual(custom.input_device, 2)
        self.assertEqual(custom.output_device, 4)
        self.assertEqual(custom.idle_timeout, 90.0)

        with self.assertRaises(SystemExit):
            parse_args(["--idle-timeout", "0"])


class OutboundOrderingTests(unittest.IsolatedAsyncioTestCase):
    async def test_tail_chunks_flush_before_activity_end_and_start_precedes_new_audio(self) -> None:
        state = ActiveSessionState(mic_enabled=True)
        session = _RecordingSession()

        self.assertFalse(enqueue_outbound_audio(state, b"chunk1", max_audio=2))
        self.assertFalse(enqueue_outbound_audio(state, b"chunk2", max_audio=2))
        self.assertTrue(enqueue_outbound_audio(state, b"chunk3", max_audio=2))  # drops chunk1

        state.mic_enabled = False
        self.assertFalse(enqueue_outbound_audio(state, b"ignored_after_stop", max_audio=2))
        enqueue_control_signal(state, END_ACTIVITY)

        enqueue_control_signal(state, START_ACTIVITY)
        state.mic_enabled = True
        self.assertFalse(enqueue_outbound_audio(state, b"chunk4", max_audio=2))

        sender_task = asyncio.create_task(outbound_sender(session, state))
        while not state.outbound_queue.empty():
            await asyncio.sleep(0)
        await asyncio.sleep(0)
        sender_task.cancel()
        try:
            await sender_task
        except asyncio.CancelledError:
            pass

        self.assertEqual(
            session.events,
            [
                ("audio", b"chunk2"),
                ("audio", b"chunk3"),
                ("activity_end", None),
                ("activity_start", None),
                ("audio", b"chunk4"),
            ],
        )


if __name__ == "__main__":
    unittest.main()
