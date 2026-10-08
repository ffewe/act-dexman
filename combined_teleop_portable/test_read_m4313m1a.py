import unittest
import threading
import time

from read_m4313m1a import (
    FRAME_HEADER,
    FrameParser,
    M4313M1AReader,
    crc8,
    decode_frame,
)


def make_frame(values):
    widths = (14, 14, 14, 10, 10, 10)
    packed = 0
    for value, width in zip(values, widths):
        magnitude = round(abs(value) * 10)
        raw = magnitude | ((1 << (width - 1)) if value < 0 else 0)
        packed = (packed << width) | raw
    data = packed.to_bytes(9, byteorder="big")
    return FRAME_HEADER + data + bytes((crc8(data),))


class ProtocolTests(unittest.TestCase):
    def test_crc_reference_vector(self):
        self.assertEqual(crc8(b"123456789"), 0xA1)

    def test_decode_sign_magnitude_fields(self):
        expected = (106.6, -106.6, 0.0, 12.3, -12.3, 0.0)
        self.assertEqual(decode_frame(make_frame(expected)), expected)

    def test_parser_resynchronizes_and_handles_chunks(self):
        first = make_frame((1.0, 2.0, 3.0, 4.0, 5.0, 6.0))
        corrupt = bytearray(make_frame((7.0, 8.0, 9.0, 1.0, 2.0, 3.0)))
        corrupt[-1] ^= 0xFF
        second = make_frame((-1.0, -2.0, -3.0, -4.0, -5.0, -6.0))
        parser = FrameParser()

        frames = parser.feed(b"noise" + first[:4])
        frames += parser.feed(first[4:] + corrupt + second)

        self.assertEqual(frames, [first, second])
        self.assertEqual(parser.crc_errors, 1)


class ReaderTests(unittest.TestCase):
    def test_reader_retains_latest_fresh_frame(self):
        expected = (1.0, -2.0, 3.0, -4.0, 5.0, -6.0)
        chunks = [make_frame(expected)[:5], make_frame(expected)[5:]]

        class FakeSerial:
            def __init__(self, **kwargs):
                self.closed = False

            @property
            def in_waiting(self):
                return len(chunks[0]) if chunks else 0

            def reset_input_buffer(self):
                pass

            def read(self, size):
                if chunks:
                    return chunks.pop(0)
                time.sleep(0.001)
                return b""

            def close(self):
                self.closed = True

        stop_event = threading.Event()
        reader = M4313M1AReader(
            "FAKE", 230400, stop_event, serial_factory=FakeSerial
        )
        reader.start()
        deadline = time.monotonic() + 0.2
        while reader.snapshot() is None and time.monotonic() < deadline:
            time.sleep(0.001)

        self.assertEqual(reader.snapshot(), list(expected))
        stop_event.set()
        reader.stop()


if __name__ == "__main__":
    unittest.main()
