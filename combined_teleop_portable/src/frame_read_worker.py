from proto_util import message_frame_pb2 as frame
import queue
import threading


class frame_read_worker:
    def __init__(self, sock, stop_event=None, verbose=True):
        self.sock = sock
        self.frame_queue = queue.Queue()
        self.stop_event = stop_event or threading.Event()
        self.verbose = verbose
        # self.client_mes = client_message()  # TODO

    def stop(self):
        self.stop_event.set()

    def _read_exact(self, size):
        data = bytearray()
        while len(data) < size and not self.stop_event.is_set():
            chunk = self.sock.recv(size - len(data))
            if not chunk:
                raise ConnectionAbortedError("Socket closed while reading frame")
            data.extend(chunk)
        if len(data) < size:
            raise ConnectionAbortedError("Frame reader stopped during socket read")
        return bytes(data)

    def _is_socket_closed_error(self, err):
        winerror = getattr(err, "winerror", None)
        errno = getattr(err, "errno", None)
        return winerror in {10038, 10053, 10054, 10058} or errno in {9, 54, 57, 104, 107}

    def read_payload_to_frame(self):
        bytes_to_read = self._read_exact(4)
        bytes_length = int.from_bytes(bytes_to_read, "little")
        message = self._read_exact(bytes_length)
        new_frame = frame.Frame()
        new_frame.ParseFromString(message)
        return new_frame

    def worker(self):
        while not self.stop_event.is_set():
            try:
                new_frame = self.read_payload_to_frame()
                self.frame_queue.put(new_frame)  # put it into a queue for use
                if self.verbose:
                    print(new_frame)
            except ConnectionAbortedError as e:
                if not self.stop_event.is_set() and self.verbose:
                    print("Frame reader stopped:", e)
                break
            except OSError as e:
                if self.stop_event.is_set() or self._is_socket_closed_error(e):
                    break
                if self.verbose:
                    print("Exception", e)
            except Exception as e:
                if self.stop_event.is_set():
                    break
                if self.verbose:
                    print("Exception", e)
