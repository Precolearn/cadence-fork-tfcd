"""Used only inside the throw-away QEMU initramfs built by power.py."""

import os
import signal
from pathlib import Path

from journal import initialize, journal


def main():
    if os.getpid() != 1 or "tfcd_disposable=1" not in Path("/proc/cmdline").read_text().split():
        raise RuntimeError("refuse outside disposable guest")
    root = Path("/disk/test")
    if not root.exists():
        initialize(root)
    boot = Path("/proc/sys/kernel/random/boot_id").read_text().strip()
    # The mailbox is an unmounted, separate, test-only raw block device.
    while True:
        with journal(root) as j:
            raw = j.current.encode()
            with open("/dev/vdb", "r+b", buffering=0) as buf:
                if buf.write(raw) != len(raw):
                    raise RuntimeError("short return")
                os.fsync(buf.fileno())
        print("TFCD READY", boot, len(raw), flush=True)
        method, phase, tick, reserve, n = input().split()
        with open("/dev/vdb", "rb", buffering=0) as buf:
            # Invalidate pages cached by the guest before reading the host's next input.
            import fcntl

            fcntl.ioctl(buf, 0x1261)  # BLKFLSBUF on the disposable mailbox only
            data = buf.read(int(n))

        def cut(point, phase=phase, method=method):
            if point == phase:
                if method == "kill":
                    os.kill(os.getpid(), signal.SIGKILL)
                print("TFCD CUT", point, flush=True)
                while True:
                    signal.pause()

        if method == "kill":
            pid = os.fork()
            if pid:
                if os.waitpid(pid, 0)[1] != signal.SIGKILL:
                    raise RuntimeError("child survived")
                continue
        with journal(root) as j:
            j.publish(int(tick), data, reserve=int(reserve), hook=cut)
        if method != "sync":
            raise RuntimeError("missing crash point")


if __name__ == "__main__":
    main()
