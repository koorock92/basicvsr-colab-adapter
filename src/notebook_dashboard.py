"""RRN-style persistent Colab display; the trainer remains a subprocess.

Reuses the existing RRN notebook's display_id/update and progress-bar approach.
Reads flushed JSONL for every optimizer update; stdout stays in a local tmp log.
"""

from collections import deque
from html import escape
import json
import math
from pathlib import Path
import queue
import signal
import subprocess
import threading
import time


def duration(value):
    if value is None or not math.isfinite(value):
        return "--"
    value = max(0, int(value))
    hours, rest = divmod(value, 3600)
    minutes, seconds = divmod(rest, 60)
    return f"{hours:02d}:{minutes:02d}:{seconds:02d}"


def metric(value, digits=4):
    return (
        f"{value:.{digits}f}"
        if isinstance(value, (int, float)) and math.isfinite(value)
        else "--"
    )


class Dashboard:
    def __init__(self):
        self.update = 0
        self.start_update = None
        self.target = 0
        self.total = 300000
        self.cursor = (1, 0, 0)
        self.loss = self.lr = None
        self.psnr = self.ssim = self.best_psnr = self.best_ssim = None
        self.validation_update = None
        self.checkpoint = 0
        self.recent = deque(maxlen=20)
        self.stage = ""
        self.precision = "FP32"
        self.event = "Starting trainer"

    def record(self, row):
        if row.get("event") == "train" or "loss" in row:
            self.update, self.loss, self.lr = row["update"], row["loss"], row["lr"]
            self.cursor = row.get("cursor", self.cursor)
            # 續訓的 ETA 只使用本次啟動後的速度，避免混入舊 microbatch 紀錄。
            if self.start_update is None or row["update"] > self.start_update:
                self.recent.append(row["seconds"])
        elif row.get("event") == "validation":
            self.psnr, self.ssim = row["psnr"], row["ssim"]
            self.validation_update = row["update"]
            self.best_psnr = max(
                self.best_psnr if self.best_psnr is not None else -math.inf, self.psnr
            )
            self.best_ssim = max(
                self.best_ssim if self.best_ssim is not None else -math.inf, self.ssim
            )

    def line(self, line):
        # tqdm 可能與存檔訊息出現在同一行，仍要更新面板的存檔步數。
        checkpoint_marker = line.find("CHECKPOINT update=")
        if checkpoint_marker >= 0:
            line = line[checkpoint_marker:]
        if line.startswith("RUN_START "):
            data = json.loads(line[len("RUN_START ") :])
            self.update, self.target, self.total = (
                data["update"],
                data["target"],
                data["total_updates"],
            )
            self.start_update = self.update
            self.precision = data.get("precision", "fp32").upper()
            self.recent.clear()
            self.checkpoint = data.get("checkpoint", 0)
            self.best_psnr, self.best_ssim = data.get("best_psnr"), data.get(
                "best_ssim"
            )
            self.psnr, self.ssim = None, None
            self.validation_update = None
            if data.get("last_validation"):
                self.record(data["last_validation"])
        elif line.startswith("CHECKPOINT "):
            fields = dict(t.split("=", 1) for t in line.split()[1:] if "=" in t)
            self.checkpoint = int(fields["update"])
            self.event = f"Checkpoint saved to Drive at update {self.checkpoint:,}"
        elif line.startswith("STAGING "):
            self.stage = line
        elif line.startswith("CACHE_READY "):
            self.stage = line
        elif line.startswith("VALIDATION_SEQUENCE"):
            self.event = line

    def html(self, color="#22c55e"):
        mean = sum(self.recent) / len(self.recent) if self.recent else None
        percent = min(100, 100 * self.update / max(self.target, 1))
        eta = duration(
            mean * max(self.target - self.update, 0) if mean is not None else None
        )
        full_eta = duration(
            mean * max(self.total - self.update, 0) if mean is not None else None
        )
        label = (
            f"Vid4 validation @ {self.validation_update:,}"
            if self.validation_update is not None
            else "Awaiting first Vid4 validation"
        )
        return f"""<div style="font-family:ui-monospace,Consolas,monospace;padding:16px;background:#111827;color:#e5e7eb;border-radius:10px;line-height:1.65">
<b>BasicVSR BI×4 · {self.precision} · Epoch {self.cursor[0]} · Shard {self.cursor[1]+1}/8 · Update {self.update:,}</b>
<div>PSNR: <b style="color:#60a5fa">{metric(self.psnr)}</b> · Best PSNR: <b style="color:#a78bfa">{metric(self.best_psnr)}</b></div>
<div>SSIM: <b style="color:#60a5fa">{metric(self.ssim,5)}</b> · Best SSIM: <b style="color:#a78bfa">{metric(self.best_ssim,5)}</b></div>
<div style="color:#9ca3af">{label}</div>
<div>Loss {metric(self.loss,6)} · LR {metric(self.lr,8)}</div>
<div style="height:14px;background:#374151;border-radius:7px;margin:9px 0"><div style="height:14px;width:{percent:.2f}%;background:{color};border-radius:7px"></div></div>
<div>{self.update:,}/{self.target:,} ({percent:.1f}%) · {metric(mean,2)} s/update · Session ETA {eta}</div>
<div>Full schedule {self.update:,}/{self.total:,} · Estimated remaining {full_eta}</div>
<div style="color:#9ca3af">ETA excludes future validation/checkpoint overhead; early estimates are provisional.</div>
<div>Checkpoint update {self.checkpoint:,} · last.pt / best_psnr.pt / best_ssim.pt</div>
<div style="color:#fbbf24;font-size:12px">{escape(self.stage)}</div>
<div style="color:#9ca3af;font-size:12px">{escape(self.event)}</div></div>"""


def run_dashboard(command, output):
    from IPython.display import HTML, display

    output = Path(output)
    ui = Dashboard()
    log = output / "metrics.jsonl"
    offset = 0
    pending = ""
    lines = queue.Queue()
    status = display(HTML(ui.html()), display_id=True)
    temporary = Path("/content/tmp")
    temporary.mkdir(exist_ok=True)
    console = temporary / f"{output.name}_console_{time.time_ns()}.log"
    process = subprocess.Popen(
        list(map(str, command)),
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )

    def capture():
        with console.open("w", encoding="utf-8") as raw:
            for line in process.stdout:
                raw.write(line)
                raw.flush()
                lines.put(line.strip())

    reader = threading.Thread(target=capture, daemon=True)
    reader.start()

    def refresh():
        nonlocal offset, pending
        # 先處理啟動／存檔事件，再讀取每一步已寫入的數值。
        while not lines.empty():
            ui.line(lines.get_nowait())
        if log.exists() and ui.target:
            with log.open(encoding="utf-8") as stream:
                stream.seek(offset)
                pending += stream.read()
                offset = stream.tell()
            complete = pending.split("\n")
            pending = complete.pop()
            for row in complete:
                if row.strip():
                    ui.record(json.loads(row))
        status.update(HTML(ui.html()))

    try:
        while process.poll() is None:
            refresh()
            time.sleep(1)
    except KeyboardInterrupt:
        process.send_signal(signal.SIGINT)
        ui.event = (
            "Saving at the next optimizer boundary; GPU session remains connected."
        )
        while process.poll() is None:
            refresh()
            time.sleep(1)
    finally:
        reader.join(timeout=5)
        refresh()
    code = process.wait()
    ui.event = (
        "Training segment finished; checkpoint saved. GPU session remains connected."
        if code == 0
        else f"Trainer exited {code}; inspect {console}"
    )
    status.update(HTML(ui.html("#2e7d32" if code == 0 else "#d32f2f")))
    print("CONSOLE_LOG", console)
    if code:
        raise RuntimeError(f"Trainer exited {code}; inspect {console}")
