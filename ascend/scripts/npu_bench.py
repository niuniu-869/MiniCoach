# -*- coding: utf-8 -*-
"""在昇腾 NPU 上跑 MiniCoach 的 208 题评测集。

推理后端是赛事指定的 llama.cpp-omni（CANN 后端，910B3 单卡）。
llama-mtmd-cli 的交互模式下模型只加载一次，`/clear` 会自动重新注入
`-sys` 里的人设卡，所以 208 题共用同一份 system、同一个进程、同一份显存。

题面、人设卡、帧序列全部来自与 GPU 侧完全相同的评测集文件，
其 SHA-256 写进每一行结果——事后能和 GPU 侧严格对照，哈希不一致就拒绝比较。
"""
import argparse, hashlib, json, os, pathlib, re, subprocess, sys, threading, time
from queue import Queue, Empty

ROOT = pathlib.Path("/workspace/minicoach")
BIN = ROOT / "llama.cpp-omni/build/bin"
M = pathlib.Path("/workspace/shared_assets/models/OpenBMB/MiniCPM-o-4_5-gguf")


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


class Cli:
    """把 llama-mtmd-cli 的交互模式当成一个常驻推理进程来用。"""

    def __init__(self, sys_prompt, lora=None, n_predict=64, log=None, model=None):
        env = dict(os.environ)
        env["LD_LIBRARY_PATH"] = f"{BIN}:" + env.get("LD_LIBRARY_PATH", "")
        cmd = [str(BIN / "llama-mtmd-cli"),
               "-m", str(model or (M / "MiniCPM-o-4_5-F16.gguf")),
               "--mmproj", str(M / "vision/MiniCPM-o-4_5-vision-F16.gguf"),
               "-ngl", "99", "-c", "16384", "-fa", "off",
               "--temp", "0", "--top-k", "1", "--seed", "0",
               # 模板必须和 GPU 侧逐字一致，否则比较的不是同一件事
               "--jinja", "--chat-template",
               pathlib.Path("/workspace/minicoach/minicoach.jinja").read_text(),
               "-n", str(n_predict), "-sys", sys_prompt]
        if lora:
            cmd += ["--lora", str(lora)]
        self.errf = open(log or "/dev/null", "w")
        self.p = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                  stderr=self.errf, env=env, bufsize=0)
        self.q = Queue()
        threading.Thread(target=self._pump, daemon=True).start()

    def _pump(self):
        while True:
            b = self.p.stdout.read(1)
            if not b:
                self.q.put(None); return
            self.q.put(b)

    def read_until_prompt(self, timeout=900):
        """读到下一个 `> ` 提示符为止，返回中间的全部 stdout。"""
        buf = b""
        end = time.time() + timeout
        while time.time() < end:
            try:
                b = self.q.get(timeout=1.0)
            except Empty:
                continue
            if b is None:
                raise RuntimeError("推理进程提前退出:\n" + buf.decode("utf-8", "replace"))
            buf += b
            if buf.endswith(b"\n> "):
                return buf[:-3].decode("utf-8", "replace")
        raise TimeoutError(buf.decode("utf-8", "replace"))

    def send(self, line):
        self.p.stdin.write((line + "\n").encode())
        self.p.stdin.flush()

    def ask(self, frames, text):
        self.send("/clear")
        self.read_until_prompt()
        for fp in frames:
            self.send(f"/image {fp}")
            self.read_until_prompt()
        t0 = time.time()
        self.send(text)
        out = self.read_until_prompt()
        return out.strip(), time.time() - t0

    def close(self):
        try:
            self.send("/quit"); self.p.wait(timeout=20)
        except Exception:
            self.p.kill()
        self.errf.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval", default="bench/bench_P3_minimal.jsonl")
    ap.add_argument("--out", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--lora", default=None)
    ap.add_argument("--model", default=None,
                    help="底座 GGUF；默认用官方 F16 包，传 BF16 包可与 GPU 侧同精度对照")
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()

    ev = ROOT / a.eval
    digest = sha256(ev)
    rows = [json.loads(l) for l in ev.read_text().splitlines() if l.strip()]
    if a.limit:
        rows = rows[:a.limit]

    sys_prompt = rows[0]["messages"][0]["content"]
    assert all(r["messages"][0]["content"] == sys_prompt for r in rows), \
        "这批题的人设卡不一致，交互模式的 -sys 复用前提不成立"

    outp = ROOT / a.out
    outp.parent.mkdir(parents=True, exist_ok=True)
    cli = Cli(sys_prompt, lora=a.lora, log=str(outp) + ".cli.log", model=a.model)
    banner = cli.read_until_prompt(timeout=1800)   # 等模型加载 + 上卡
    print("[载入完成]", banner.strip().splitlines()[-1] if banner.strip() else "", flush=True)

    lat, t_all = [], time.time()
    with outp.open("w") as f:
        for i, r in enumerate(rows):
            usr = r["messages"][1]["content"].replace("<video>", "")
            clip = pathlib.Path(r["videos"][0]).stem
            frames = sorted((ROOT / "frames" / clip).glob("*.jpg"))
            assert frames, f"缺帧: {clip}"
            txt, dt = cli.ask([str(p) for p in frames], usr)
            lat.append(dt)
            f.write(json.dumps({
                "response": txt, "tag": a.tag, "eval_sha256": digest,
                "backend": "llama.cpp-omni/CANN", "device": "Ascend910B3",
                "base_gguf": pathlib.Path(a.model).name if a.model else "MiniCPM-o-4_5-F16.gguf",
                "n_frames": len(frames), "latency_s": round(dt, 3),
                "messages": r["messages"], "videos": r["videos"],
            }, ensure_ascii=False) + "\n")
            f.flush()
            if i == 0 or (i + 1) % 10 == 0:
                print(f"  {i+1}/{len(rows)} {dt:.1f}s {txt[:36]!r}", flush=True)
    cli.close()
    lat.sort()
    print(f"[done] {len(rows)} 题 用时 {time.time()-t_all:.0f}s "
          f"中位 {lat[len(lat)//2]:.2f}s p90 {lat[int(len(lat)*0.9)]:.2f}s")


main()
