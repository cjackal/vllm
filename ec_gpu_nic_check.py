# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Check that ECMooncakeConnector workers use only their GPU's NIC over RDMA.

Starts one encoder and one TP prefill+decode server with a per-GPU
`device_name`, sends the fixed-answer image requests of the EC integration
test through the proxy, then checks:
  1. every worker opened exactly the NICs assigned to its GPU (Mooncake log),
  2. the embeddings crossed those NICs (port counters),
  3. the answers are right (asserted by test_epd_correctness.py),
  4. a server whose GPU has no entry refuses to start.

Usage, from the repo root on a multi-NIC node:
  .venv/bin/python ec_gpu_nic_check.py --encoder-gpu 4 --pd-gpus 6,7 \
      --device-name '{"4":"mlx5_10","6":"mlx5_12","7":"mlx5_11"}'
  .venv/bin/python ec_gpu_nic_check.py --encoder-gpu 4 --pd-gpus 6,7 \
      --device-name ''    # control: report the NICs opened by default
"""

import argparse
import json
import os
import signal
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

import regex as re

ROOT = Path(__file__).resolve().parent
MEDIA = ROOT / "tests/v1/ec_connector/integration"
PROXY = ROOT / "examples/disaggregated/disaggregated_encoder/disagg_epd_proxy.py"
GLOG = re.compile(r"^[IWEF]\d{4,8} [\d:.]+ +(\d+) [^\]]+\] (.*)")
WORKER = re.compile(r"\(Worker_TP(\d+) pid=(\d+)\)")
# Anything here would pick NICs or a transport behind the connector's back.
CLEARED_ENV = (
    "MC_TE_FILTERS",
    "MC_CUSTOM_TOPO_JSON",
    "MC_FORCE_TCP",
    "MC_FORCE_MNNVL",
    "MC_INTRANODE_NVLINK",
    "MC_USE_TENT",
    "MC_USE_TEV1",
    "VLLM_GPU_NIC_PCIE_MAPPING",
    "VLLM_NIC_SELECTION_VARS",
)
MIN_BYTES = 1_000_000


def opened_nics(log: str) -> dict[int, list[str]]:
    """RDMA devices Mooncake opened, by the thread ID that logged them."""
    nics: dict[int, list[str]] = {}
    for line in log.splitlines():
        if match := GLOG.match(line):
            tid, message = int(match[1]), match[2]
            if message.startswith("RDMA device: "):
                name = message.removeprefix("RDMA device: ").split(",")[0]
                nics.setdefault(tid, []).append(name)
    return nics


def nics_by_rank(log: str) -> dict[int, list[str]]:
    """Like `opened_nics`, by TP rank. Consumers log from the main thread."""
    ranks = {int(pid): int(rank) for rank, pid in WORKER.findall(log)}
    return {ranks.get(tid, tid): nics for tid, nics in opened_nics(log).items()}


def nic_bytes(counter: str) -> dict[str, int]:
    """Port 1 data counters, which count in 4-byte units."""
    ports = Path("/sys/class/infiniband").glob(f"*/ports/1/counters/{counter}")
    return {path.parents[3].name: 4 * int(path.read_text()) for path in ports}


def wait_healthy(name: str, proc: subprocess.Popen, port: int, timeout: float) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            raise RuntimeError(f"{name} exited with {proc.returncode}")
        try:
            urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2)
            return
        except OSError:
            time.sleep(1)
    raise TimeoutError(f"{name} is not healthy after {timeout:.0f} s")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="Qwen/Qwen2.5-VL-3B-Instruct")
    parser.add_argument("--encoder-gpu", required=True)
    parser.add_argument("--pd-gpus", required=True, help="one per TP rank, 2 or more")
    parser.add_argument("--device-name", required=True, help="JSON dict, or empty")
    parser.add_argument("--port", type=int, default=19530, help="first of 4 ports")
    parser.add_argument("--ec-port", type=int, default=19019)
    parser.add_argument("--timeout", type=float, default=600)
    parser.add_argument("--log-dir", type=Path, default=Path("ec_gpu_nic_logs"))
    args = parser.parse_args()
    pd_gpus = args.pd_gpus.split(",")
    if len(pd_gpus) < 2:
        parser.error("--pd-gpus needs 2 or more GPUs")
    names = json.loads(args.device_name) if args.device_name else ""
    args.log_dir = args.log_dir.resolve()
    args.log_dir.mkdir(parents=True, exist_ok=True)
    env = {k: v for k, v in os.environ.items() if k not in CLEARED_ENV}
    encoder_port, pd_port, proxy_port, missing_port = range(args.port, args.port + 4)
    procs: list[subprocess.Popen] = []

    def start(name: str, command: list[str], gpus: str = "") -> subprocess.Popen:
        with open(args.log_dir / f"{name}.log", "w") as log:
            proc = subprocess.Popen(
                [sys.executable, *command],
                cwd=ROOT,
                env=env | ({"CUDA_VISIBLE_DEVICES": gpus} if gpus else {}),
                stdout=log,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
        procs.append(proc)
        return proc

    def serve(name: str, port: int, gpus: str, role: str, device_name, *extra: str):
        ec_config = {
            "ec_connector": "ECMooncakeConnector",
            "ec_role": role,
            "ec_ip": "127.0.0.1",
            "ec_port": args.ec_port,
            "ec_connector_extra_config": {
                "mooncake_protocol": "rdma",
                "device_name": device_name,
            },
        }
        command = ["-m", "vllm.entrypoints.cli.main", "serve", args.model]
        command += ["--port", str(port), "--ec-transfer-config", json.dumps(ec_config)]
        command += ["--max-model-len", "16384", "--max-num-batched-tokens", "16384"]
        command += ["--max-num-seqs", "32", "--gpu-memory-utilization", "0.35"]
        command += ["--enforce-eager", "--no-enable-prefix-caching"]
        command += ["--mm-tensor-ipc", "torch_shm", "--enable-request-id-headers"]
        command += ["--limit-mm-per-prompt", '{"image":2,"video":0}']
        command += ["--allowed-local-media-path", str(MEDIA), *extra]
        return start(name, command, gpus)

    def read_log(name: str) -> str:
        return (args.log_dir / f"{name}.log").read_text(errors="replace")

    try:
        encoder = serve("encoder", encoder_port, args.encoder_gpu, "ec_producer", names)
        pd_args = ["--enable-mm-embeds", "--tensor-parallel-size", str(len(pd_gpus))]
        pd = serve("pd", pd_port, args.pd_gpus, "ec_consumer", names, *pd_args)
        # Fails before it loads weights, so it can share the encoder's GPU.
        missing = names and serve(
            "missing", missing_port, args.encoder_gpu, "ec_producer", {"999": "none"}
        )
        wait_healthy("encoder", encoder, encoder_port, args.timeout)
        wait_healthy("pd", pd, pd_port, args.timeout)
        proxy = start(
            "proxy",
            [
                str(PROXY),
                *("--host", "127.0.0.1", "--port", str(proxy_port)),
                *("--encode-servers-urls", f"http://127.0.0.1:{encoder_port}"),
                *("--prefill-servers-urls", "disable"),
                *("--decode-servers-urls", f"http://127.0.0.1:{pd_port}"),
                *("--ec-consumer-zmq-addrs", f"tcp://127.0.0.1:{args.ec_port}"),
            ],
        )
        wait_healthy("proxy", proxy, proxy_port, 60)

        sent, received = nic_bytes("port_xmit_data"), nic_bytes("port_rcv_data")
        subprocess.run(
            [
                sys.executable,
                str(MEDIA / "test_epd_correctness.py"),
                *("--service_url", f"http://127.0.0.1:{proxy_port}"),
                *("--model_name", args.model, "--mode", "baseline"),
                *("--baseline_file", str(args.log_dir / "answers.json")),
                *("--use_mm_prompts", "--mm_smoke_test"),
                *("--concurrency", "3", "--repeat", "2"),
            ],
            cwd=ROOT,
            env=env,
            check=True,
        )
        sent = {k: v - sent[k] for k, v in nic_bytes("port_xmit_data").items()}
        received = {k: v - received[k] for k, v in nic_bytes("port_rcv_data").items()}

        encoder_nics = sum(opened_nics(read_log("encoder")).values(), [])
        workers = [("encoder", args.encoder_gpu, encoder_nics, sent)]
        ranks = nics_by_rank(read_log("pd"))
        for rank, gpu in enumerate(pd_gpus):
            workers.append((f"pd TP{rank}", gpu, ranks.get(rank, []), received))

        failures = []
        for name, gpu, nics, traffic in workers:
            moved = {n: f"{traffic.get(n, 0) / 1e6:.1f} MB" for n in nics}
            print(f"{name}: GPU {gpu}, opened {len(nics)} NIC(s), port traffic {moved}")
            if not names:
                continue
            expected = [n.strip() for n in names[gpu].split(",")]
            if sorted(nics) != sorted(expected):
                failures.append(f"{name} opened {nics}, expected {expected}")
            if sum(traffic.get(n, 0) for n in expected) < MIN_BYTES:
                failures.append(f"{name} moved almost no data over {expected}")
        if names:
            message = f"device_name has no entry for physical GPU {args.encoder_gpu}"
            try:
                code = missing.wait(args.timeout)
            except subprocess.TimeoutExpired:
                code = 0
            if code == 0 or message not in read_log("missing"):
                failures.append("a server without an entry for its GPU started")
            else:
                print(f"missing entry: refused to start ({message})")
        if failures:
            raise SystemExit("FAIL\n" + "\n".join(failures))
        print("PASS" if names else "Control run: nothing checked beyond the answers")
    finally:
        for proc in procs:
            if proc.poll() is None:
                os.killpg(proc.pid, signal.SIGTERM)
        for proc in procs:
            try:
                proc.wait(30)
            except subprocess.TimeoutExpired:
                os.killpg(proc.pid, signal.SIGKILL)
        print(f"Logs: {args.log_dir}")


if __name__ == "__main__":
    main()
