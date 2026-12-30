### Motivation

On multi-NIC hosts each GPU should use its local NIC, but the KV and encoder cache (EC) connectors cannot express that per connector:

- Mooncake P/D passes one `device_name` string to every worker.
- `NixlConnector` ignores `device_name`. `UCX_NET_DEVICES` applies to the whole process, and `ucx_backend_params.device_list` gives every GPU the same list.
- Mooncake Store already has a per-GPU setting, `device_name_per_gpu` (#65076), but only for itself.
- `ECMooncakeConnector` has no `device_name`, so by default every worker opens every NIC.

`VLLM_GPU_NIC_PCIE_MAPPING` covers the case where one GPU-to-NIC mapping fits every RDMA user in the process. It cannot give a connector different NICs from, say, NCCL. It also needs the PCI address of every GPU and NIC, which is hard to maintain in deployment templates for mixed hardware ([request](https://github.com/vllm-project/vllm/issues/74930#issuecomment-7799961204)).

Addresses #74930. Follows up on #74195, whose first milestone (#74913) gave Mooncake P/D the resolver this builds on. No open PR covers this issue.

### Modifications

`device_name` now also accepts a dict keyed by physical GPU ID, with the same meaning in Mooncake P/D, Mooncake Store, NIXL and `ECMooncakeConnector`. Strings behave as before in Mooncake P/D and Store.

```json
"kv_connector_extra_config": {"device_name": {"0": "mlx5_0", "1": "mlx5_1"}}
```

Two differences from the proposal in #74930:

- Keys are physical GPU IDs, as in `device_name_per_gpu`, not the worker's visible index. With `CUDA_VISIBLE_DEVICES=4,5` they are `4` and `5`.
- Only a dict is parsed, not a JSON string or a `.json` path. `--kv-transfer-config`, `--ec-transfer-config`, YAML configs and `MOONCAKE_CONFIG_PATH` all take the dict directly.

By component:

- **Shared helper**: `device_name_for_current_gpu()` in `vllm/distributed/utils.py`, generalized from the Store's private one. A GPU without an entry is an error, so it never silently falls back to every NIC.
- **Mooncake P/D**: resolved in `resolve_worker_config()`. Everything downstream still receives a plain string, so the TE and TENT backends, the pull connector and the config report need no change. With TE, `MC_TE_FILTERS` still applies on top: only NICs in both lists are used, and if there are none, Mooncake falls back to another transport without an error.
- **Mooncake Store**: accepts the dict. `device_name_per_gpu` keeps working and is converted to it.
- **NIXL**: `device_name` is passed to the UCX backend as `device_list`. Settings that NIXL would drop or misread are rejected: no UCX backend, a port suffix (NIXL appends `:1` itself), or `ucx_backend_params.device_list` set as well.
- **EC Mooncake**: `ec_connector_extra_config.device_name` is new, and `MC_TE_FILTERS` applies on top as above. It is resolved when the worker is built, because an encoder creates its engine later, on a pool thread whose current GPU can be another one. The Store client for cross-encoder reuse takes the dict from `MOONCAKE_CONFIG_PATH`.

**Behavior change**: a `device_name` in a `NixlConnector` config was ignored until now. It now takes effect and overrides `UCX_NET_DEVICES` for that connector (checked in the B300 run in Details).

### Result

**Each worker uses only its assigned NIC in P/D serving.** Setup: one 8x H100 node, TP2 prefill on GPUs 4-5, TP2 decode on GPUs 6-7.

| GPU | `device_name` | Used by NIXL | Used by Mooncake TE |
| --- | --- | --- | --- |
| 4 | `mlx5_10` | `mlx5_10` | `mlx5_10` |
| 5 | `mlx5_9` | `mlx5_9` | `mlx5_9` |
| 6 | `mlx5_12` | `mlx5_12` | `mlx5_12` |
| 7 | `mlx5_11` | `mlx5_11` | `mlx5_11` |

- Without `device_name`, each Mooncake worker opens all 8 HCAs. With it, each opens one.
- All 8,016 prompt tokens on the decoder came from KV transfer, with no failed transfers.
- Greedy outputs with and without `device_name` are identical for 8 of 8 prompts, for both connectors.

**Encoder disaggregation over RDMA** (TODO: fill in from the run, then state the claim here). Setup: same node, one encoder on GPU 4, TP2 prefill+decode on GPUs 6-7.

| Worker | GPU | `device_name` | NICs opened | Port traffic |
| --- | --- | --- | --- | --- |
| Encoder | 4 | `mlx5_10` | TODO | TODO (sent) |
| PD TP0 | 6 | `mlx5_12` | TODO | TODO (received) |
| PD TP1 | 7 | `mlx5_11` | TODO | TODO (received) |

- Without `device_name`: TODO NICs opened per worker.
- Fixed-answer image requests: TODO of 6 correct.
- A server whose GPU has no entry: TODO (expected to refuse to start).

**Unit tests**, run on 40d5a9f8:

```shell
pytest -v tests/v1/kv_connector/unit/test_mooncake_connector.py \
  tests/v1/kv_connector/unit/test_mooncake_store_worker.py \
  tests/v1/kv_connector/unit/test_nixl_connector.py \
  tests/v1/ec_connector/unit/test_cross_encoder_cache.py \
  -k "current_gpus or device_name or ucx_backend_params or gpu_devices"
# TODO: summary line from 40d5a9f8 (20 tests selected)
```

---

### Details

<details>
<summary>P/D setup and how the NICs were identified</summary>

Python 3.14.11, NIXL 1.6.0 (UCX 1.23.0), Mooncake 0.3.14, `Qwen/Qwen2-0.5B-Instruct`.

```shell
# UCX_TLS keeps same-host transfers on RDMA instead of cuda_ipc.
export UCX_TLS=rc,cuda_copy UCX_PROTO_INFO=y
ARGS="--tensor-parallel-size 2 --enforce-eager --gpu-memory-utilization 0.2 --max-model-len 8192 --no-enable-prefix-caching"
EXTRA='{"device_name":{"4":"mlx5_10","5":"mlx5_9","6":"mlx5_12","7":"mlx5_11"}}'

# Prefill
CUDA_VISIBLE_DEVICES=4,5 VLLM_NIXL_SIDE_CHANNEL_PORT=5600 \
  vllm serve Qwen/Qwen2-0.5B-Instruct --port 18100 $ARGS \
  --kv-transfer-config "{\"kv_connector\":\"NixlConnector\",\"kv_role\":\"kv_producer\",\"kv_connector_extra_config\":$EXTRA}"

# Decode
CUDA_VISIBLE_DEVICES=6,7 VLLM_NIXL_SIDE_CHANNEL_PORT=5700 \
  vllm serve Qwen/Qwen2-0.5B-Instruct --port 18200 $ARGS \
  --kv-transfer-config "{\"kv_connector\":\"NixlConnector\",\"kv_role\":\"kv_consumer\",\"kv_connector_extra_config\":$EXTRA}"

# Proxy
python tests/v1/kv_connector/nixl_integration/toy_proxy_server.py \
  --port 18000 --prefiller-ports 18100 --decoder-ports 18200
```

For Mooncake, use `MooncakeConnector`, a different `VLLM_MOONCAKE_BOOTSTRAP_PORT` per server, and `examples/disaggregated/mooncake_connector/mooncake_connector_proxy.py`.

NICs were read per worker PID from the UCX protocol tables (`rc_mlx5/mlx5_N:1`) and from Mooncake's `RDMA device: mlx5_N` lines. For example, the Mooncake prefill workers log:

```text
10007 Found 1 HCAs
10007 RDMA device: mlx5_10
10011 Found 1 HCAs
10011 RDMA device: mlx5_9
```

</details>

<details>
<summary>Encoder disaggregation setup</summary>

Same versions as above, `Qwen/Qwen2.5-VL-3B-Instruct`. No `MC_*` device or transport variable was set.

```shell
MEDIA=$PWD/tests/v1/ec_connector/integration
ARGS="--max-model-len 16384 --max-num-batched-tokens 16384 --max-num-seqs 32 --gpu-memory-utilization 0.35 --enforce-eager --no-enable-prefix-caching --mm-tensor-ipc torch_shm --enable-request-id-headers --allowed-local-media-path $MEDIA"
LIMIT='{"image":2,"video":0}'
EC='"ec_connector":"ECMooncakeConnector","ec_ip":"127.0.0.1","ec_port":19019,"ec_connector_extra_config":{"mooncake_protocol":"rdma","device_name":{"4":"mlx5_10","6":"mlx5_12","7":"mlx5_11"}}'

# Encoder
CUDA_VISIBLE_DEVICES=4 vllm serve Qwen/Qwen2.5-VL-3B-Instruct --port 19530 $ARGS \
  --limit-mm-per-prompt "$LIMIT" --ec-transfer-config "{\"ec_role\":\"ec_producer\",$EC}"

# Prefill+decode
CUDA_VISIBLE_DEVICES=6,7 vllm serve Qwen/Qwen2.5-VL-3B-Instruct --port 19531 $ARGS \
  --limit-mm-per-prompt "$LIMIT" --enable-mm-embeds --tensor-parallel-size 2 \
  --ec-transfer-config "{\"ec_role\":\"ec_consumer\",$EC}"

# Proxy
python examples/disaggregated/disaggregated_encoder/disagg_epd_proxy.py \
  --host 127.0.0.1 --port 19532 --encode-servers-urls http://127.0.0.1:19530 \
  --prefill-servers-urls disable --decode-servers-urls http://127.0.0.1:19531 \
  --ec-consumer-zmq-addrs tcp://127.0.0.1:19019

# Requests, each with one right answer
python $MEDIA/test_epd_correctness.py --service_url http://127.0.0.1:19532 \
  --model_name Qwen/Qwen2.5-VL-3B-Instruct --mode baseline \
  --use_mm_prompts --mm_smoke_test --concurrency 3 --repeat 2
```

NICs were read from Mooncake's `RDMA device: mlx5_N` lines, and traffic from the change in each port's `port_xmit_data` and `port_rcv_data` counters over the requests.

```text
TODO: raw output
```

</details>

<details>
<summary>Direct engine transfers on B300</summary>

A GPU-to-GPU read between GPUs 3 and 7, which sit in different PCI domains, used only the assigned `mlx5_21` and `mlx5_25` with both NIXL and Mooncake TE, and the received data was correct. NIXL did so with `UCX_NET_DEVICES=mlx5_18:1` set as well.

</details>

---

<details>
<summary> Pull Request Checklist </summary>

- [x] I used vLLM's `/pr-checklist` skill. (Mandatory for agents, optional for humans).
- [x] AI assistance was used during the creation of this PR.

- [ ] **Design Fit:** Minimizes impact on core components, reuses existing functionality, and justifies added complexity.
- [ ] **Testing and Validation:** Validates the change and ensures any added tests are meaningful and reliable, with CI coverage or documented CI resource constraints and validation performed outside CI.
- [ ] **Code Quality and Style:** Keeps code and comments clear and concise, and updates relevant documentation and examples.
- [ ] **Pull Request Contents:** Includes a brief summary and relevant links, supports claims with evidence, explains root causes and implementation trade-offs, and follows the contributing guide.
</details>
