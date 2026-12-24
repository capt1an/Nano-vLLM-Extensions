# Qwen3 MoE 的张量并行通信合并

在两张 H20-3e 上，一次处理 8 个 token 时，Qwen3 MoE 单层 TP=2 的 all-reduce 从 51 次降到 1 次，eager 耗时从 **11.88 ms 降到 0.42 ms**。比较对象是本仓库提交 `14e0214` 的逐专家 TP 实现。测量范围从 router 到该 MoE 层输出，使用随机权重。

## 为什么通信可以合并

原实现在 GPU 上排序路由，然后在 Python 中逐个读取 128 个专家的 token 数。每个命中专家的 down projection 通过行并行线性层归约一次。8 个 token 各选 8 个专家，本次输入命中 51 个不同专家。

对同一 token，各 TP rank 持有不同的 SwiGLU 中间通道，down projection 的结果是这个 rank 的局部贡献。router 及路由权重在各 rank 上相同，因此可以先在本地按权重合并专家输出，再跨 rank 求和。旧路径传入 all-reduce 的逻辑元素总数为 `tokens × top_k × hidden`，新路径为 `tokens × hidden`。在 8-token、BF16 这组输入上，每个 rank 的逻辑载荷由 256 KiB 降至 32 KiB。网卡或 NVLink 的实际传输字节数取决于 NCCL 算法。

专家权重加载到连续的本地 TP 分片，两个 Triton grouped GEMM 直接消费 GPU 上的路由表。小批量路径在最多 256 条路由、256 个本地专家时，用一个 Triton 程序完成排序、专家偏移和逆映射。其他批量沿用多程序计数排序。原有 checkpoint 参数名和分片加载方式都可以继续使用。[模型实现](../nanovllm/models/qwen3_moe.py) · [路由内核](../nanovllm/layers/moe_permute.py)

## 测量结果

| 每层输入 token | 旧版 → 新版 all-reduce 次数 | 旧版 eager ms | 新版 eager ms | eager 加速比 | 新版 Graph 回放 ms | 新版相对 L2 误差 |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 8 → 1 | 3.961 | 0.414 | 9.56× | 0.065 | 0.434% |
| 8 | 51 → 1 | 11.883 | 0.421 | 28.21× | 0.144 | 0.435% |
| 64 | 126 → 1 | 25.613 | 0.565 | 45.35× | 0.296 | 0.426% |
| 256 | 128 → 1 | 29.007 | 0.562 | 51.62× | 0.354 | 0.427% |

2026-12-10，单机 GPU 6、7，NVLink，CPU 亲和性 88–95，`OMP_NUM_THREADS=2`。软件环境为 PyTorch 2.8.0+cu128、Triton 3.4.0、NCCL 2.27.3、驱动 580.82.07。hidden size 2048，每个专家的中间维度 768，共 128 个专家，每 token 选 8 个。两个进程使用相同 router、输入及固定种子，各自加载不同的 BF16 权重分片。形状取自 [Qwen3-30B-A3B-Instruct-2507 配置](https://huggingface.co/Qwen/Qwen3-30B-A3B-Instruct-2507/blob/main/config.json)。

Eager 依次运行旧版、新版、新版、旧版，每次都启动新的进程组。每个形状预热 5 次，每轮连续运行 20 次，计时前后同步 GPU，取两个 rank 中较慢的每次平均耗时。表中 eager 数字是每个版本共 14 轮的中位数。Graph 列为新版静态输入单独 7 轮的中位数。路由、专家计算、加权归并以及 NCCL 通信均包含在各自计时中。旧版的逐专家 CPU 调度开销也包含在 eager 时间中。不同进程启动之间有波动，例如新版 8-token 两次启动的中位数分别为 0.310 和 0.490 ms。[逐轮原始数据](moe-tp-h20-results.json)

每次测量都对齐相同的 BF16 路由选择，以逐专家 FP32 计算校验输出。另有双卡单元测试从完整权重加载 TP 分片，对照未分片的 FP32 专家，并在更换输入、路由后回放 CUDA Graph。上述加速比仅适用于该层与该基线。整模型生成吞吐、TTFT、输出文本质量均未测量。[双卡数值和图回放测试](../tests/test_moe_grouped.py)

### 路由内核的独立收益

固定 top-k 输出，在一张 H20-3e 上用 CUDA events 单独计时路由表构建。比较对象是仓库已有的 GPU 计数排序，两个版本都在 CUDA Graph 中回放，结果取 10 次回放的中位数。128 个本地专家、8 个 token（64 条路由）时，从 **7.07 µs 降至 1.84 µs，提速 3.84×**。32 个 token 时从 7.97 µs 降至 2.43 µs。64 个 token 超出小批量内核的适用范围，两个版本均约 8.45 µs。这组计时仅覆盖路由表构建，与前表的整层加速比分开计算。[路由基准](../examples/bench_moe_grouped.py)

## 复现

在仓库根目录按 README 安装依赖，旧版在导入模型时就需要 FlashAttention。两个版本使用同一份基准脚本、输入和计时逻辑，无需下载模型。以下 GPU 和 CPU 编号对应本机测量配置。[安装说明](../README.md#installation) · [基准脚本](../examples/bench_moe_tp.py)

```bash
old_tree=$(mktemp -d)
git archive 14e0214 | tar -x -C "$old_tree"

bench_tp() {
    local tree="$1" output="$2"
    shift 2
    CUDA_VISIBLE_DEVICES=6,7 OMP_NUM_THREADS=2 PYTHONPATH="$tree" \
        taskset -c 88-95 .venv/bin/torchrun --master-addr=127.0.0.1 --nproc-per-node=2 \
        examples/bench_moe_tp.py --output "$output" "$@"
}

bench_tp "$old_tree" /tmp/baseline-1.json
bench_tp "$PWD" /tmp/optimized-1.json
bench_tp "$PWD" /tmp/optimized-2.json
bench_tp "$old_tree" /tmp/baseline-2.json
bench_tp "$PWD" /tmp/graph.json --cuda-graph

for tree in "$old_tree" "$PWD"; do
    CUDA_VISIBLE_DEVICES=6 OMP_NUM_THREADS=2 PYTHONPATH="$tree" taskset -c 88-95 \
        .venv/bin/python examples/bench_moe_grouped.py --routes-only --ep-size 1 --tokens 1 8 32 64
done
```

## 同次检查覆盖

在基准容器（Transformers 4.57.0）和本机锁定的 `.venv`（Transformers 5.9.0）分别运行 `python -m unittest discover -s tests -v`，两套环境各通过 67 项测试。本机环境也复测了 8-token 双卡基准，观测到 1 次 all-reduce，相对 FP32 的 L2 误差为 0.435%。

| 模块 | 可复现的检查 |
|---|---|
| 调度和前缀缓存 | 对照物理 KV 槽中的 token 检查抢占、重算、缓存共享与回收。普通连续批处理中，16 个 block 的固定案例将短请求首次获调度的步数从 64 降到 1，队首长请求仍在第 64 步获调度。第二个短请求受绕行次数上限约束。[调度测试](../tests/test_scheduler.py) |
| KV 和 CUDA Graph | 验证 KV head 展平宽度为 192、非连续输入的写入、padding 保护、非标准 batch 桶回放及 TP 各卡容量不一致时的最小值归约。[运行器测试](../tests/test_model_runner.py) |
| Dense、AWQ 和 EP | 对照 PyTorch SDPA 检查带 bias 的 Qwen3 Q/K 归一化，验证 FP32 残差、AWQ INT4 解包和图回放、双卡 EP 含空路由 rank。[AWQ 测试](../tests/test_awq.py) · [MoE 测试](../tests/test_moe_grouped.py) |
| PD 分离 | 双进程 NIXL/UCX 验证 320 次真实 KV 拷贝、32 个并发传输、10 轮 block 复用，逐值核对有效区域和 padding。默认 UCX 缓存下仍观察到进程退出告警。设置 `UCX_CUDA_IPC_CACHE=n` 后，同一压力测试通过且无该告警。[传输压力测试](../tests/pd_tensor_stress.py) |
