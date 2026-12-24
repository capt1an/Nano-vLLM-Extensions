"""Two-GPU PD generation check with a temporary, randomly initialized Qwen3."""
import os
import tempfile
import time


def make_checkpoint(path):
    import torch
    from tokenizers import Tokenizer, models
    from transformers import PreTrainedTokenizerFast, Qwen3Config, Qwen3ForCausalLM

    torch.manual_seed(2026)
    config = Qwen3Config(vocab_size=256, hidden_size=128, intermediate_size=256,
                         num_hidden_layers=2, num_attention_heads=2, num_key_value_heads=1,
                         head_dim=64, max_position_embeddings=1024, tie_word_embeddings=False)
    Qwen3ForCausalLM(config).half().save_pretrained(path)
    tokenizer = Tokenizer(models.WordLevel({str(i): i for i in range(256)}, unk_token='0'))
    PreTrainedTokenizerFast(tokenizer_object=tokenizer, eos_token='0').save_pretrained(path)


def worker(rank, devices, path, pipes):
    os.environ['CUDA_VISIBLE_DEVICES'] = devices[rank]
    import torch
    from nanovllm import LLM, SamplingParams
    from nanovllm.distributed.kv_transfer import PDConfig

    role = ('prefill', 'decode')[rank]
    pipe = pipes[rank]
    pipes[1 - rank].close()
    prefix = list(range(256))
    prompt = prefix + prefix[::-1]
    # Cold import, changed partial tail, aligned hit, shorter hit, divergent prefix.
    cases = [(prompt + [7], 513), (prompt + [8], 1), (prompt, 0),
             (prefix, 0), (prefix + [9] * 257, 257), ([42] + prompt[1:], 512)]
    params = SamplingParams(temperature=1e-6, max_tokens=8, ignore_eos=True)
    baseline = []
    max_error = 0.
    for enabled in (False, True):
        port = 5620 + 2 * enabled + rank
        engine = LLM(path, pd_config=PDConfig(role, port=port, enable_prefix_caching=enabled),
                     distributed_init_method=f'tcp://127.0.0.1:{port + 100}',
                     max_model_len=1024, max_num_batched_tokens=128, max_num_seqs=2,
                     gpu_memory_utilization=0.03, enforce_eager=True)
        try:
            logits = []
            if rank:
                # Snapshot before temperature scaling. Equal fp16 logits can
                # still sample different tokens at a near-zero temperature.
                def save_logits(module, args):
                    logits.append(args[0].detach().cpu().float())
                engine.model_runner.sampler.register_forward_pre_hook(save_logits)
            for i, (tokens, missing) in enumerate(cases):
                if rank and not pipe.poll(90):
                    raise TimeoutError('Missing P handoff')
                torch.manual_seed(2026 + i)
                logits.clear()
                engine.add_request(tokens, params, request_id=str(i),
                                   kv_transfer_params=pipe.recv() if rank else None)
                computed = 0
                generated = []
                deadline = time.monotonic() + 90
                while not engine.is_finished():
                    if time.monotonic() > deadline:
                        raise TimeoutError((role, i))
                    finished, n, _ = engine.step()
                    computed += n
                    for _, handoff in engine.get_kv_handoffs():
                        pipe.send(handoff)
                    for _, result in finished:
                        generated.extend(result)
                    failures = engine.get_transfer_failures()
                    assert not failures, failures
                    time.sleep(0.001)
                if not rank:
                    assert computed == (missing if enabled else len(tokens)), (i, computed)
                else:
                    assert computed == 1 and len(generated) == params.max_tokens
                    actual = torch.cat(logits)
                    if enabled:
                        expected_ids, expected = baseline[i]
                        assert generated == expected_ids, (i, generated, expected_ids)
                        torch.testing.assert_close(actual, expected, atol=1e-3, rtol=0)
                        max_error = max(max_error, (actual - expected).abs().max().item())
                    else:
                        baseline.append((generated, actual))
        finally:
            engine.exit()
    if rank:
        print(f'PASS: {len(cases)} prompts, PD token IDs match, max logit error {max_error}')


if __name__ == '__main__':
    import torch.multiprocessing as mp

    devices = os.environ.get('CUDA_VISIBLE_DEVICES', '0,1').split(',')
    with tempfile.TemporaryDirectory() as directory:
        make_checkpoint(directory)
        mp.spawn(worker, args=(devices, directory, mp.Pipe()), nprocs=2)
