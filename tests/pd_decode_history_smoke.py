"""Two-turn GPU checks. Run with PYTHONPATH=. python tests/pd_decode_history_smoke.py MODEL."""
from dataclasses import replace
import os
import sys
import time


def run_turn(engine, pipe, decode, prompt, params):
    if decode and not pipe.poll(90):
        raise TimeoutError('Missing P handoff')
    rid = engine.add_request(prompt, params, kv_transfer_params=pipe.recv() if decode else None)
    seq = engine.scheduler.requests[rid]
    deadline = time.monotonic() + 90
    computed, table = 0, None
    while not engine.is_finished():
        if time.monotonic() > deadline:
            raise TimeoutError(rid)
        _, n, _ = engine.step()
        computed += n
        if decode and table is None:
            table = tuple(seq.block_table)
        for _, handoff in engine.get_kv_handoffs():
            pipe.send(handoff)
        failures = engine.get_transfer_failures()
        assert not failures, failures
        if not n and not seq.num_completion_tokens:
            time.sleep(.001)
    if decode:
        assert computed == 1 and seq.completion_token_ids
        pipe.send(seq.completion_token_ids)
        return seq.completion_token_ids, table
    if not pipe.poll(90):
        raise TimeoutError('Missing D answer')
    # P retains only complete prompt blocks from the previous turn.
    return pipe.recv(), computed


def cases(tokenizer):
    # Fill all but one slot of a 256-token block. The next READ crosses it.
    yield 'boundary', list(range(256)), [42] * 8, (256, 4), True
    if tokenizer.chat_template:
        def user_turn(question):
            return tokenizer.apply_chat_template(
                [dict(role='user', content=question)], tokenize=False,
                add_generation_prompt=True, enable_thinking=False)
        first = user_turn('In one sentence, what is the capital of France?')
        followup = user_turn('Which river flows through that city? Answer in one sentence.')
        yield 'chat', tokenizer.encode(first), tokenizer.encode('\n' + followup), (32, 32), False


def worker(rank, devices, path, pipes):
    os.environ['CUDA_VISIBLE_DEVICES'] = devices[rank]
    import torch
    from nanovllm import LLM, SamplingParams
    from nanovllm.distributed.kv_transfer import PDConfig
    from nanovllm.engine.scheduler import Scheduler

    role = ('prefill', 'decode')[rank]
    pipe = pipes[rank]
    pipes[1-rank].close()
    engine = LLM(path, pd_config=PDConfig(role, port=5630 + rank),
                 distributed_init_method=f'tcp://127.0.0.1:{5730 + rank}',
                 max_model_len=1024, max_num_batched_tokens=512, max_num_seqs=2,
                 gpu_memory_utilization=0.06, enforce_eager=True)
    try:
        cache = engine.model_runner.kv_cache
        block_size = cache.size(3)
        token_bytes = cache.numel() * cache.element_size() // (cache.size(2) * block_size)
        reads, logits = [], []
        if rank:
            def observe(rid, event, size):
                if event == 'read_submitted':
                    reads.append(size)
            engine.model_runner.connector.read_observer = observe

            def save_logits(module, args):
                if turn == 1:
                    logits.append(args[0].detach().cpu().float())
            engine.model_runner.sampler.register_forward_pre_hook(save_logits)

        for name, prompt, suffix, lengths, ignore_eos in cases(engine.tokenizer):
            for partial in (False, True):
                # Same P computation in both trials. Start both schedulers cold.
                engine.scheduler.shutdown()
                cfg = engine.config
                cfg.pd_config = replace(cfg.pd_config, enable_partial_block_reuse=partial)
                engine.scheduler = Scheduler(cfg)
                reads.clear()
                logits.clear()
                tokens = prompt
                for turn, length in enumerate(lengths):
                    torch.manual_seed(2026 + turn)
                    params = SamplingParams(max_tokens=length, temperature=1e-6, ignore_eos=ignore_eos)
                    answer, info = run_turn(engine, pipe, rank, tokens, params)
                    if not rank:
                        hit = len(prompt) // block_size * block_size if turn else 0
                        assert info == len(tokens) - hit, (info, hit)
                    if turn == 0:
                        # Only the last sampled token lacks KV, including EOS.
                        valid = len(prompt) + len(answer) - 1
                        index, tail = divmod(valid, block_size)
                        assert tail > 0
                        tokens = prompt + answer + suffix
                        if rank and partial:
                            ids, = engine.scheduler.block_manager.partial_block_ids.values()
                            block_id, = ids
                            saved = cache[:, :, block_id, :tail].clone()

                if not rank:
                    if partial:
                        print(f'PASS {name}: P computed {info} tokens in turn two in both trials')
                    continue
                missing = len(tokens) - (valid if partial else valid - tail)
                assert reads == [len(prompt) * token_bytes, missing * token_bytes], reads
                actual = torch.cat(logits)
                if not partial:
                    baseline_prompt, expected, reference = tokens, answer, actual
                    continue
                assert info[index] == block_id
                torch.testing.assert_close(cache[:, :, block_id, :tail], saved, rtol=0, atol=0)
                assert tokens == baseline_prompt
                assert answer == expected, (answer, expected)
                cosine = torch.nn.functional.cosine_similarity(actual, reference).min().item()
                assert cosine > 0.999, cosine
                print(f'PASS {name}: D retained {tail} KV slots exactly, READ {missing + tail} -> '
                      f'{missing} tokens ({reads[1]} bytes), min logit cosine {cosine:.6f}, '
                      f'matching answer {engine.tokenizer.decode(answer)!r}')
    finally:
        engine.exit()
        pipe.close()


if __name__ == '__main__':
    import torch.multiprocessing as mp
    devices = os.environ.get('CUDA_VISIBLE_DEVICES', '0,1').split(',')
    mp.spawn(worker, args=(devices, sys.argv[1], mp.Pipe()), nprocs=2)
