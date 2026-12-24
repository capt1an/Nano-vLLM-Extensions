"""Two-process exact KV copy check; run PYTHONPATH=. python tests/pd_tensor_smoke.py."""
import multiprocessing as mp
import os
import time
import traceback

import torch

from nanovllm.distributed.kv_transfer import PDConfig, ConnectorMetadata, KVTransferParams, KVLoadTask
from nanovllm.distributed.kv_transfer.nixl import NixlWorkerConnector


def worker(pipe, role):
    connector = None
    try:
        torch.cuda.set_device(0)
        capacity = 6 if role == 'prefill' else 11
        cache = torch.full((2, 2, capacity, 256, 2, 4), -1., device='cuda', dtype=torch.float16)
        reference = (torch.arange(2*2*6*256*2*4, device='cuda').reshape(2, 2, 6, 256, 2, 4) % 997).half()
        if role == 'prefill':
            cache.copy_(reference)
        connector = NixlWorkerConnector(PDConfig(role, engine_id=role, port=5610 if role == 'prefill' else 5611), 'tensor-test')
        connector.register_kv_cache(cache)
        # Deliberately leave skipped D blocks filled with -1, so that even a
        # redundant write of correct P values is detected by the comparison.
        cases = [
            ('cold', (3, 1), (1, 4), 257, 0),
            ('partial', (3, 5, 2), (6, 0, 3), 513, 256),
            ('full', (3,), (2,), 256, 256),
            ('cross_boundary', (5, 0), (8, 7), 260, 255),
            ('same_block', (4,), (9,), 53, 29),
            ('short_full', (2,), (10,), 13, 13),
        ]
        commands = ConnectorMetadata()
        pending = set()
        for key, src, dst, length, cached in cases:
            params = KVTransferParams(key, 'prefill', key, '127.0.0.1', 5610, src, length, 256)
            pending.add(key)
            if role == 'prefill':
                commands.sends.append(params)
            else:
                commands.loads.append(KVLoadTask(key, params, dst, cached))
        connector.bind_connector_metadata(commands)
        connector.start_load_kv()
        connector.clear_connector_metadata()
        deadline = time.monotonic() + 90
        while time.monotonic() < deadline:
            output = connector.get_finished()
            if output.failures:
                raise RuntimeError(output.failures)
            pending -= output.sent if role == 'prefill' else output.received
            if not pending:
                if role == 'decode':
                    expected = torch.full_like(cache, -1.)
                    expected[:, :, 1] = reference[:, :, 3]
                    expected[:, :, 4, :1] = reference[:, :, 1, :1]
                    expected[:, :, 0] = reference[:, :, 5]
                    expected[:, :, 3, :1] = reference[:, :, 2, :1]
                    expected[:, :, 8, 255:] = reference[:, :, 5, 255:]
                    expected[:, :, 7, :4] = reference[:, :, 0, :4]
                    expected[:, :, 9, 29:53] = reference[:, :, 4, 29:53]
                    torch.testing.assert_close(cache, expected, rtol=0, atol=0)
                pipe.send(('ok', role))
                break
            time.sleep(.001)
        else:
            raise TimeoutError('Tensor transfer timed out')
        pipe.recv()  # Keep both registered agents alive until both sides finish.
    except BaseException:
        pipe.send(('error', traceback.format_exc()))
    finally:
        if connector:
            connector.shutdown()


def main():
    ctx = mp.get_context('spawn')
    workers = []
    previous = os.environ.get('CUDA_VISIBLE_DEVICES')
    devices = previous.split(',') if previous else ['0', '1']
    try:
        for index, role in enumerate(('prefill', 'decode')):
            parent, child = ctx.Pipe()
            os.environ['CUDA_VISIBLE_DEVICES'] = devices[index]
            process = ctx.Process(target=worker, args=(child, role))
            process.start()
            child.close()
            workers.append((parent, process))
        for pipe, _ in workers:
            assert pipe.poll(120), 'worker timeout'
            status, result = pipe.recv()
            assert status == 'ok', result
        print('PASS: cold, aligned, unaligned and ACK-only GPU transfers, untouched prefixes and padding')
    finally:
        if previous is None:
            os.environ.pop('CUDA_VISIBLE_DEVICES', None)
        else:
            os.environ['CUDA_VISIBLE_DEVICES'] = previous
        for pipe, process in reversed(workers):
            if process.is_alive():
                pipe.send('stop')
                process.join(10)
            if process.is_alive():
                process.terminate()
                process.join()


if __name__ == '__main__':
    main()
