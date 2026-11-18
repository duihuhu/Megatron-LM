"""Real TCP save/SW/HW1 byte round trips with 32-rank addressing, CPU only.

Four processes exercise one of the eight TP groups, using global ranks
3,11,19,27. CUDA allocation/scheduling and distributed metadata discovery are
replaced; ISA-L, worker pools, transport, ownership, and legacy pipelines are real.
"""
import importlib.util
import faulthandler
import json
import multiprocessing
import os
from pathlib import Path
import socket
import sys
import tempfile
import time
import types
import unittest

import torch
from test_gemini_async_save import ROOT, TorchCPUProxy, load_source

STRATEGIES = ROOT / 'megatron/core/dist_checkpointing/strategies'


def worker(physical, remap, ports, directory, barrier):
    faulthandler.dump_traceback_later(30, repeat=True)
    torch.set_num_threads(1)
    rank, world = physical * 8 + 3, 32
    rig = (physical + remap) % 4
    os.environ['CUDA_VISIBLE_DEVICES'] = ','.join(map(str, range(8)))
    cpus = sorted(os.sched_getaffinity(0))
    for name in ('ECCHECK_ENCODE_CPU_LIST', 'ECCHECK_XOR_CPU_LIST'):
        os.environ[name] = ','.join(str(cpus[i % len(cpus)]) for i in range(16))
    for name, relative in [('megatron', 'megatron'), ('megatron.training', 'megatron/training'),
            ('megatron.core', 'megatron/core'), ('megatron.core.dist_checkpointing', 'megatron/core/dist_checkpointing'),
            ('megatron.core.dist_checkpointing.strategies', 'megatron/core/dist_checkpointing/strategies')]:
        package = types.ModuleType(name)
        package.__path__ = [str(ROOT / relative)]
        sys.modules[name] = package
    args = types.SimpleNamespace(use_eccheck=True, eccheck_rig_remap_offset=remap,
                                 use_eccheck_software_failure=False)
    sys.modules['megatron.training'].get_args = lambda: args
    proxy = TorchCPUProxy()
    proxy.distributed = types.SimpleNamespace(is_initialized=lambda: True,
        get_rank=lambda: rank, get_world_size=lambda: world, barrier=lambda: barrier.wait())
    hp = types.ModuleType('megatron.core.dist_checkpointing.strategies.hugepage_alloc')
    hp.allocate_hugepage_tensor = lambda size, **kwargs: torch.zeros(size, dtype=torch.uint8)
    hp.allocate_hugepage_slices = lambda size, count, **kwargs: [torch.zeros(size, dtype=torch.uint8) for _ in range(count)]
    hp.is_hugepage_cuda_registered = lambda t: False
    hp.release_hugepage_host_registration = lambda t: None
    sys.modules[hp.__name__] = hp
    decomposer = load_source('megatron.core.dist_checkpointing.strategies.state_dict_decomposer',
                             'megatron/core/dist_checkpointing/strategies/state_dict_decomposer.py')
    io = load_source('megatron.training.legacy_io_utils', 'megatron/training/legacy_io_utils.py')
    manager_module = load_source('megatron.core.dist_checkpointing.strategies.eccheck_manager',
                                 'megatron/core/dist_checkpointing/strategies/eccheck_manager.py')
    manager_module.torch = proxy
    cls = manager_module.ECCHECKManager
    manager = cls()
    manager.eccheck_buffer_size = 256
    manager.eccheck_data_buffers_count = 4
    manager.eccheck_encoding_buffers_count = 8
    manager.eccheck_parity_buffers_count = 8
    manager.eccheck_pin_memory = False
    manager.use_rdma = False
    cls.init_eccheck_if_enabled = lambda self: None
    path = next(STRATEGIES.glob('eccheck_native*.so'))
    spec = importlib.util.spec_from_file_location('eccheck_native', path)
    extension = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(extension)
    assert extension.coding_probe()==[1,0,0,1,1,1,1,2,133,133,133,23]
    peer = cls._get_xor_paired_rank(manager, rank, world)
    partner = cls.get_p2p_partner_rank(manager, rank, world)
    index = lambda global_rank: global_rank // 8
    role_to_physical = lambda role: (role - remap) % 4
    barrier.wait()
    native = extension.ECCHECKNative(rank, world, peer,
        '127.0.0.1', ports[index(peer)*3], '127.0.0.1', ports[physical*3],
        '127.0.0.1', ports[index(partner)*3+1], '127.0.0.1', ports[physical*3+1],
        '127.0.0.1' if rig == 3 else '', ports[role_to_physical(2)*3+2] if rig == 3 else 0,
        '127.0.0.1' if rig == 2 else '', ports[physical*3+2] if rig == 2 else 0,
        False, rig, partner)
    manager._eccheck_native = native
    manager._init_eccheck_buffers()
    legacy = load_source('megatron.training.eccheck_legacy', 'megatron/training/eccheck_legacy.py')
    legacy.torch = proxy
    try:
        expected = [torch.randint(0,256,(length,),dtype=torch.uint8,
                                  generator=torch.Generator().manual_seed(913+i))
                    for i,length in enumerate([10033,6327,14019,9431])]
        metadata = {}
        for i, data in enumerate(expected):
            r = role_to_physical(i)*8+3
            metadata[r] = [decomposer.TensorMetadata('model.weight', tuple(data.shape), 'torch.uint8',
                                                     data.numel(), (), 0)]
        registry = decomposer.GlobalMetadataRegistry(rank_metadata=metadata, rank_non_tensor_data={})
        blocks = legacy._allocate_eccheck_blocks_legacy(manager, metadata)
        manager.allocate_recv_encoding_buffers_phase2(registry)
        data = expected[rig].clone()
        info = types.SimpleNamespace(key='model.weight', shape=tuple(data.shape), dtype=torch.uint8,
                                     size_bytes=data.numel(), offset=0, global_offset=(), shard_index=0)
        print(f'rank={rank} rig={rig}: save start',flush=True)
        barrier.wait()
        legacy._encode_eccheck_with_native(manager,data,data.numel(),blocks,[info],[data],metadata)
        barrier.wait()
        size = blocks['pipeline_size']
        padded = [torch.nn.functional.pad(d,(0,size-d.numel())) for d in expected]
        mul2 = ((padded[2].to(torch.int16) << 1) ^ ((padded[2].to(torch.int16) >> 7) * 0x11d)).to(torch.uint8)
        p0,p2 = padded[0]^padded[2], padded[0]^mul2
        own_expected = [p0,padded[1],p2,padded[3]][rig]
        partner_expected = [padded[1],p0,padded[3],p2][rig]
        assert torch.equal(blocks['own_buffer'][:size],own_expected), (rank,'own parity/data')
        assert torch.equal(blocks['partner_buffer'][:size],partner_expected), (rank,'partner parity/data')
        location=Path(directory)/f'rank{rank}'
        legacy._save_eccheck_pt_files(str(location),rank,world,{'model':{}},[info],blocks,data,
                                     flat_key_roots={'model'},all_tensor_infos=metadata)
        print(f'rank={rank} rig={rig}: save byte check passed',flush=True)
        payload,error=legacy._load_eccheck_main_payload_local(location,rank)
        assert error is None,error
        assert payload['coding_layout']=='rs2-parity-v3'
        # The SW path must restore rig1 solely through its surviving partner.
        args.use_eccheck_software_failure=True
        recovered = torch.full((blocks['aligned_size'],),0xa5,dtype=torch.uint8) if rig==1 else None
        barrier.wait()
        legacy._run_eccheck_legacy_recovery(manager,rank,world,blocks,recovered,registry)
        if rig==1: assert torch.equal(recovered[:data.numel()],data),(rank,'SW')
        barrier.wait()
        print(f'rank={rank} rig={rig}: SW passed',flush=True)
        args.use_eccheck_software_failure=False
        if rig==2:
            # Discard the failed rank's local inputs: only the survivor equations
            # and TCP transfers can populate the poisoned destination buffers.
            for file in location.glob('*.pt'): file.unlink()
        output=torch.empty(size,dtype=torch.uint8) if rig==2 else None
        for cycle in range(5):
            manager._poll_and_release_buffers()
            if rig==2:
                blocks['own_buffer'].fill_(0xa5)
                blocks['partner_buffer'].fill_(0xa5)
                output.fill_(0xa5)
            manager.reset_native_for_inprocess_recovery(2)
            barrier.wait()
            legacy._run_eccheck_legacy_recovery(manager,rank,world,blocks,
                output,registry,native_prepared=True)
            barrier.wait()
            if rig==2:
                assert torch.equal(output[:data.numel()],data),(rank,'HW1',cycle)
                assert torch.equal(blocks['own_buffer'][:size],p2),(rank,'retained p2',cycle)
                assert torch.equal(blocks['partner_buffer'][:size],padded[3]),(rank,'Step6',cycle)
                state=legacy._reconstruct_state_dict_from_eccheck_buffer(payload,output)
                assert torch.equal(state['model']['weight'],data)
            print(f'rank={rank} rig={rig}: HW1 cycle {cycle+1} byte check passed',flush=True)
            manager._poll_and_release_buffers()
            for role in ('data','encoding','parity'):
                available=list(getattr(manager,f'_free_{role}_buffer_queue').queue)
                pool=getattr(manager,f'eccheck_{role}_buffers')
                assert len(available)==len(pool),(rank,role,'duplicate/missing release',len(available),len(pool))
                assert set(available)=={t.data_ptr() for t in pool},(rank,role,'foreign release')
            barrier.wait()
        # Fail closed for an old incompatible parity file.
        old=location/'old.pt'
        io.write_raw_checkpoint(str(old),io.MAGIC_ECCHECK,{'model':{}},[info],data,data.numel())
        old.rename(location/f'eccheck_main_rank{rank}.pt')
        rejected,error=legacy._load_eccheck_main_payload_local(location,rank)
        assert rejected is None and 'Incompatible ECCheck coding layout' in error
        (Path(directory)/f'result-{physical}.json').write_text(json.dumps({'rank':rank,'rig':rig,'hw1_cycles':5,'passed':True}))
    finally:
        faulthandler.cancel_dump_traceback_later()
        manager.cleanup()
        cls.__del__=lambda self:None


@unittest.skipUnless(list(STRATEGIES.glob('eccheck_native*.so')), 'Build eccheck_native on Linux')
class RecoveryTest(unittest.TestCase):
    def test_world32_addressing_and_rig_rotation(self):
        for remap in (0,2):
            with self.subTest(remap=remap), tempfile.TemporaryDirectory() as directory:
                listeners=[]
                for _ in range(12):
                    sock=socket.socket();sock.bind(('127.0.0.1',0));listeners.append(sock)
                ports=[s.getsockname()[1] for s in listeners]
                for sock in listeners:sock.close()
                ctx=multiprocessing.get_context('spawn')
                barrier=ctx.Barrier(4,timeout=60)
                processes=[ctx.Process(target=worker,args=(p,remap,ports,directory,barrier)) for p in range(4)]
                try:
                    for process in processes:process.start()
                    deadline=time.monotonic()+120
                    for process in processes:
                        process.join(max(0,deadline-time.monotonic()))
                        self.assertFalse(process.is_alive(),'Native recovery deadlocked')
                        self.assertEqual(process.exitcode,0)
                    for p in range(4):self.assertTrue(json.loads((Path(directory)/f'result-{p}.json').read_text())['passed'])
                finally:
                    for process in processes:
                        if process.is_alive():process.terminate();process.join(5)


if __name__=='__main__':unittest.main(verbosity=2)
