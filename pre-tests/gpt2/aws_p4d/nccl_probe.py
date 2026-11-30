"""Fail closed on transport selection before measuring 14B (run via torchrun)."""
import datetime
import os
import torch
import torch.distributed as dist

assert os.environ['FI_PROVIDER'] == 'efa'
assert os.environ.get('NCCL_NET') not in (None, '', 'Socket', 'IB')
torch.cuda.set_device(int(os.environ['LOCAL_RANK']))
dist.init_process_group('nccl', timeout=datetime.timedelta(seconds=120))
value = torch.ones(1024 * 1024, device='cuda')
dist.all_reduce(value)
torch.cuda.synchronize()
assert value.min().item() == dist.get_world_size()
print('AWS_EFA_NCCL_PROBE_OK', dist.get_rank(), torch.cuda.get_device_name(), flush=True)
dist.destroy_process_group()
