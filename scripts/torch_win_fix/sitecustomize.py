"""Windows fix: this PyTorch build has no libuv, but torchrun (rendezvous + agent store
clients in workers) creates TCPStore with the default use_libuv=True and ignores USE_LIBUV.
Loaded automatically via PYTHONPATH; acts only inside `torch.distributed.run` and in the
worker processes it launches, so Spark python workers never import torch because of it."""
import os
import sys

if ('torch.distributed.run' in ' '.join(getattr(sys, 'orig_argv', []))
        or 'TORCHELASTIC_RUN_ID' in os.environ):
    import torch._C._distributed_c10d as _c10d
    import torch.distributed as _dist

    _Original = _c10d.TCPStore

    class _TCPStoreNoLibuv(_Original):
        def __init__(self, *args, **kwargs):
            kwargs.setdefault('use_libuv', False)
            super().__init__(*args, **kwargs)

    _c10d.TCPStore = _TCPStoreNoLibuv
    for _name, _mod in list(sys.modules.items()):
        if _name.startswith('torch.distributed') and getattr(_mod, 'TCPStore', None) is _Original:
            _mod.TCPStore = _TCPStoreNoLibuv
