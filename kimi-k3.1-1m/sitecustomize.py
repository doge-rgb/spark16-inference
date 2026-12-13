"""Install the model compatibility adapter on workers in this container only."""
import os

if os.environ.get('K3_TP16_RUN')=='1':
    try:
        import pathlib
        if not os.environ.get('SGLANG_NCCL_SO_PATH'):
            import nvidia.nccl
            libs=[p/'lib'/'libnccl.so.2' for p in map(pathlib.Path,nvidia.nccl.__path__)]
            os.environ['SGLANG_NCCL_SO_PATH']=str(next(p for p in libs if p.is_file()))
        import tp_runtime
        tp_runtime.register()
    except Exception as exc:
        raise SystemExit('K3 runtime initialization failed: '+type(exc).__name__) from exc
