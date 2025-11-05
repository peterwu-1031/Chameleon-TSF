import os
import sys
import io
import re
import logging
from contextlib import contextmanager, redirect_stdout, redirect_stderr

import torch
import torch.nn as nn
import torch._dynamo as _dynamo
try:
    import torch.distributed as dist
except Exception:
    dist = None

from models import SFNN, Chameleon

# Optional exception types for more precise fallback handling
try:
    from torch._dynamo.exc import BackendCompilerFailed as _BackendCompilerFailed
except Exception:  # pragma: no cover
    class _BackendCompilerFailed(Exception):  # type: ignore
        pass
try:
    from triton.runtime.errors import OutOfResources as _OutOfResources
except Exception:  # pragma: no cover
    class _OutOfResources(Exception):  # type: ignore
        pass


# ============================== logging noise control ==============================
# Hide Triton/Inductor autotune chatter (INFO/WARN) but still surface real failures.
_SUPPRESS_PATTERNS = [
    r"out of resource: shared memory",
    r"Reducing block sizes or `num_stages` may help",
    r"AUTOTUNE (bmm|addmm|mm)\(",
    r"SingleProcess AUTOTUNE benchmarking takes",
]

class _MsgFilter(logging.Filter):
    def filter(self, record: logging.LogRecord) -> bool:
        msg = (record.getMessage() or "")
        if record.levelno >= logging.CRITICAL:
            return True
        for pat in _SUPPRESS_PATTERNS:
            if re.search(pat, msg, flags=re.IGNORECASE):
                return False
        if record.name.startswith("torch._inductor.select_algorithm") and record.levelno < logging.CRITICAL:
            return False
        return True

def install_quiet_inductor_logging():
    """
    Suppress autotune logs while keeping true failures visible.
    Call once early (before compiling / warmup).
    """
    targets = [
        "torch._inductor",
        "torch._inductor.select_algorithm",
        "torch._dynamo",
        "triton",
        "torch.fx.experimental.symbolic_shapes",
    ]
    for name in targets:
        lg = logging.getLogger(name)
        lg.setLevel(logging.CRITICAL)
        lg.addFilter(_MsgFilter())

@contextmanager
def silence_autotune_stdio():
    """
    Some versions print directly to stdout/stderr; silence during warmups.
    """
    buf_out, buf_err = io.StringIO(), io.StringIO()
    with redirect_stdout(buf_out), redirect_stderr(buf_err):
        yield


# ============================== small utilities ==============================
def _is_capture_error(exc: BaseException) -> bool:
    msg = str(exc).lower()
    return ("stream is capturing" in msg) or ("cudagraph" in msg) or ("capture" in msg)

def _to_device_dtype(obj, device, dtype=torch.float32):
    """Recursively move any floating tensors to (device, dtype); keep ints/bools unchanged."""
    if torch.is_tensor(obj):
        if obj.is_floating_point():
            return obj.to(device=device, dtype=dtype, non_blocking=True)
        else:
            return obj.to(device=device, non_blocking=True)
    if isinstance(obj, (list, tuple)):
        t = [_to_device_dtype(x, device, dtype) for x in obj]
        return type(obj)(t)
    if isinstance(obj, dict):
        return {k: _to_device_dtype(v, device, dtype) for k, v in obj.items()}
    return obj

def _fetch_last_batch(dataloader):
    """
    Return the last batch from the given DataLoader without altering the loader.
    Iterating a fresh iterator here does not affect later training (new iterator per epoch).
    """
    last = None
    for batch in dataloader:
        last = batch
    return last

def _unpack_last_batch(batch):
    """
    Unpack a batch into (xb, yb).
    Adjust here if your dataset uses a different structure.
    """
    if isinstance(batch, (list, tuple)):
        xb, yb = batch[0], batch[1]
    elif isinstance(batch, dict):
        xb = batch.get("x", next(iter(batch.values())))
        yb = batch.get("y", None)
    else:
        xb, yb = batch, None
    return xb, yb

def _align_target_to_pred(yb: torch.Tensor | None, pred_len: int):
    """
    Align target to prediction horizon:
      [B, L, V] -> take the last pred_len along time dim=1.
    """
    if yb is None:
        return None
    if yb.dim() == 3:
        return yb[:, -pred_len:, :]
    if yb.dim() == 2:
        return yb[:, -pred_len:]
    raise ValueError(f"Unsupported target shape: {tuple(yb.shape)}")


# ============================== statelessness for accumulative modules ==============================
@contextmanager
def freeze_norm_and_restore_buffers(model: nn.Module):
    """
    Make warmups 'stateless' with respect to layers that keep running statistics or buffers.

    - Forces BatchNorms into eval mode so running_mean/var are not updated during train-graph warmup.
    - Snapshots *all* buffers (e.g., custom running stats in RevIN / decomposition layers) and restores them after.
    - Does NOT change dropout or gradient behavior (so train graph stays realistic).
    """
    # Collect BN modules to toggle
    bn_types = (nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d, nn.SyncBatchNorm)
    bn_states = []
    for m in model.modules():
        if isinstance(m, bn_types):
            bn_states.append((m, m.training))
    # Snapshot buffers
    buffer_snaps = []
    for buf in model.buffers():
        try:
            buffer_snaps.append((buf, buf.detach().clone()))
        except Exception:
            # Non-cloneable buffers are rare; skip them safely
            pass
    try:
        for m, _was_train in bn_states:
            m.eval()
        yield
    finally:
        # Restore BN training flags and buffer contents
        for m, was_train in bn_states:
            m.train(was_train)
        with torch.no_grad():
            for buf, snap in buffer_snaps:
                # Shape/dtype checks guard against dynamic re-registration
                if buf.shape == snap.shape and buf.dtype == snap.dtype:
                    buf.copy_(snap)


# ============================== experiment base ==============================
class Exp_Basic(object):
    """
    Minimal experiment scaffold:
      - Device acquisition
      - Data bootstrap (train/val/test)
      - Optional torch.compile with sane defaults for Mamba-like models
      - Quiet logging for Triton/Inductor autotune
      - Silent warmups that are **stateless** (no optimizer.step, grads cleared, no buffer/stat updates)
        and also exercise the **last batches from test, val, and train** to compile exact shapes
    """

    def __init__(self, args):
        self.args = args
        self.model_dict = {'SFNN': SFNN, 'Chameleon': Chameleon}

        # Distributed init (if torchrun provided env) and silence non-main ranks early
        self._setup_distributed()
        try:
            if getattr(self, 'rank', 0) != 0:
                sys.stdout = open(os.devnull, 'w')
                sys.stderr = open(os.devnull, 'w')
        except Exception:
            pass

        # Global defaults (avoid stray float64; allow fast matmul kernels)
        try:
            torch.set_default_dtype(torch.float32)
        except Exception:
            pass
        try:
            torch.set_float32_matmul_precision("high")
        except Exception:
            pass

        # Silence autotune chatter (keep real failures)
        install_quiet_inductor_logging()

        # Device
        self.device = self._acquire_device()

        # Data (train/val/test for warmups and later training)
        train_data, train_loader = self._get_data(flag='train')
        val_data,   val_loader   = self._get_data(flag='val')
        test_data,  test_loader  = self._get_data(flag='test')

        # Print args first (rank-0 only), after enriching with n_series when available
        if self.is_main_process():
            try:
                print('Args in experiment:')
                print(self.args)
            except Exception:
                pass

        # Consolidated data sizes printout (rank-0 only)
        if self.is_main_process():
            try:
                tr_n = len(train_data) if train_data is not None else 0
                va_n = len(val_data) if val_data is not None else 0
                te_n = len(test_data) if test_data is not None else 0
                print("Data size:")
                print(f"train {tr_n}")
                print(f"val {va_n}")
                print(f"test {te_n}")
            except Exception:
                pass

        # Record series count if available
        if hasattr(train_data, "data_x"):
            self.args.n_series = train_data.data_x.shape[1]

        self._train_loader = train_loader
        self._val_loader   = val_loader
        self._test_loader  = test_loader

        # Build model on target device
        self.model = self._build_model().to(self.device, dtype=torch.float32)

        # Wrap with DDP if distributed
        self.is_distributed = bool((dist is not None) and dist.is_available() and dist.is_initialized())
        if self.is_distributed and (self.world_size or 1) > 1:
            from torch.nn.parallel import DistributedDataParallel as DDP
            device_ids = [self.device.index] if (self.device.type == 'cuda') else None
            self.model = DDP(self.model, device_ids=device_ids)

        # Switches
        mixer_on   = bool(self.args.mixer)     # cudagraphs if False
        compile_on = bool(self.args.compile)   # skip torch.compile if False

        self._compiled_mode = None
        self._compile_error = None

        # ---------------------- torch.compile (optional) ----------------------
        try:
            if compile_on and hasattr(torch, "compile"):
                # Ensure backend failures do not interrupt training
                try:
                    _dynamo.config.suppress_errors = True
                except Exception:
                    pass
                try:
                    from torch._inductor import config as inductor_config
                    inductor_config.triton.cudagraphs = not mixer_on
                    if hasattr(inductor_config.triton, "cudagraph_trees"):
                        inductor_config.triton.cudagraph_trees = not mixer_on
                    if mixer_on and hasattr(inductor_config, "dynamic_shapes"):
                        inductor_config.dynamic_shapes = True
                except Exception:
                    pass

                if mixer_on:
                    os.environ["TORCHINDUCTOR_CUDAGRAPHS"] = "0"

                if mixer_on:
                    print("[compile] mixer=True: trying options-only (cudagraphs=OFF)...")
                    try:
                        self.model = torch.compile(
                            self.model,
                            backend="inductor",
                            options={"triton.cudagraphs": False, "triton.cudagraph_trees": False},
                        )
                        self._compiled_mode = "options-only(cudagraphs=OFF)"
                        print("[compile] success: options-only(cudagraphs=OFF)")
                    except Exception as e:
                        print("[compile] options-only failed; trying reduce-overhead (cudagraphs=OFF)...")
                        try:
                            self.model = torch.compile(
                                self.model,
                                backend="inductor",
                                mode="reduce-overhead",
                                options={"triton.cudagraphs": False, "triton.cudagraph_trees": False},
                            )
                            self._compiled_mode = "reduce-overhead(cudagraphs=OFF)"
                            print("[compile] success: reduce-overhead(cudagraphs=OFF)")
                        except Exception as e2:
                            if _is_capture_error(e2):
                                self._compile_error = f"capture error during reduce-overhead: {repr(e2)}"
                            else:
                                self._compile_error = repr(e2)
                            print("[compile] all attempts failed for mixer=True → proceeding in eager mode")
                else:
                    print("[compile] mixer=False: trying max-autotune...")
                    try:
                        self.model = torch.compile(self.model, backend="inductor", mode="max-autotune")
                        self._compiled_mode = "max-autotune"
                        print("[compile] success: max-autotune")
                    except RuntimeError:
                        print("[compile] max-autotune failed; trying reduce-overhead...")
                        try:
                            self.model = torch.compile(self.model, backend="inductor", mode="reduce-overhead")
                            self._compiled_mode = "reduce-overhead"
                            print("[compile] success: reduce-overhead")
                        except Exception as e2:
                            self._compile_error = repr(e2)
                            print("[compile] all attempts failed → proceeding in eager mode")
        except Exception as e:
            self._compile_error = repr(e)

        # Reports (rank-0 only)
        if self.is_main_process():
            n_para = sum(p.numel() for p in self.model.parameters())
            print(f'number of parameters: {n_para}')

        compiled_wrapper = False
        try:
            from torch._dynamo.eval_frame import OptimizedModule
            compiled_wrapper = isinstance(self.model, OptimizedModule)
        except Exception:
            pass

        if self.is_main_process():
            if compiled_wrapper:
                cg = "OFF" if mixer_on else "ON"
                origin = getattr(self, "_warmup_origin", None) or "synthetic"
                print(f'Compiled with torch.compile mode="{self._compiled_mode or "unknown"}", cudagraphs={cg} (mixer={mixer_on}, warmup={origin})')
            else:
                if compile_on:
                    origin = getattr(self, "_warmup_origin", None) or "synthetic"
                    print(f"Running in eager mode (no torch.compile wrapper). warmup={origin}")
                else:
                    print("Compile disabled by args.compile=False → running eager mode.")

        # ---------------------- optimizer / loss before warmups ----------------------
        self.optimizer, self.loss_fn = self._build_optimizer_and_loss()

        # ---------------------- silent stateless warmups ----------------------------
        self._stateless_warmup_with_last_batches()

        self._report_compile_status(compiled_wrapper)

    # -------------------------- stateless warmup helpers --------------------------
    def _infer_io_specs(self):
        """
        Infer a reasonable synthetic input for warmup, using current args.
        Returns a float32 tensor of shape [B, L, C] on self.device.
        Ensures L is large enough for models that unfold with patch_len.
        """
        B = int(self.args.batch_size)
        L = int(self.args.seq_len)

        # Make sure sequence length is valid for patching/unfold
        if hasattr(self.args, "patch_len") and self.args.patch_len is not None:
            if L < int(self.args.patch_len):
                L = int(self.args.patch_len)

        # Channel/feature count: prefer dataset-detected n_series if available
        if hasattr(self.args, "n_series") and self.args.n_series is not None:
            C = int(self.args.n_series)
        else:
            C = 1

        if B < 1: B = 1
        if L < 1: L = 1
        if C < 1: C = 1

        xb = torch.zeros((B, L, C), device=self.device, dtype=torch.float32)
        return xb

    def _stateless_warmup_with_last_batches(self):
        """
        Compile eval/train paths using synthetic tensors and the last batch from
        test, val, and train (in that order). If the compile backend fails
        (e.g., Triton OutOfResources), automatically fall back to eager mode,
        print a clear message, rebuild optimizer, and retry warmup once.
        """
        def _do_warmup_body():
            # Default origin → synthetic; will flip to real once any real batch is used
            self._warmup_origin = getattr(self, "_warmup_origin", "synthetic")
            # ---- 1) Synthetic eval forward at a safe shape (covers general path) ----
            xb = self._infer_io_specs()
            self.model.eval()
            with torch.no_grad(), silence_autotune_stdio():
                _ = self.model(xb)

            # Optional: warm up reduced-channel shape if channel dropout is active
            try:
                C = xb.shape[2]
                chd = float(getattr(self.args, "channel_dropout", 0.0))
                if C > 0 and chd > 0.0:
                    left_ch = int(C * (1.0 - chd))
                    if 2 <= left_ch < C:
                        xb_red = xb[:, :, :left_ch]
                        with torch.no_grad(), silence_autotune_stdio():
                            _ = self.model(xb_red)
            except Exception:
                pass

            # ---- 2) Synthetic train graph with dummy backward (no optimizer step) ----
            if self.optimizer is not None:
                # Keep BN layers from updating running stats; snapshot & restore all buffers.
                with freeze_norm_and_restore_buffers(self.model):
                    self.model.train()
                    with silence_autotune_stdio():
                        yhat = self.model(xb)
                        if torch.is_tensor(yhat) and yhat.dtype.is_floating_point:
                            (yhat.sum() * 0.0).backward()
                            self.model.zero_grad(set_to_none=True)

                        # Also train-warmup reduced-channel shape if applicable
                        try:
                            C = xb.shape[2]
                            chd = float(getattr(self.args, "channel_dropout", 0.0))
                            if C > 0 and chd > 0.0:
                                left_ch = int(C * (1.0 - chd))
                                if 2 <= left_ch < C:
                                    xb_red = xb[:, :, :left_ch]
                                    yhat_red = self.model(xb_red)
                                    if torch.is_tensor(yhat_red) and yhat_red.dtype.is_floating_point:
                                        (yhat_red.sum() * 0.0).backward()
                                    self.model.zero_grad(set_to_none=True)
                        except Exception:
                            pass

            # ---- 3) Use the actual last batches (eval-only for test/val; train gets both) ----
            # Order: test -> val -> train
            for split, loader in (("test", self._test_loader), ("val", self._val_loader), ("train", self._train_loader)):
                if loader is None:
                    continue
                last = _fetch_last_batch(loader)
                if last is None:
                    continue

                xb_ld, yb_ld = _unpack_last_batch(last)
                xb_ld = _to_device_dtype(xb_ld, self.device, dtype=torch.float32)

                # Eval path for all splits (safe: no grads, no stat updates)
                self.model.eval()
                with torch.no_grad(), silence_autotune_stdio():
                    _ = self.model(xb_ld)
                # mark that we used a real batch in warmup at least once
                try:
                    self._warmup_origin = "real"
                except Exception:
                    pass

                # Note: reduced-channel eval warmup is only meaningful for train, since channel dropout is used during training.

                # For train split, also compile a train path, but keep it stateless
                if split == "train" and (self.optimizer is not None):
                    with freeze_norm_and_restore_buffers(self.model):
                        self.model.train()
                        with silence_autotune_stdio():
                            yhat = self.model(xb_ld)
                            loss = None
                            if yb_ld is not None:
                                yb_ld = _to_device_dtype(yb_ld, self.device, dtype=torch.float32)
                                try:
                                    yb_aligned = _align_target_to_pred(yb_ld, int(self.args.pred_len))
                                    loss = self.loss_fn(yhat, yb_aligned)
                                except Exception:
                                    if torch.is_tensor(yhat) and yhat.dtype.is_floating_point:
                                        loss = yhat.sum() * 0.0
                            else:
                                if torch.is_tensor(yhat) and yhat.dtype.is_floating_point:
                                    loss = yhat.sum() * 0.0

                            if loss is not None:
                                loss.backward()
                                # Keep it stateless: do not step; clear grads back to None
                                self.model.zero_grad(set_to_none=True)

                            # Reduced-channel warmup (eval + dummy train) for real train-batch shape
                            try:
                                C = xb_ld.shape[2] if xb_ld.dim() >= 3 else None
                                chd = float(getattr(self.args, "channel_dropout", 0.0))
                                if C is not None and C > 0 and chd > 0.0:
                                    left_ch = int(C * (1.0 - chd))
                                    if 2 <= left_ch < C:
                                        xb_red = xb_ld[:, :, :left_ch]
                                        # Eval
                                        self.model.eval()
                                        with torch.no_grad(), silence_autotune_stdio():
                                            _ = self.model(xb_red)
                                        # Train
                                        self.model.train()
                                        yhat_red = self.model(xb_red)
                                        l2 = None
                                        if yb_ld is not None:
                                            try:
                                                yb_aligned = _align_target_to_pred(yb_ld, int(self.args.pred_len))
                                                # Slice target channels to match xb_red
                                                yb_aligned = yb_aligned[:, :, :left_ch]
                                                l2 = self.loss_fn(yhat_red, yb_aligned)
                                            except Exception:
                                                if torch.is_tensor(yhat_red) and yhat_red.dtype.is_floating_point:
                                                    l2 = yhat_red.sum() * 0.0
                                        else:
                                            if torch.is_tensor(yhat_red) and yhat_red.dtype.is_floating_point:
                                                l2 = yhat_red.sum() * 0.0
                                        if l2 is not None:
                                            l2.backward()
                                            self.model.zero_grad(set_to_none=True)
                            except Exception:
                                pass

            # ---- 4) Optional: also cover a tiny eval batch (B=1) for cudagraph shape stability ----
            try:
                xb_small = torch.zeros((1, xb.shape[1], xb.shape[2]), device=self.device, dtype=torch.float32)
                self.model.eval()
                with torch.no_grad(), silence_autotune_stdio():
                    _ = self.model(xb_small)
            except Exception:
                pass

        # Attempt warmup; print decisions and try reduce-overhead, then eager on failure
        try:
            _do_warmup_body()
        except (_BackendCompilerFailed, _OutOfResources) as e:
            print("[warmup] compiled path failed; retrying with mode=reduce-overhead...")
            # Try to re-wrap model in reduce-overhead and retry
            try:
                self.model = torch.compile(self.model, backend="inductor", mode="reduce-overhead")
                print("[warmup] success: reduce-overhead; continuing warmup")
                _do_warmup_body()
                return
            except Exception as e2:
                print("[warmup] reduce-overhead failed; falling back to eager mode")
                # Prevent torch.compile from re-wrapping; rebuild a fresh eager model
                try:
                    _dynamo.config.suppress_errors = True
                except Exception:
                    pass
                ModelClass = self.model_dict[self.args.model]
                self.model = ModelClass(self.args).to(self.device, dtype=torch.float32)
                self.optimizer, self.loss_fn = self._build_optimizer_and_loss()
                print("[warmup] now running in eager mode")
                _do_warmup_body()

    # -------------------------- status reporting --------------------------
    def _report_compile_status(self, compiled_wrapper: bool):
        kernels_before = kernels_after = None
        ind_ok = None
        try:
            from torch._inductor import metrics as inductor_metrics
            inductor_metrics.reset()
            kernels_before = inductor_metrics.generated_kernel_count()
        except Exception:
            pass

        try:
            # Drive one more eval forward on a synthetic batch to avoid touching loaders
            xb = self._infer_io_specs()
            self.model.eval()
            with torch.no_grad(), silence_autotune_stdio():
                _ = self.model(xb)
        except Exception:
            pass

        try:
            from torch._inductor import metrics as inductor_metrics
            kernels_after = inductor_metrics.generated_kernel_count()
            ind_ok = (kernels_after is not None and kernels_before is not None and kernels_after >= kernels_before)
        except Exception:
            ind_ok = None

        if compiled_wrapper and ind_ok:
            print(f'Inductor generated kernels: {kernels_after}.')
        elif compiled_wrapper and ind_ok is False:
            print('torch.compile wrapped the model, but counters did not increase (possible graph breaks).')

    # -------------------------- user hooks --------------------------
    def _build_model(self):
        """
        Instantiate the selected model using self.args.
        Override if your constructor signature differs.
        """
        ModelClass = self.model_dict[self.args.model]
        return ModelClass(self.args)

    def _build_optimizer_and_loss(self):
        """
        Build optimizer and loss function. Override if you need something custom.
        """
        lr = float(self.args.lr)
        wd = float(self.args.weight_decay)
        opt_name = str(self.args.opt).lower()

        # Map requested optimizer; default to Adam if unknown.
        if opt_name == "adamw":
            opt = torch.optim.AdamW(self.model.parameters(), lr=lr, weight_decay=wd)
        elif opt_name == "adam":
            opt = torch.optim.Adam(self.model.parameters(), lr=lr, weight_decay=wd)
        else:
            print(f"Unknown optimizer: {opt_name}, using Adam")
            opt = torch.optim.Adam(self.model.parameters(), lr=lr, weight_decay=wd)

        loss_name = str(self.args.loss_fn).upper()
        if loss_name == "MAE":
            loss_fn = nn.L1Loss()
        elif loss_name == "SMOOTH_L1":
            loss_fn = nn.SmoothL1Loss(beta=self.args.beta)
        elif loss_name == "MSE":
            loss_fn = nn.MSELoss()
        else:
            print(f"Unknown loss function: {loss_name}, using MSE Loss")
            loss_fn = nn.MSELoss()
        return opt, loss_fn

    def _acquire_device(self):
        # Prefer local_rank device when distributed
        if (dist is not None) and dist.is_available() and dist.is_initialized() and torch.cuda.is_available():
            local_rank = int(os.environ.get('LOCAL_RANK', '0'))
            torch.cuda.set_device(local_rank)
            return torch.device(f'cuda:{local_rank}')
        if torch.cuda.is_available():
            return torch.device('cuda')
        return torch.device('cpu')

    # -------------------------- distributed helpers --------------------------
    def _setup_distributed(self):
        self.rank = 0
        self.world_size = 1
        self.local_rank = 0
        if (dist is None) or (not torch.cuda.is_available() and (os.environ.get('RANK') is None)):
            return
        # Detect torchrun env
        rank = os.environ.get('RANK')
        world = os.environ.get('WORLD_SIZE')
        local = os.environ.get('LOCAL_RANK')
        if rank is None or world is None:
            return
        self.rank = int(rank)
        self.world_size = int(world)
        self.local_rank = int(local or 0)
        if not ((dist is not None) and dist.is_available() and dist.is_initialized()):
            backend = 'nccl' if torch.cuda.is_available() else 'gloo'
            dist.init_process_group(backend=backend, rank=self.rank, world_size=self.world_size)

    def is_main_process(self) -> bool:
        try:
            return (self.rank == 0)
        except Exception:
            return True

    def _get_data(self, flag='train'):
        """
        Implement in subclass or override. Must return (dataset_obj, dataloader).
        The dataset should expose dataset_obj.data_x for n_series detection.
        """
        raise NotImplementedError

    # -------------------------- training API stubs --------------------------
    def train(self):  # fill in as needed
        pass

    def vali(self):   # fill in as needed
        pass

    def test(self):   # fill in as needed
        pass