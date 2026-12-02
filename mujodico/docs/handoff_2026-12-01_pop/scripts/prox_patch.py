"""Proximal term to the handed-off controls inside the polish (HANDOFF_relax_round.md F3-iv; approved by the user 2026-12-01).

For tasks whose model has a 'clock' joint and whose instance carries u_prox (H, nu) (r2p_tasks.py), every
LiftedMultipleShootingTranscription built afterwards gets
    stage_cost(x, w, params) += PROX_RHO * (u - u_prox[k])' R (u - u_prox[k]),   k = round(clock / dt)
with R the task's own control weight. u_prox travels in params (ProxParams = TranscriptionParams + u_prox), so the
per-seed reference changes with transcription.update(task) without retracing, and every solver that uses the
transcription's stage cost (lifted IP, LFDDP, LPEC) sees the same objective. Models without a clock or without u_prox:
unchanged. Process-local, no package edit; needs IPPAS_EXPORT=''."""
import os, dataclasses
import jax
import jax.numpy as jp

RHO = float(os.environ.get('PROX_RHO', '0') or 0)


@jax.tree_util.register_dataclass
@dataclasses.dataclass(frozen=True)
class ProxParams:
    x_0: jax.Array
    x_goal: jax.Array
    Q: jax.Array
    Qf: jax.Array
    u_ref: jax.Array
    R: jax.Array
    margin_w: jax.Array = 0.0
    aux_w: jax.Array = 1.0
    u_prox: jax.Array = None


def apply():
    from mujodico.examples.methods import transcription_lifted_multiple_shooting as tl
    from mujodico.examples.methods import util
    cls = tl.LiftedMultipleShootingTranscription
    if getattr(cls, '_prox_patched', False) or RHO <= 0:
        return
    assert os.environ.get('IPPAS_EXPORT', None) == '', 'prox_patch needs IPPAS_EXPORT=""'
    names = [f.name for f in dataclasses.fields(util.TranscriptionParams)]
    assert names == ['x_0', 'x_goal', 'Q', 'Qf', 'u_ref', 'R', 'margin_w', 'aux_w'], names
    init0, upd0 = cls.__init__, cls.update

    def update(self, task):
        upd0(self, task)
        if getattr(self, '_prox_on', False):
            up = getattr(task, 'u_prox', None)
            assert up is not None, 'prox_patch: task instance without u_prox (PROX_US unset?)'
            self.params = ProxParams(**{n: getattr(self.params, n) for n in names}, u_prox=jp.asarray(up))

    def __init__(self, task, *a, **k):
        init0(self, task, *a, **k)
        m = task.model
        try: ic = int(m.jnt_qposadr[m.joint('clock').id])
        except KeyError: return
        if getattr(task, 'u_prox', None) is None: return
        dt = float(m.opt.timestep); nu = int(m.nu); H = int(task.horizon); R = jp.asarray(task.R)
        st0 = self.stage_cost

        def stage_cost(x, w, params):
            c = st0(x, w, params)
            up = getattr(params, 'u_prox', None)
            if up is None: return c
            kk = jp.clip(jp.round(x[ic] / dt).astype(jp.int32), 0, H - 1)
            d = w[:nu] - up[kk]
            return c + RHO * (d @ R @ d)

        self.stage_cost = stage_cost
        self._prox_on = True
        update(self, task)
        print(f'prox_patch: rho {RHO}, clock qpos {ic}, dt {dt}, H {H}', flush=True)

    cls.__init__ = __init__
    cls.update = update
    cls._prox_patched = True
