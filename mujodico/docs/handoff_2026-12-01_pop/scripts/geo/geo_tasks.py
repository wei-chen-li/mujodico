"""dt-0.02 pen lift variant, built exactly as clean_tasks.py builds AllegroScrewdriverLift20 / AllegroSpatulaFlipLift20 /
AllegroBrushSweepLift20 (handoff_2026-11-30_allegro; the pen was not in its list): tool_tasks' AllegroPenBoardLift (75 steps
at 0.04) -> AllegroPenBoardLift20 (150 at 0.02), its held variant ...Lift20H and heavy-tool planning models Heavy100 / 10.
Import after tool_tasks / clean_tasks (both on the doc script path)."""
import bench_tasks as T
import diag_tasks as DT
import fix_tasks as FT
import tool_tasks  # noqa: F401  (registers <Tool>Lift; imports clean_tasks)

if 'AllegroPenBoardLift20' not in T.TASKS:
    _base = T.TASKS['AllegroPenBoardLift']
    def __init__(self, seed=0, _b=_base):
        _b.__init__(self, seed)
    _V = type('AllegroPenBoardLift20', (_base,), {'DT': 0.02, 'HORIZON': 150, '__init__': __init__})
    T.register(_V); globals()[_V.__name__] = _V
    _h = DT.hold(_V); globals()[_h.__name__] = _h
    for _k in (100, 10):
        globals()[f'{_h.__name__}Heavy{_k}'] = FT.heavy(_h, _k, ('pen',))
