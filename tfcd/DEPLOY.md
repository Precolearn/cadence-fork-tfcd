# Deploy the desktop TFCD runtime

This runtime runs on a desktop host with a 20 ms deadline. It has no physical I/O. Actuator emit always fails closed.

`cadence-fork` stays the public baseline. This private repo holds the runtime.

## Install and check

From a checkout that sits beside `cadence-fork`:

```sh
python tfcd/deploy.py
```

`deploy.py` installs the baseline Cadence tree, then runs `tfcd/healthcheck.py`. The check fails if any of these happen:

- `live` p99.9 exceeds 20 ms
- FrozenBurgBath anchors move
- actuator emit succeeds
- `memory_choice` is on

## Settings

`tfcd/config.json` holds the shipped values.

| Item | Value | Why |
| --- | --- | --- |
| Host | desktop | chosen |
| Deadline | 20 ms | chosen; this host measured p99.9 under 20 ms |
| I/O | none | chosen |
| Actuator | fail_closed | chosen |
| Brain | `Brain.compose(4, 2, arousal=True, surprise=True)` | 20-seed reversal tail 0.978 |
| `memory_choice` | off | 20-seed reversal tail 0.515 |
| System 2 observers | off | 8-seed reversal tail 0.808, two seeds failed |
| Geometry | A2 FrozenBurgBath | A2 drift 0.0; A1 drift median 0.344 |
| Wake law | native Cadence arousal | B2 maze tail still aroused 0.70 |
| Consolidation | native online plasticity | C2 save/load swap worsened reversal and p99.9 |
| `zero_nn` | vendored A2 operators in `tfcd/geom.py` | chosen; atlas npz is absent |

## Run one step

```python
import sys
from pathlib import Path
sys.path.insert(0, str(Path("tfcd")))
from runtime import TfcdRuntime
import numpy as np

runtime = TfcdRuntime()
action = runtime.live(np.array([[1.0, 0.0, 0.0, 0.0]]))
runtime.fit_bath([
    np.array([[1.0, 0.0, 0.0, 0.0]]),
    np.array([[0.0, 1.0, 0.0, 0.0]]),
    np.array([[1.0, 0.0, 0.2, 0.1]]),
])
coords = runtime.bridge(np.array([[0.0, 1.0, 0.1, 0.0]]))
runtime.emit(action)  # raises
```

`live` returns the Cadence action. `bridge` maps the association snapshot onto the frozen sphere. Neither call writes hardware.
