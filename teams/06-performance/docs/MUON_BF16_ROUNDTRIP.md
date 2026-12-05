# BF16 Muon round-trip validation

This follow-up uses an explicitly selected optimizer factory. The current lab run is a stand-in only; it does not validate the private production optimizer.

## Select the optimizer

Set the single optimizer-selection variable `G6_MUON_FACTORY` to `module:callable`. There is no default and no silent fallback. An unset variable skips these opt-in tests; an invalid explicit selection fails.

The callable accepts `params, lr, momentum, weight_decay` and returns a `torch.optim.Optimizer`. Select the released production class directly if its signature matches. Otherwise supply a small adapter in the released tree that translates this constructor contract, and point the same variable at that adapter. Do not copy the production implementation into this test or guess its API before release.

Use the ordinary Python import path (`PYTHONPATH`, installation, or running from the appropriate root) to make the selected module importable. Record the selected tree's commit and factory in the evidence.

Lab stand-in selection, from `teams/06-performance/`:

```powershell
$env:G6_MUON_FACTORY = 'models.optim:Muon'
```

```bash
export G6_MUON_FACTORY=models.optim:Muon
```

## Run

From `teams/06-performance/`, with PyTorch and pytest installed:

```bash
python -B -m pytest correctness/test_muon_bf16_roundtrip.py -k cpu -q -rs -p no:cacheprovider
python -B -m pytest correctness/test_muon_bf16_roundtrip.py -k cuda -q -rs -p no:cacheprovider
python -B -m pytest correctness/test_muon_bf16_roundtrip.py -q -rs -p no:cacheprovider
```

Each supported device runs six cases: tall/wide matrices for state restoration and exact continuation, activation of a previously idle parameter, and a negative control that deliberately omits optimizer restoration. CPU/CUDA are separate pytest parameters. CUDA absence or BF16 unavailability produces an explicit skip, not GPU evidence.

Checkpoint files go through `torch.save` and `torch.load(weights_only=True, map_location='cpu')`; restored parameters are moved to the selected device before optimizer loading. Parameters must remain BF16. Every initialized state tensor must preserve its pre-save dtype, device and exact values, without aliasing the uninterrupted optimizer's state. Three continuation steps must match exactly.

No momentum key or universal state dtype is hard-coded. If the selected optimizer owns FP32 momentum for BF16 parameters, restoring it as BF16 fails the dtype assertion. The lab `Muon` creates BF16 momentum, so passing the stand-in does not establish production FP32-state preservation. This is same-device continuation through CPU-loaded checkpoint data, not CPU-versus-CUDA numerical equivalence or distributed/sharded resume.

## Separate T4 evidence

Raj's merged T4 test remains unchanged. Its parameters, gradients and checkpoint map location are CPU-specific. Running its ordinary command on a machine with CUDA available still gives CPU evidence. CUDA validation must explicitly adapt the fixture allocations and checkpoint restore device in a temporary harness and disclose that adaptation.

No production optimizer code, merged T4 test, training defaults or benchmark configuration is changed.

## Recorded stand-in validation

Test source based on class main 25af0ec583d5c576d55174348b51a470f9ffc1b3, with the new test uncommitted. Factory: models.optim:Muon. Environment: Python 3.12.12, PyTorch 2.6.0+cu118; four CPU Torch threads.

| Selection | Result |
| --- | --- |
| CPU only (-k cpu) | 6 passed, 6 deselected |
| CUDA only (-k cuda) | 6 passed, 6 deselected |
| Combined | 12 passed |

No selected BF16 cases skipped. A temporary faulty loader that clears tensor state after loading caused all four positive CPU restore/continuation cases to fail; the two deliberately omitted-restore controls still passed. The mutation is not included in this branch.

Separately, the unchanged T4 test at 45640e869be9e31850b02944ac60b999dbbef0ac passed all 10 CPU cases. A temporary harness reusing its original ten test bodies and adding two portable-checkpoint/group-restoration cases per device passed 12 CPU, 12 CUDA, and 24 combined cases. Only fixture allocation/map-location helpers were adapted; these are disclosed CUDA adaptation results, not CUDA coverage supplied by the unchanged T4 file.

Production BF16 validation remains pending the released private optimizer revision. No production result or performance measurement is claimed.
