# PyTorch Workshop – Weekly Participation

My weekly notebooks for the PyTorch Workshop (Master's programme in Artificial Intelligence).

Each folder contains one session: an executed Jupyter notebook, a PDF export of it,
a short personal reflection and the list of dependencies.

| Session | Topic | Folder |
|---|---|---|
| 03 | Gradients & Automatic Differentiation | [`03-Gradients-Automatic-Differentiation/`](03-Gradients-Automatic-Differentiation/) |

## Session 03 – Gradients & Automatic Differentiation

The notebook covers numerical and analytical derivatives, PyTorch Autograd
(`requires_grad`, `grad_fn`, `backward()`), computational graphs and the chain rule,
gradient accumulation, `torch.no_grad()` / `detach()`, a hand-written gradient descent
loop, and the training of a single sigmoid neuron.

Results of the committed run (seed 42, CPU, PyTorch 2.16.0):

| Quantity | Initial | Final (300 epochs, learning rate 0.5) |
|---|---|---|
| MSE loss | 0.275291 | 0.062815 |
| Training accuracy | 0.44 | 0.94 |
| Weights `w1, w2` | -0.5, 0.5 | 1.0233, 0.9285 |
| Bias | 0.0 | -3.8092 |

`torch.optim.SGD` reproduces the manual gradient descent result exactly.

## How to reproduce

```bash
cd 03-Gradients-Automatic-Differentiation
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cpu
```

Then either open the notebook in JupyterLab and choose *Kernel → Restart Kernel and Run All Cells*,
or execute it from the command line:

```bash
jupyter nbconvert --to notebook --execute --inplace 03_Gradients_and_Automatic_Differentiation.ipynb
```

The notebook fixes all random seeds and uses no GPU, so the numbers above should be reproduced.
Very small floating-point differences are possible with other PyTorch versions or hardware.
It contains `assert` statements, so it stops with an error if a result is not as expected.

## Reference and acknowledgement

The workshop material is by the instructor:
[mr-pylin/pytorch-workshop](https://github.com/mr-pylin/pytorch-workshop) (Apache-2.0).
The notebooks in this repository are my own implementations written while following that
material; a few small example functions follow the instructor's examples and are marked as such.
