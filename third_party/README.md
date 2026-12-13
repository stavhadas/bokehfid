# third_party

Upstream code, not tracked by git. Clone Genfocus from the repo root:

```bash
git clone https://github.com/rayray9999/Genfocus third_party/Genfocus
```

Never edit it: changes in behavior go in `src/bokehfid/genfocus_wrapper.py`.
The BokehNet and DeblurNet weights go in `third_party/Genfocus/`, and `depth_pro.pt` in
`third_party/Genfocus/checkpoints/`. Upstream scripts must be run from `third_party/Genfocus/`.
