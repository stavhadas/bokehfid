# third_party

Upstream code. `Genfocus/` is a git submodule pinned to one commit. After cloning this repo:

```bash
git submodule update --init
```

Never edit it: changes in behavior go in `src/bokehfid/genfocus_wrapper.py`.
`scripts/setup_cluster.sh` downloads the BokehNet and DeblurNet weights into
`third_party/Genfocus/` and `depth_pro.pt` into `third_party/Genfocus/checkpoints/`.
Upstream scripts must be run from `third_party/Genfocus/`.
