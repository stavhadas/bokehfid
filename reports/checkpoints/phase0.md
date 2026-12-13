COMPUTE CARD
- How we log in:                      (ssh user@host? VPN needed?)
we will ssh with vpn to a linux computer
- Scheduler + commands:               (SLURM? sbatch/srun flags? partition/account names?)
Run:ai, through the runai-bgu wrapper. Batch job (full A100, each job needs a new name):
runai-bgu submit python -n <job-name> -c 8 -m 64Gi -g 1 --conda bokehfid --backoff-limit 0 -- "cd ~/bokehfid && git pull && source jobs/env.sh && <command>"
The interactive session only gets a fraction of the GPU (about 7.5 GiB), too little for FLUX.
- Interactive GPU session command: runai-bgu bash setup-env --stdin --tty
- Max job duration / queue wait seen: doesnt matter, we can set long times
- Storage: home quota, scratch path + quota:
home /gpfs0/tamyr/users/stavhad (GPFS, 670T free on the filesystem); personal quota unknown;
no separate scratch path found, so HF_HOME is $HOME/hf_cache
when running in the cluster
echo $HOME
df -hT              # network disks usually show type nfs, lustre or similar
i got:
(base) tf-docker / > echo $HOME
/gpfs0/tamyr/users/stavhad
(base) tf-docker / > df -hT
Filesystem     Type     Size  Used Avail Use% Mounted on
overlay        overlay  1.8T  524G  1.3T  30% /
tmpfs          tmpfs     64M     0   64M   0% /dev
shm            tmpfs     64M     0   64M   0% /dev/shm
tmpfs          tmpfs    401G  4.2G  397G   2% /etc/hostname
gpfs0          gpfs     1.3P  567T  670T  46% /gpfs0
/dev/md126     xfs      1.8T  524G  1.3T  30% /etc/group
tmpfs          tmpfs    2.0T   12K  2.0T   1% /run/secrets/kubernetes.io/serviceaccount
tmpfs          tmpfs   1002G   12K 1002G   1% /proc/driver/nvidia
tmpfs          tmpfs    4.0K     0  4.0K   0% /proc/acpi

- Do compute nodes have internet?     (matters for pip, HF downloads) interactive shell: yes;
  submitted jobs could not resolve huggingface.co, so models must already be in HF_HOME
- conda/mamba available? module system? conda is the config system
- Can we run Blender there? (needs no root: we use the portable Linux tarball) yes
  Blender 5.2.5 LTS in ~/blender (scripts/install_blender.sh), run through jobs/blender_job_template.sh
  in submitted jobs. Cycles uses CUDA (OptiX fails to initialize, error 7804); driver 590.48.01.
  The first GPU render took 208 s, the next job's 0.9 s (256x256, 64 samples), so it was a
  one-time cost. In the interactive shell `blender --version` hangs (cause unknown).

RESULTS
- runtime per image, 28 steps, 1024x1024: tiled (9 tiles) 110 s (3.90 s/step), untiled 51 s
  (1.80 s/step). Stock run at 1024x672 (6 tiles): 73 s.
- peak GPU memory: 34.3 GiB allocated at 1024x1024, tiled and untiled (torch);
  stock runs at 1024x672: 39,497 MiB (38.6 GiB, nvidia-smi)
- golden test (1024x1024, K=15): max abs diff 0, mean abs diff 0 (images identical)
- sanity numbers (differences on a 0-255 scale):
  zero map vs input PSNR 36.01 dB (PASS); same seed max diff 0.0 (PASS);
  seeds mean diff 0-1 3.29, 0-2 2.45, 1-2 3.22 (PASS); tiled vs untiled mean diff 3.71 (PASS)
- sanity by eye: 30 clearly blurrier than 10 and even across the image (PASS); half-and-half
  sharp left, blurred right, clean transition (PASS); no grid or seams in the tiled output (PASS)
- tiled vs untiled sharpness (const 30, one image): mean gradient 0.76 untiled against
  0.89-0.92 for the three tiled seeds, so untiled looks blurrier. A rough proxy, not a blur
  diameter; to be measured properly in Phase 2.

SANITY THRESHOLDS (chosen before the first sanity run; differences on a 0-255 scale)
- zero map vs input: PSNR >= 30 dB. The model regenerates the whole image through its VAE, so
  slight softening is expected, but visible blur or a color shift should fail.
- same seed twice: max diff <= 2. Allows GPU arithmetic noise nobody can see.
- seeds 0, 1, 2: every pair has 0 < mean diff <= 5. Detail may change, blur level and content
  may not; exactly 0 would mean the seed is ignored.
- tiled vs untiled: mean diff <= 5. Tiling should matter no more than the seed does; seams are
  also checked by eye, since an average hides a thin line.
- constant 10 vs 30 and half-and-half: judged by eye.

DECISIONS
- tiling: tiled (tiled=True) for every measured run. It is the Genfocus default at 1024 px, so
  we measure the model as people use it, and it is the mode the golden test checked. It costs
  about twice the time of untiled. Phase 2 also runs a few untiled cases to measure the gap.
- go/no-go (Step 9): GO. The golden test matches and all sanity tests pass.

FIGURES
reports/figures/phase0_sanity.png
runs/phase0/stock_k15.png, stock_k30.png (local only, runs/ is not committed)

SURPRISES / OPEN QUESTIONS
- Untiled output is blurrier than tiled for the same map (one image), although there are no
  visible seams. Does tiling change the response curve?
- If the radius hypothesis is right, D = 100 asks for a 200 px disc, far more than the probe
  design in Phases 1-2 assumes.
- cello.jpg is not all-in-focus (the real camera already softened the cello and background),
  so it is only a demo input. Measurements use Blender's all-in-focus renders.

STOCK RUN OBSERVATIONS (Step 5; written by Claude at the students' request, from
runs/phase0/stock_k15.png and stock_k30.png)
- Focus: not on the woman with the phone. The centre pixel falls in the gap between the raised
  hands, on the background behind them. The cello and background stay almost unchanged; the
  people in front (hands, phone, striped shirt, hair, foreground head) are blurred.
- K=30 vs K=15: clearly blurrier at K=30 in the foreground (this photo has its blur there, not
  in the background). Whether it is twice as much cannot be judged by eye. Edge sharpness left,
  relative to the input, K=15 / K=30: striped shirt 0.54 / 0.32, phone 0.48 / 0.38, hair
  0.23 / 0.18, cello 0.96 / 0.88. This is a rough proxy, not a blur size.
- Artifacts: no grid seams and no obvious color shift; the in-focus area shows no changed
  details.

CODE READING
(`Inf` = third_party/Genfocus/Inference_bokehNet.py, `flux` = third_party/Genfocus/Genfocus/pipeline/flux.py,
Genfocus commit 54752a1)

1. Depth to disparity (Inf 89-108):
   disp = 1 / depth, after resizing the depth to the image size (bilinear). No per-image
   normalization. Pixels with depth <= 0 are set to float32 max, so their disparity is about 0:
   they are treated as infinitely far.

2. Focus (Inf 112-132):
   --mask wins over --point. Mask: median disparity of the pixels under the mask (median of the
   whole image if the mask is empty). Point: disparity at that pixel, after scaling the point from
   the original to the resized image. Neither: disparity at the center pixel.

3. Map formula, MAX_COC, a request of 150 (Inf 20, 137-140):
   cond = clamp(|K * (1/depth - disp_focus)| / MAX_COC, 0, 1), repeated to 3 channels.
   K is chosen by the user (-k, default 15); MAX_COC = 100 is fixed. A request of 150 gives 1.5,
   which is clipped to 1.0 (the same as 100) without any warning. Because of the absolute value,
   the map does not say whether a pixel is in front of or behind the focus plane.

4. Channels, range, preprocessing (Inf 161-162; flux 38-65, 99-143):
   Shape (1, 3, H, W), three identical channels, range [0, 1]. No_preprocess=True skips
   image_processor.preprocess (flux 42-43), so the map enters the VAE in [0, 1], while the photo
   is preprocessed to [-1, 1] (the diffusers default). The VAE latent is sampled (flux 45), then
   shifted, scaled and packed into tokens of 16x16 pixels.

5. Prompt, guidance, steps, seeds (Inf 63, 164-179; flux 27-30, 533-546):
   Prompt "an excellent photo with a large aperture", guidance_scale 1.0, 28 steps by default,
   kv_cache off. Two hard-coded seeds: seed_everything(42) sets the global RNG (used e.g. by the
   VAE latent sampling), and a Generator seeded with 1234 draws the starting noise. Neither can
   be changed from the command line.

6. Tiling, tile size (Inf 156-158; flux 486, 562-602, 718-775):
   Off with --disable_tiling, when the short side is under 512 px, or when the latent has fewer
   than 32*32 tokens. Otherwise on. A tile is 32 tokens = 512 px, the nominal overlap is
   4 tokens = 64 px, and predictions are blended with Gaussian weights. At 1024x1024 it is on by
   default: 9 tiles starting at 0, 448 and 512 px in each direction, so the overlap is uneven
   (64 px between the first two, 448 px between the last two).

7. Units (BokehMe commit 8b3ed55: demo.py 36, 120, 166, 178; classical_renderer/scatter.py 27-40):
   The renderer receives K * (disp - disp_focus) (defocus_scale divides at line 178 and
   multiplies back at line 36). It uses |defocus| as fltRadius and spreads each pixel over the
   neighbors with distance <= fltRadius. So in BokehMe the value is a radius in pixels.

HYPOTHESIS
map units are CoC radius (rendered diameter about 2 * D), because BokehMe, the simulator behind
Genfocus's training data, uses the value as a disc radius.
Not certain: the demo normalizes disparity to 0-1 while Genfocus uses 1/depth, and the code does
not show how Genfocus's training maps were built. Phase 2 tests this.