# Interactive A100 session

1. Connect the VPN and SSH to the cluster's Linux machine.
2. Open a shell in the GPU job `setup-env`:

   ```bash
   runai-bgu bash setup-env --stdin --tty
   ```

3. Inside it:

   ```bash
   cd ~/bokehfid
   source jobs/env.sh
   nvidia-smi            # expect an A100 with 80 GB
   ```

First time only: `bash scripts/setup_cluster.sh`.

The command in step 2 attaches to a job that already exists. It only gets a fraction of the GPU
(about 7.5 GiB), which is too little for FLUX. Anything that loads the model goes in a submitted
job, with a new job name each time:

```bash
runai-bgu submit python -n <job-name> -c 8 -m 64Gi -g 1 --conda bokehfid --backoff-limit 0 -- "cd ~/bokehfid && git pull && source jobs/env.sh && <command>"
```
