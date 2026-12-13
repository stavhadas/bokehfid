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

The command in step 2 attaches to a job that already exists. How to submit a new job is not
recorded in the compute card yet.
