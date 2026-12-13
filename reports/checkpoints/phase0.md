COMPUTE CARD
- How we log in:                      (ssh user@host? VPN needed?)
we will ssh with vpn to a linux computer
- Scheduler + commands:               (SLURM? sbatch/srun flags? partition/account names?)
- Interactive GPU session command: runai-bgu bash setup-env --stdin --tty
- Max job duration / queue wait seen: doesnt matter, we can set long times
- Storage: home quota, scratch path + quota:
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

- Do compute nodes have internet?     (matters for pip, HF downloads) yes
- conda/mamba available? module system? conda is the config system
- Can we run Blender there? (needs no root: we use the portable Linux tarball) yes