# Renting a GPU on Vast.ai for the AMT experiments

Scripts (all tested for syntax locally; the fine-tuning command was smoke-tested for AMT-S, AMT-L and AMT-G):

1. `vastai create instance ...` (done from WSL with the already-installed CLI), standard (not interruptible) A100 80 GB, 200 GB disk, SSH.
2. `bash deploy/sync_up.sh HOST PORT` (from WSL): uploads code, AMT code and ATD-12K (about 9.6 GB). The Sakuga data is NOT uploaded.
3. On the machine: `bash ~/csc490/rtx4900/deploy/setup_remote.sh`, then in tmux `bash ~/csc490/rtx4900/deploy/run_day1.sh`.
4. `bash deploy/pull_results.sh HOST PORT` (from WSL): logs, configs and last checkpoints to `CSC490/remote_results`.
5. Do NOT destroy or stop the instance unless the user says so (user instruction, 21 Oct). When idle, report the hourly cost and the running total against the cap, and wait. Destroy command for when told: `vastai destroy instance ID`; a stopped instance still bills for disk.

Budget cap agreed with the user: 100 USD. Offer used: A100 SXM4 80 GB at about 1.46 USD/hour (snapshot price).
