#!/usr/bin/env bash
# usage: bash vast_logs.sh INSTANCE_ID   (read-only: ssh url and the last container log lines)
V=/home/adriana/bin/vastai
$V ssh-url $1 2>&1 | tail -1
$V logs $1 --tail 30 2>&1 | tail -30 | cut -c1-200
