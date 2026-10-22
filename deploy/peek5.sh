#!/usr/bin/env bash
# Run on the rented machine: result of the day-3 evaluation (AMT-L / AMT-G head and LPIPS seeds)
tail -n 60 ~/csc490/logs/eval_day3.log | cut -c1-230
grep "ALL DONE" ~/csc490/logs/queue3.log
