#!/usr/bin/env bash
# Run on the rented machine: paired differences of the day-3 evaluation against the published models
sed -n '/paired/,$p' ~/csc490/logs/eval_day3.log | cut -c1-260 | head -40
