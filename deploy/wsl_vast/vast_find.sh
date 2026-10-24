#!/usr/bin/env bash
find "$HOME" -maxdepth 5 \( -name vastai -o -name vast.py \) -type f 2>/dev/null | head -5
ls "$HOME/.config/vastai" 2>/dev/null
python3 -c "import vastai" 2>&1 | tail -1
