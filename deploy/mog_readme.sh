#!/usr/bin/env bash
# Run ON the rented machine: show the checkpoint download hints in the MoG-VFI README and its requirements.
cd ~/csc490/MoG
grep -n -i -E "drive|ckpt|checkpoint|huggingface|emavfi" README.md | head -20
echo "--- requirements"; cat requirements.txt | head -50
echo "--- emavfi"; ls emavfi | head; ls emavfi/ckpt 2>/dev/null
echo "--- prompts/ani_test"; ls prompts/ani_test | head; cat prompts/ani_test/prompt.txt 2>/dev/null | head -3
echo "--- uv"; which uv; uv python list 2>/dev/null | grep -E "3\.8|3\.10" | head -3
