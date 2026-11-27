# section 94: fresh test set 3 (diag_e97/names_test3.json): AMT caches (scale 1 + half-size blend), then per seed the frozen arm (toon_sketch a2s_clean) and the combined arm (toon_anchor anc_blend). Float32, local RTX 5090.
R=c:/Users/Adriana/Documents/School/CSC490
L=$R/overnight
N=$R/diag_e97/names_test3.json
O=$R/diag_e97/out
cd $R/rtx4900
.venv/Scripts/python.exe -I -u scripts/diagnostics/amt_scale_blend_crop.py $R/atd12k_data --amt_dir models/AMT --amt_ckpt checkpoints/AMT-S_crop512/last.pth --out $R/diag_e97/halfscale --skip_full --names $N --set_name test3 > $R/diag_e97/halfscale.log 2>&1
echo "94 caches done $(date '+%F %T')" >> $L/queue40.log
grep -q "(t0, w) = (4, 16)" $R/diag_e97/halfscale.log || { echo "94 STOP: validation did not choose (4, 16)" >> $L/queue40.log; exit 1; }
cd $R/external_dl/toon/code
export HF_HUB_OFFLINE=1
PY=$R/external_dl/toon/venv/Scripts/python.exe
for SD in 123 7 2024; do
$PY -W ignore -u $R/rtx4900/scripts/diagnostics/toon_sketch.py $R/atd12k_data --names $N --repo $R/rtx4900 --arms a2s_clean --a2s $R/external_dl/anime2sketch --seed $SD --out $O > $L/toon94_frozen_s$SD.log 2>&1
echo "94 frozen seed $SD done $(date '+%F %T')" >> $L/queue40.log
$PY -W ignore -u $R/rtx4900/scripts/diagnostics/toon_anchor.py $R/atd12k_data --split test --names $N --cache_dir $R/diag_e97/halfscale --cache_prefix cache_test3_ --repo $R/rtx4900 --a2s $R/external_dl/anime2sketch --arms anc_blend --seed $SD --out $O > $L/toon94_anchor_s$SD.log 2>&1
echo "94 anchor seed $SD done $(date '+%F %T')" >> $L/queue40.log
done
echo "queue40 finished $(date '+%F %T')" >> $L/queue40.log
