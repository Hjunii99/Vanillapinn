dataFolder=./integration_spm/

rm -r Model*
rm -r Log*

python run_multiple.py --start_id 1 --end_id 5 -i input_gpu -opt