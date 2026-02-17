#!/bin/bash

# Define hyperparameters to test
ENERGY_THDS=(0.80 0.85 0.90)
OUTLIER_RATIOS=(0.6 0.8 1.0)
LAMBDAS=(0.2 0.4 0.6)
K_MIN=3

# Output file
RESULT_FILE="grid_search_results.csv"
echo "Energy_Thd,Outlier_Ratio,BLA_Lambda,mIoU,mAcc,aAcc" > $RESULT_FILE

# Directory for logs
LOG_DIR="work_dirs/grid_search"
mkdir -p $LOG_DIR

# Activate environment
source /opt/miniconda3/etc/profile.d/conda.sh
conda activate sfp
export CUDA_VISIBLE_DEVICES=1

count=0
total=$(( ${#ENERGY_THDS[@]} * ${#OUTLIER_RATIOS[@]} * ${#LAMBDAS[@]} ))

echo "Starting Grid Search with $total combinations..."

for energy in "${ENERGY_THDS[@]}"; do
    for ratio in "${OUTLIER_RATIOS[@]}"; do
        for lam in "${LAMBDAS[@]}"; do
            ((count++))
            echo "----------------------------------------------------------------"
            echo "Run $count/$total: Energy=$energy, Ratio=$ratio, Lambda=$lam"
            
            LOG_FILE="$LOG_DIR/E${energy}_R${ratio}_L${lam}.log"
            
            # Run evaluation
            python eval.py \
                --config configs/cfg_voc21.py \
                --cfg-options \
                    model.sod_energy_thd=$energy \
                    model.sod_outlier_ratio=$ratio \
                    model.sod_k_min=$K_MIN \
                    model.bla_lambda=$lam \
                > "$LOG_FILE" 2>&1
            
            # Extract metrics
            # Assuming output format: "mIoU: 59.32" or similar in the log
            # We look for the JSON-like or table output at the end
            # Using grep/awk to find mIoU. 
            # MMGen/MMSeg usually prints: "mIoU": 59.32
            
            # Try to grep JSON format first
            miou=$(grep -oP "'mIoU': \K[0-9]+\.[0-9]+" "$LOG_FILE" | tail -1)
            
            # If empty, try text format (mIoU: 59.32)
            if [ -z "$miou" ]; then
                miou=$(grep -oP "mIoU: \K[0-9]+\.[0-9]+" "$LOG_FILE" | tail -1)
            fi
            
            macc=$(grep -oP "'mAcc': \K[0-9]+\.[0-9]+" "$LOG_FILE" | tail -1)
            if [ -z "$macc" ]; then
                macc=$(grep -oP "mAcc: \K[0-9]+\.[0-9]+" "$LOG_FILE" | tail -1)
            fi
            
            aacc=$(grep -oP "'aAcc': \K[0-9]+\.[0-9]+" "$LOG_FILE" | tail -1)
            if [ -z "$aacc" ]; then
                aacc=$(grep -oP "aAcc: \K[0-9]+\.[0-9]+" "$LOG_FILE" | tail -1)
            fi
            
            if [ -z "$miou" ]; then
                miou="N/A"
            fi
            
            echo "Result: mIoU=$miou"
            echo "$energy,$ratio,$lam,$miou,$macc,$aacc" >> $RESULT_FILE
            
        done
    done
done

echo "Grid Search Complete. Results saved to $RESULT_FILE"
