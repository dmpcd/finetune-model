#!/bin/bash

echo "🔍 Training Monitor Script"
echo "=========================="

# Check if training process is running
if pgrep -f "training_senum.py" > /dev/null; then
    echo "✅ Training is RUNNING"
    echo "📊 Process ID(s): $(pgrep -f training_senum.py | tr '\n' ' ')"
    echo ""
    
    # Show last 15 lines of log
    echo "📝 Latest Training Output:"
    echo "-------------------------"
    if [ -f training_log.txt ]; then
        tail -15 training_log.txt
    else
        echo "❌ Log file not found"
    fi
    
    echo ""
    echo "💻 System Resources:"
    echo "-------------------"
    echo "🧠 Memory Usage: $(free -h | grep '^Mem:' | awk '{print $3 "/" $2}')"
    if command -v nvidia-smi &> /dev/null; then
        echo "🎮 GPU Usage: $(nvidia-smi --query-gpu=utilization.gpu,memory.used,memory.total --format=csv,noheader,nounits | awk -F', ' '{print $1"% GPU, "$2"/"$3" MB VRAM"}')"
    fi
    
else
    echo "❌ Training is NOT running"
    echo ""
    echo "📝 Last Training Output:"
    echo "----------------------"
    if [ -f training_log.txt ]; then
        tail -10 training_log.txt
    else
        echo "❌ No log file found"
    fi
fi

echo ""
echo "🔧 Useful Commands:"
echo "------------------"
echo "📊 Monitor live: tail -f training_log.txt"
echo "🛑 Stop training: pkill -f training_senum.py"
echo "🚀 Restart training: nohup /home/senum/projects/pcd-text-diffusion-wikitext/.venv/bin/python training_senum.py > training_log.txt 2>&1 &"
echo "📈 Check this status: bash monitor_training.sh"
